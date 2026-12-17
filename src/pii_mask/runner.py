"""Process-level staged batch runner: context auditing and sharded body masking."""

import argparse
import asyncio
import gzip
import json
import math
import multiprocessing
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path

import httpx
import meteorjson as orjson
from pydantic import JsonValue

from pii_mask import policy
from pii_mask.adapters import canonical, mapping, production
from pii_mask.detection import Detector, Gliner, PiiTracer
from pii_mask.inference import (
    DEFAULT_API_KEY_ENV,
    ORCHESTRATOR_BASE_URL,
    InferenceConfig,
    OrchestratorGateway,
    RetryExhausted,
)
from pii_mask.models import Result, Trajectory
from pii_mask.pipeline import Pipeline
from pii_mask.projection import PROJECTION_VERSION
from pii_mask.rules import ProtectedSpanRule, Rule
from pii_mask.store import SampleFailure, Store, digest
from pii_mask.text import JSON


def rows(paths: list[Path], input_format: str) -> Iterator[Trajectory]:
    adapter = production if input_format == "production" else canonical
    seen: set[str] = set()
    for path in paths:
        with (
            gzip.open(path, "rt", encoding="utf-8")
            if path.suffix == ".gz"
            else path.open(encoding="utf-8")
        ) as stream:
            for line in stream:
                if not line.strip():
                    continue
                source = adapter(mapping(JSON.validate_json(line)))
                if source.sample_id in seen:
                    raise ValueError(
                        "Duplicate trajectory ID in input; provide a deduplicated selection"
                    )
                seen.add(source.sample_id)
                yield source


def private_write(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        temporary.chmod(0o600)
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@dataclass(frozen=True)
class Shard:
    index: int
    count: int

    def owns(self, sample_id: str) -> bool:
        return int(digest(sample_id), 16) % self.count == self.index


@dataclass(frozen=True)
class BodySummary:
    counts: dict[str, int]
    outcomes: list[dict[str, JsonValue]]


def inference_config(args: argparse.Namespace, shards: int) -> InferenceConfig:
    return InferenceConfig(
        base_url=getattr(args, "base_url", ORCHESTRATOR_BASE_URL),
        api_key_env=getattr(args, "api_key_env", DEFAULT_API_KEY_ENV),
        concurrency=math.ceil(args.concurrency / shards),
        requests_per_second=args.requests_per_second / shards,
        use_flex_tier=getattr(args, "flex_tier", False),
        review_max_output_tokens=getattr(args, "review_max_output_tokens", 65536),
        reservation_usd=args.reservation_usd,
        recall_model=getattr(args, "recall_model", "openai/gpt-6-luna"),
        review_model=args.review_model,
        decision_model=getattr(args, "decision_model", None),
    )


def make_detector(args: argparse.Namespace, store: Store) -> Detector | None:
    if args.detector_backend == "lexical-only":
        return None
    if not args.detector_url:
        raise ValueError(
            f"--detector-url is required for detector backend {args.detector_backend!r}"
        )
    detector_type = PiiTracer if args.detector_backend == "pii-tracer" else Gliner
    return detector_type(
        args.detector_url,
        store,
        revision=args.detector_revision,
        concurrency=args.detector_concurrency,
        cached_only=args.detector_cached_only,
    )


def make_pipeline(
    args: argparse.Namespace,
    detector: Detector | None,
    gateway: OrchestratorGateway,
    store: Store,
    *,
    rules: Sequence[Rule] = (),
    protected_rules: Sequence[ProtectedSpanRule] = (),
    auto_audit_context: bool = False,
) -> Pipeline:
    return Pipeline(
        detector,
        gateway,
        store,
        detector_parallelism=args.detector_parallelism,
        local_parallelism=args.local_parallelism,
        review_instruction=policy.DETAILED_REVIEW
        if getattr(args, "detailed_review", False)
        else policy.REVIEW,
        rules=rules,
        protected_rules=protected_rules,
        auto_audit_context=auto_audit_context,
    )


async def mask_bodies(args: argparse.Namespace, shard: Shard) -> BodySummary:
    """Mask the trajectories one shard owns, with its own store connection and transport."""
    output = Path(args.output)
    store = Store(output / "state", args.budget_usd)
    config = inference_config(args, shard.count)
    gateway = OrchestratorGateway(config, store)
    detector = make_detector(args, store)
    pipeline = make_pipeline(args, detector, gateway, store)
    workers = config.concurrency
    try:
        queue: asyncio.Queue[Trajectory | None] = asyncio.Queue(maxsize=2 * workers)
        outcomes = output / "outcomes"
        outcomes.mkdir(exist_ok=True, mode=0o700)
        run_identity = digest(
            {
                "gateway": gateway.fingerprint,
                "detector_revision": args.detector_revision,
                "detector_backend": args.detector_backend,
                "pipeline_version": 8,
                "projection_version": PROJECTION_VERSION,
                "prompts": [
                    policy.CONTEXT,
                    policy.RECALL,
                    policy.LOCAL,
                    pipeline.review_instruction,
                ],
            }
        )
        counts = {"complete": 0, "repaired_unreviewed": 0, "held": 0, "failed": 0}
        current_outcomes: list[dict[str, JsonValue]] = []

        async def worker() -> None:
            while True:
                source = await queue.get()
                if source is None:
                    return
                key = digest(
                    {"run": run_identity, "source": source.model_dump(mode="json")}
                )
                path = outcomes / (key + ".json")
                try:
                    failure = store.sample_failure(source.sample_id)
                    if isinstance(failure, SampleFailure):
                        filename = key + ".failure.json"
                        private_write(
                            outcomes / filename,
                            orjson.dumps(
                                {
                                    "sample_id": source.sample_id,
                                    **failure.model_dump(),
                                }
                            ).decode(),
                        )
                        counts[failure.status] += 1
                        current_outcomes.append(
                            {
                                "filename": filename,
                                "status": failure.status,
                                "sample_id": source.sample_id,
                            }
                        )
                        continue
                    if path.exists():
                        result = Result.model_validate_json(path.read_text())
                        store.record_processed_samples([source.sample_id])
                    else:
                        result = await pipeline.run(source)
                        store.record_processed_samples([source.sample_id])
                        private_write(path, result.model_dump_json())
                    counts[result.status] += 1
                    current_outcomes.append(
                        {
                            "filename": path.name,
                            "status": result.status,
                            "sample_id": source.sample_id,
                        }
                    )
                except (
                    ValueError,
                    TypeError,
                    RetryExhausted,
                    httpx.HTTPError,
                ) as error:
                    counts["failed"] += 1
                    filename = key + ".failure.json"
                    private_write(
                        outcomes / filename,
                        json.dumps(
                            {
                                "sample_id": source.sample_id,
                                "status": "failed",
                                "error": str(error),
                            }
                        ),
                    )
                    current_outcomes.append(
                        {
                            "filename": filename,
                            "status": "failed",
                            "sample_id": source.sample_id,
                        }
                    )

        async def produce() -> None:
            for source in rows([Path(value) for value in args.input], args.input_format):
                if shard.owns(source.sample_id):
                    await queue.put(source)
            for _ in range(workers):
                await queue.put(None)

        async with asyncio.TaskGroup() as group:
            group.create_task(produce())
            for _ in range(workers):
                group.create_task(worker())
        return BodySummary(counts=counts, outcomes=current_outcomes)
    finally:
        if detector is not None and hasattr(detector, "aclose"):
            await detector.aclose()
        await gateway.aclose()
        store.close()


def run_shard(
    args: argparse.Namespace, shard: Shard, channel: Connection
) -> None:
    try:
        summary = asyncio.run(mask_bodies(args, shard))
        channel.send(("ok", summary))
    except BaseException as error:
        channel.send(("err", f"{type(error).__name__}: {error}"))
    finally:
        channel.close()


def run_bodies(args: argparse.Namespace) -> BodySummary:
    shards = max(1, args.shards)
    if shards == 1:
        return asyncio.run(mask_bodies(args, Shard(0, 1)))
    ctx = multiprocessing.get_context("spawn")
    processes: list[BaseProcess] = []
    channels: list[Connection] = []
    for index in range(shards):
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=run_shard,
            args=(args, Shard(index, shards), child_conn),
        )
        proc.start()
        child_conn.close()
        processes.append(proc)
        channels.append(parent_conn)

    totals = {"complete": 0, "repaired_unreviewed": 0, "held": 0, "failed": 0}
    outcomes: list[dict[str, JsonValue]] = []
    pending = list(channels)
    errors: list[str] = []
    while pending:
        ready = wait(pending)
        for conn in ready:
            pending.remove(conn)
            try:
                tag, payload = conn.recv()
            except EOFError:
                errors.append("Shard exited unexpectedly without summary")
                continue
            finally:
                conn.close()
            if tag == "ok":
                for k, v in payload.counts.items():
                    totals[k] = totals.get(k, 0) + v
                outcomes.extend(payload.outcomes)
            else:
                errors.append(str(payload))
    for proc in processes:
        proc.join()
    if errors:
        raise RuntimeError("; ".join(errors))
    return BodySummary(counts=totals, outcomes=outcomes)
