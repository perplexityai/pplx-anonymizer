"""High-level Python SDK for pplx-anonymizer.

Supports both raw text records (`TextRecordsInput`) and multi-turn agentic
trajectories (`TrajectoryInput`, `JsonlFileInput`) with `preview()`, `run()`,
and `validate()` methods.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import openai
from pydantic import BaseModel, ConfigDict, Field

from pii_mask import policy
from pii_mask.adapters import canonical, mapping, production
from pii_mask.detection import Detector, Gliner, PiiTracer
from pii_mask.inference import (
    DEFAULT_API_KEY_ENV,
    ORCHESTRATOR_BASE_URL,
    Inference,
    InferenceConfig,
    OrchestratorGateway,
)
from pii_mask.models import Message, Result, Trajectory
from pii_mask.pipeline import ContextResult, Pipeline
from pii_mask.rules import ProtectedSpanRule, Rule
from pii_mask.store import BudgetExceededError, Store
from pii_mask.text import JSON, fields
from pii_mask.tracer import TRACER_REVISION


class TextRecord(BaseModel):
    """A single plain-text document record."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class TextRecordsInput(BaseModel):
    """Batch of plain-text records to anonymize."""

    model_config = ConfigDict(extra="forbid")
    records: list[TextRecord]


class TrajectoryInput(BaseModel):
    """Batch of agentic trajectories (canonical or production JSON dicts)."""

    model_config = ConfigDict(extra="forbid")
    trajectories: list[Trajectory | dict[str, Any]]
    format: Literal["canonical", "production"] = "canonical"


class JsonlFileInput(BaseModel):
    """Path to a `.jsonl` or `.jsonl.gz` file of trajectories or text records."""

    model_config = ConfigDict(extra="forbid")
    path: Path
    format: Literal["canonical", "production", "text"] = "canonical"


AnonymizerInput = (
    TextRecordsInput | TrajectoryInput | JsonlFileInput | Sequence[Trajectory]
)


@dataclass(frozen=True)
class AnonymizerConfig:
    """Configuration for the high-level `Anonymizer` SDK."""

    base_url: str = ORCHESTRATOR_BASE_URL
    api_key: str | None = None
    api_key_env: str = DEFAULT_API_KEY_ENV
    recall_model: str = "openai/gpt-6-luna"
    review_model: str = "openai/gpt-6.2-sol"
    decision_model: str | None = None
    recall_fallbacks: tuple[str, ...] = (
        "anthropic/claude-haiku-5-5",
        "openai/gpt-5.6-luna",
    )
    use_flex_tier: bool = False
    review_max_output_tokens: int = 65536
    detailed_review: bool = False
    detector_backend: Literal["pii-tracer", "gliner", "lexical-only"] = "pii-tracer"
    detector_url: str | None = None
    detector_revision: str = TRACER_REVISION
    detector_concurrency: int = 32
    detector_parallelism: int = 8
    local_parallelism: int = 3
    concurrency: int = 32
    requests_per_second: float = 16.0
    timeout_seconds: float = 900.0
    budget_usd: float = 100.0
    state_dir: Path | None = None
    rules: tuple[Rule, ...] = ()
    protected_rules: tuple[ProtectedSpanRule, ...] = ()
    auto_audit_context: bool = True


@dataclass(frozen=True)
class SampleOutcome:
    """Result for a single anonymized trajectory or text record."""

    sample_id: str
    status: str
    trajectory: Trajectory | None
    text: str | None
    result: Result | None = None
    error: str | None = None
    elapsed_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AnonymizeResult:
    """Batch output returned by `Anonymizer.run()` and `Anonymizer.preview()`."""

    outcomes: tuple[SampleOutcome, ...]
    counts: dict[str, int]
    total_cost_usd: float
    elapsed_seconds: float
    output_path: Path | None = None
    unpriced_calls: int = 0

    @property
    def trajectories(self) -> list[Trajectory]:
        return [o.trajectory for o in self.outcomes if o.trajectory is not None]

    @property
    def texts(self) -> list[TextRecord]:
        return [
            TextRecord(id=o.sample_id, text=o.text, metadata=dict(o.metadata))
            for o in self.outcomes
            if o.text is not None
        ]


@dataclass(frozen=True)
class ValidationIssue:
    sample_id: str
    code: str
    message: str


@dataclass(frozen=True)
class ValidationResult:
    """Structural and schema validation report returned by `Anonymizer.validate()`."""

    valid: bool
    sample_count: int
    total_fields: int
    issues: tuple[ValidationIssue, ...] = field(default_factory=tuple)


def _normalize_input(
    data: AnonymizerInput,
    *,
    limit: int | None = None,
    check_duplicates: bool = False,
) -> tuple[list[Trajectory], bool, dict[str, dict[str, Any]]]:
    """Convert any supported input wrapper into canonical `Trajectory` objects.

    Returns `(trajectories, is_text_records, metadata_by_id)`.
    """
    metadata_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(data, TextRecordsInput):
        records = data.records[:limit] if limit is not None else data.records
        out_trajs = [
            Trajectory(
                sample_id=rec.id,
                messages=(Message(role="user", content=rec.text),),
            )
            for rec in records
        ]
        for rec in records:
            if rec.metadata:
                metadata_by_id[rec.id] = dict(rec.metadata)
        is_text = True
    elif isinstance(data, TrajectoryInput):
        adapter = production if data.format == "production" else canonical
        items = data.trajectories[:limit] if limit is not None else data.trajectories
        out_trajs = [
            item if isinstance(item, Trajectory) else adapter(mapping(item))
            for item in items
        ]
        is_text = False
    elif isinstance(data, JsonlFileInput):
        opener = gzip.open if data.path.suffix == ".gz" else open
        out_trajs = []
        is_text = data.format == "text"
        adapter = production if data.format == "production" else canonical
        with opener(data.path, "rt", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    raw = mapping(JSON.validate_json(line))
                    if is_text:
                        rec = TextRecord.model_validate(raw)
                        out_trajs.append(
                            Trajectory(
                                sample_id=rec.id,
                                messages=(Message(role="user", content=rec.text),),
                            )
                        )
                        if rec.metadata:
                            metadata_by_id[rec.id] = dict(rec.metadata)
                    else:
                        out_trajs.append(adapter(raw))
                except Exception as error:
                    raise ValueError(f"{data.path}:{line_no}: {error}") from error
                if limit is not None and len(out_trajs) >= limit:
                    break
    else:
        out_trajs = list(data[:limit] if limit is not None else data)
        is_text = False

    if check_duplicates:
        seen: set[str] = set()
        for traj in out_trajs:
            if traj.sample_id in seen:
                raise ValueError(
                    f"Duplicate sample_id {traj.sample_id!r}; provide unique IDs"
                )
            seen.add(traj.sample_id)

    return out_trajs, is_text, metadata_by_id


def _run_sync[T](coro: Any) -> T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    coro.close()
    raise RuntimeError(
        "Cannot call synchronous run()/preview() inside a running event loop; "
        "use `await anonymizer.arun(...)` or `await anonymizer.apreview(...)` instead."
    )


class Anonymizer:
    """High-level PII anonymizer exposing `preview()`, `run()`, and `validate()`."""

    def __init__(
        self,
        config: AnonymizerConfig | None = None,
        *,
        inference: Inference | None = None,
        detector: Detector | None = None,
    ) -> None:
        self.config = config or AnonymizerConfig()
        self._injected_inference = inference
        self._injected_detector = detector

    def _build_runtime(
        self,
    ) -> tuple[Store, Inference, Detector | None, Pipeline, tempfile.TemporaryDirectory[str] | None]:
        temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if self.config.state_dir is not None:
            state_dir = Path(self.config.state_dir)
        else:
            temp_dir = tempfile.TemporaryDirectory(prefix="pii_mask_state_")
            state_dir = Path(temp_dir.name)
        store = Store(state_dir, self.config.budget_usd)

        if self._injected_inference is not None:
            inf: Inference = self._injected_inference
        else:
            inf = OrchestratorGateway(
                InferenceConfig(
                    base_url=self.config.base_url,
                    api_key=self.config.api_key,
                    api_key_env=self.config.api_key_env,
                    recall_model=self.config.recall_model,
                    review_model=self.config.review_model,
                    decision_model=self.config.decision_model,
                    recall_fallbacks=self.config.recall_fallbacks,
                    review_max_output_tokens=self.config.review_max_output_tokens,
                    use_flex_tier=self.config.use_flex_tier,
                    concurrency=self.config.concurrency,
                    requests_per_second=self.config.requests_per_second,
                    timeout_seconds=self.config.timeout_seconds,
                ),
                store,
            )

        det: Detector | None = self._injected_detector
        if det is None and self.config.detector_backend != "lexical-only":
            if not self.config.detector_url:
                raise ValueError(
                    f"detector_url is required when detector_backend={self.config.detector_backend!r}; "
                    "set detector_backend='lexical-only' to run without a neural detector"
                )
            det_cls = (
                PiiTracer
                if self.config.detector_backend == "pii-tracer"
                else Gliner
            )
            det = det_cls(
                self.config.detector_url,
                store,
                revision=self.config.detector_revision,
                concurrency=self.config.detector_concurrency,
            )

        recall_instr = policy.RECALL
        local_instr = policy.LOCAL
        review_instr = (
            policy.DETAILED_REVIEW if self.config.detailed_review else policy.REVIEW
        )

        pipeline = Pipeline(
            det,
            inf,
            store,
            detector_parallelism=self.config.detector_parallelism,
            local_parallelism=self.config.local_parallelism,
            recall_instruction=recall_instr,
            local_instruction=local_instr,
            review_instruction=review_instr,
            rules=self.config.rules,
            protected_rules=self.config.protected_rules,
            auto_audit_context=self.config.auto_audit_context,
        )
        return store, inf, det, pipeline, temp_dir

    async def arun(
        self,
        data: AnonymizerInput,
        *,
        limit: int | None = None,
        output_path: Path | None = None,
        include_held: bool = False,
    ) -> AnonymizeResult:
        """Asynchronously anonymize all trajectories or text records."""
        started = time.monotonic()
        trajectories, is_text, metadata_by_id = _normalize_input(
            data, limit=limit, check_duplicates=True
        )
        store, inf, det, pipeline, temp_dir = self._build_runtime()
        counts = {"complete": 0, "held": 0, "failed": 0}
        outcomes: list[SampleOutcome] = []
        sem = asyncio.Semaphore(max(1, self.config.concurrency))
        fatal_types = (
            BudgetExceededError,
            openai.AuthenticationError,
            openai.PermissionDeniedError,
        )

        async def process_one(source: Trajectory) -> SampleOutcome:
            async with sem:
                t0 = time.monotonic()
                meta = metadata_by_id.get(source.sample_id, {})
                try:
                    result = await pipeline.run(source)
                    text_out = (
                        result.trajectory.messages[0].content
                        if is_text and result.trajectory.messages
                        else None
                    )
                    return SampleOutcome(
                        sample_id=source.sample_id,
                        status=result.status,
                        trajectory=result.trajectory,
                        text=text_out,
                        result=result,
                        elapsed_seconds=time.monotonic() - t0,
                        metadata=meta,
                    )
                except fatal_types:
                    raise
                except Exception as error:
                    cause = error.__cause__
                    detail = f"{type(error).__name__}: {error}"
                    if cause is not None:
                        detail = f"{detail} ({type(cause).__name__}: {cause})"
                    return SampleOutcome(
                        sample_id=source.sample_id,
                        status="failed",
                        trajectory=None,
                        text=None,
                        error=detail,
                        elapsed_seconds=time.monotonic() - t0,
                        metadata=meta,
                    )

        try:
            tasks = [asyncio.create_task(process_one(t)) for t in trajectories]
            try:
                outcomes = list(await asyncio.gather(*tasks))
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            for outcome in outcomes:
                counts[outcome.status] = counts.get(outcome.status, 0) + 1
            cost_breakdown = store.costs()
            total_cost = store.total_spend()
            unpriced_calls = int(cost_breakdown["attempts_without_cost_receipt"])
        finally:
            if det is not None and self._injected_detector is None and hasattr(det, "aclose"):
                await det.aclose()
            if self._injected_inference is None and hasattr(inf, "aclose"):
                await inf.aclose()
            store.close()
            if temp_dir is not None:
                temp_dir.cleanup()

        if output_path is not None:
            admitted_statuses = {"complete", "held"} if include_held else {"complete"}
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as fh:
                for outcome in outcomes:
                    if outcome.status not in admitted_statuses:
                        continue
                    if is_text and outcome.text is not None:
                        record: dict[str, Any] = {
                            "id": outcome.sample_id,
                            "text": outcome.text,
                            "status": outcome.status,
                        }
                        if outcome.metadata:
                            record["metadata"] = outcome.metadata
                        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    elif outcome.trajectory is not None:
                        fh.write(outcome.trajectory.model_dump_json() + "\n")

        return AnonymizeResult(
            outcomes=tuple(outcomes),
            counts=counts,
            total_cost_usd=total_cost,
            elapsed_seconds=time.monotonic() - started,
            output_path=output_path,
            unpriced_calls=unpriced_calls,
        )

    def run(
        self,
        data: AnonymizerInput,
        *,
        limit: int | None = None,
        output_path: Path | None = None,
        include_held: bool = False,
    ) -> AnonymizeResult:
        """Synchronously anonymize all trajectories or text records."""
        return _run_sync(
            self.arun(
                data,
                limit=limit,
                output_path=output_path,
                include_held=include_held,
            )
        )

    async def apreview(
        self,
        data: AnonymizerInput,
        *,
        limit: int = 5,
    ) -> AnonymizeResult:
        """Asynchronously preview anonymization on the first `limit` samples."""
        return await self.arun(data, limit=limit)

    def preview(
        self,
        data: AnonymizerInput,
        *,
        limit: int = 5,
    ) -> AnonymizeResult:
        """Synchronously preview anonymization on the first `limit` samples."""
        return _run_sync(self.apreview(data, limit=limit))

    async def aaudit_contexts(self, data: AnonymizerInput) -> list[ContextResult]:
        """Audit and cache all unique system/tool contexts in `data`."""
        trajectories, _, _ = _normalize_input(data)
        store, inf, det, pipeline, temp_dir = self._build_runtime()
        try:
            seen: dict[str, ContextResult] = {}
            for traj in trajectories:
                ctx = await pipeline.context(traj, cached_only=False)
                seen[ctx.key] = ctx
            return list(seen.values())
        finally:
            if det is not None and self._injected_detector is None and hasattr(det, "aclose"):
                await det.aclose()
            if self._injected_inference is None and hasattr(inf, "aclose"):
                await inf.aclose()
            store.close()
            if temp_dir is not None:
                temp_dir.cleanup()

    def validate(self, data: AnonymizerInput) -> ValidationResult:
        """Validate schema, editable field extraction, and duplicate IDs without LLM calls."""
        issues: list[ValidationIssue] = []
        try:
            trajectories, _, _ = _normalize_input(data)
        except Exception as error:
            return ValidationResult(
                valid=False,
                sample_count=0,
                total_fields=0,
                issues=(ValidationIssue(sample_id="*", code="parse_error", message=str(error)),),
            )

        seen: set[str] = set()
        total_fields = 0
        for traj in trajectories:
            if traj.sample_id in seen:
                issues.append(
                    ValidationIssue(
                        sample_id=traj.sample_id,
                        code="duplicate_id",
                        message=f"Duplicate sample_id {traj.sample_id!r}",
                    )
                )
            seen.add(traj.sample_id)
            try:
                extracted = fields(traj, protected_rules=self.config.protected_rules)
                total_fields += len(extracted)
            except Exception as error:
                issues.append(
                    ValidationIssue(
                        sample_id=traj.sample_id,
                        code="field_extraction_error",
                        message=str(error),
                    )
                )
        return ValidationResult(
            valid=len(issues) == 0,
            sample_count=len(trajectories),
            total_fields=total_fields,
            issues=tuple(issues),
        )
