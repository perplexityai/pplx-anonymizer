"""CLI entrypoint for pplx-anonymizer (`pii-mask preview | run | validate | stage`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from pii_mask.inference import (
    DEFAULT_API_KEY_ENV,
    ORCHESTRATOR_BASE_URL,
    OrchestratorGateway,
)
from pii_mask.runner import (
    inference_config,
    make_pipeline,
    private_write,
    rows,
    run_bodies,
)
from pii_mask.sdk import Anonymizer, AnonymizerConfig, JsonlFileInput
from pii_mask.store import Store
from pii_mask.tracer import TRACER_REVISION


def _add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--base-url",
        default=ORCHESTRATOR_BASE_URL,
        help=f"OpenAI-compatible API base URL (default: {ORCHESTRATOR_BASE_URL})",
    )
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help=f"Environment variable holding API key (default: {DEFAULT_API_KEY_ENV})",
    )
    parser.add_argument(
        "--recall-model",
        default="openai/gpt-6-luna",
        help="Stage 1 user-turn candidate recall model ID (default: openai/gpt-6-luna)",
    )
    parser.add_argument(
        "--review-model",
        default="openai/gpt-6.2-sol",
        help="Full-trajectory review model ID (default: openai/gpt-6.2-sol)",
    )
    parser.add_argument(
        "--decision-model",
        default=None,
        help="Optional override for Stage 2 local decisions, context audit, and review fallback (defaults to --review-model)",
    )
    parser.add_argument(
        "--flex-tier",
        action="store_true",
        help="Enable flex service tier on models that support it (disabled by default)",
    )
    parser.add_argument(
        "--review-max-output-tokens",
        type=int,
        default=65536,
        help="Max completion tokens for review and context audit stages (default: 65536)",
    )
    parser.add_argument(
        "--detailed-review",
        action="store_true",
        help="Use the expanded review prompt variant",
    )
    parser.add_argument(
        "--detector-backend",
        choices=("pii-tracer", "gliner", "lexical-only"),
        default="pii-tracer",
        help="Detector backend (default: pii-tracer)",
    )
    parser.add_argument(
        "--detector-url",
        default=None,
        help="HTTP URL for PII-Tracer (e.g. http://127.0.0.1:8097/detect) or GLiNER detector server",
    )
    parser.add_argument(
        "--detector-revision",
        default=TRACER_REVISION,
        help=f"Detector model revision recorded in cache keys (default: {TRACER_REVISION})",
    )
    parser.add_argument("--budget-usd", type=float, default=100.0)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--requests-per-second", type=float, default=16.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pii-mask",
        description="Context-aware PII anonymization for long-context agentic trajectories.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. preview
    p_preview = sub.add_parser("preview", help="Preview anonymization on the first N records.")
    p_preview.add_argument("input", type=Path, help="Input .jsonl or .jsonl.gz file")
    p_preview.add_argument(
        "--input-format",
        choices=("canonical", "production", "text"),
        default="canonical",
    )
    p_preview.add_argument("--limit", type=int, default=3)
    p_preview.add_argument("--state-dir", type=Path, default=None)
    _add_common_model_args(p_preview)

    # 2. run
    p_run = sub.add_parser("run", help="Anonymize a JSONL file and write masked output.")
    p_run.add_argument("input", type=Path, help="Input .jsonl or .jsonl.gz file")
    p_run.add_argument("-o", "--output", type=Path, required=True, help="Output .jsonl path")
    p_run.add_argument(
        "--input-format",
        choices=("canonical", "production", "text"),
        default="canonical",
    )
    p_run.add_argument("--state-dir", type=Path, default=None)
    _add_common_model_args(p_run)

    # 3. validate
    p_val = sub.add_parser("validate", help="Validate schema and editable field extraction (no LLM calls).")
    p_val.add_argument("input", type=Path, help="Input .jsonl or .jsonl.gz file")
    p_val.add_argument(
        "--input-format",
        choices=("canonical", "production", "text"),
        default="canonical",
    )

    # 4. stage (sharded batch runner)
    p_stage = sub.add_parser(
        "stage",
        help="Run sharded batch stages (`contexts` then `bodies`) with atomic receipts.",
    )
    p_stage.add_argument("--stage", choices=("contexts", "bodies"), required=True)
    p_stage.add_argument("--input", nargs="+", required=True)
    p_stage.add_argument("--output", required=True)
    p_stage.add_argument("--input-format", choices=("canonical", "production"), default="canonical")
    p_stage.add_argument("--shards", type=int, default=1)
    p_stage.add_argument("--detector-concurrency", type=int, default=32)
    p_stage.add_argument("--detector-parallelism", type=int, default=8)
    p_stage.add_argument("--detector-cached-only", action="store_true")
    p_stage.add_argument("--local-parallelism", type=int, default=3)
    p_stage.add_argument("--reservation-usd", type=float, default=0.0)
    _add_common_model_args(p_stage)

    return parser


def _config_from_args(args: argparse.Namespace) -> AnonymizerConfig:
    return AnonymizerConfig(
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        recall_model=args.recall_model,
        review_model=args.review_model,
        decision_model=args.decision_model,
        use_flex_tier=args.flex_tier,
        review_max_output_tokens=args.review_max_output_tokens,
        detailed_review=args.detailed_review,
        detector_backend=args.detector_backend,
        detector_url=args.detector_url,
        detector_revision=args.detector_revision,
        budget_usd=args.budget_usd,
        concurrency=args.concurrency,
        requests_per_second=args.requests_per_second,
        state_dir=getattr(args, "state_dir", None),
    )


async def _run_contexts_stage(args: argparse.Namespace) -> dict[str, int]:
    output = Path(args.output)
    store = Store(output / "state", args.budget_usd)
    gateway = OrchestratorGateway(inference_config(args, 1), store)
    pipeline = make_pipeline(args, None, gateway, store)
    audited: set[str] = set()
    try:
        for source in rows([Path(p) for p in args.input], args.input_format):
            ctx = await pipeline.context(source, cached_only=False)
            audited.add(ctx.key)
        return {"unique_contexts_audited": len(audited)}
    finally:
        await gateway.aclose()
        store.close()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate":
        anon = Anonymizer()
        report = anon.validate(JsonlFileInput(path=args.input, format=args.input_format))
        print(
            json.dumps(
                {
                    "valid": report.valid,
                    "sample_count": report.sample_count,
                    "total_fields": report.total_fields,
                    "issues": [
                        {"sample_id": i.sample_id, "code": i.code, "message": i.message}
                        for i in report.issues
                    ],
                },
                indent=2,
            )
        )
        return 0 if report.valid else 1

    if args.command == "preview":
        anon = Anonymizer(_config_from_args(args))
        result = anon.preview(
            JsonlFileInput(path=args.input, format=args.input_format),
            limit=args.limit,
        )
        payload: dict[str, object] = {
            "counts": result.counts,
            "total_cost_usd": round(result.total_cost_usd, 6),
            "elapsed_seconds": round(result.elapsed_seconds, 3),
            "samples": [
                {
                    "sample_id": o.sample_id,
                    "status": o.status,
                    "error": o.error,
                    "trajectory": o.trajectory.model_dump(mode="json")
                    if o.trajectory
                    else None,
                    "text": o.text,
                }
                for o in result.outcomes
            ],
        }
        if result.unpriced_calls:
            payload["unpriced_calls"] = result.unpriced_calls
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return (
            0
            if result.counts.get("failed", 0) == 0
            and result.counts.get("held", 0) == 0
            else 1
        )

    if args.command == "run":
        anon = Anonymizer(_config_from_args(args))
        result = anon.run(
            JsonlFileInput(path=args.input, format=args.input_format),
            output_path=args.output,
        )
        run_payload: dict[str, object] = {
            "output_path": str(result.output_path),
            "counts": result.counts,
            "total_cost_usd": round(result.total_cost_usd, 6),
            "elapsed_seconds": round(result.elapsed_seconds, 3),
        }
        if result.unpriced_calls:
            run_payload["unpriced_calls"] = result.unpriced_calls
        non_complete = [
            {
                "sample_id": o.sample_id,
                "status": o.status,
                "error": o.error,
            }
            for o in result.outcomes
            if o.status != "complete"
        ]
        if non_complete:
            run_payload["non_complete"] = non_complete
        print(json.dumps(run_payload, indent=2, ensure_ascii=False))
        return (
            0
            if result.counts.get("failed", 0) == 0
            and result.counts.get("held", 0) == 0
            else 1
        )

    if args.command == "stage":
        if args.stage == "contexts":
            summary = asyncio.run(_run_contexts_stage(args))
            print(json.dumps(summary, indent=2))
            return 0
        body_summary = run_bodies(args)
        manifest_path = Path(args.output) / "manifest.json"
        private_write(
            manifest_path,
            json.dumps(
                {"counts": body_summary.counts, "outcomes": body_summary.outcomes},
                indent=2,
            ),
        )
        print(json.dumps({"counts": body_summary.counts, "manifest": str(manifest_path)}, indent=2))
        return (
            0
            if body_summary.counts.get("failed", 0) == 0
            and body_summary.counts.get("held", 0) == 0
            else 1
        )

    return 2


if __name__ == "__main__":
    sys.exit(main())
