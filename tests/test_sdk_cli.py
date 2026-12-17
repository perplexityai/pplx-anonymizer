"""Tests for the Python SDK, pluggable rules, protected spans, and CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from pydantic import JsonValue

from pii_mask import (
    Anonymizer,
    AnonymizerConfig,
    Function,
    JsonlFileInput,
    Message,
    ProtectedSpanRule,
    TextRecord,
    TextRecordsInput,
    ToolCall,
    Trajectory,
    TrajectoryInput,
    regex_rule,
)
from pii_mask.cli import main as cli_main
from pii_mask.detection import PiiTracer
from pii_mask.inference import Stage
from pii_mask.store import Store
from pii_mask.tracer import TRACER_REVISION


class StubInference:
    """Deterministic stub inference implementing the `Inference` protocol for offline tests."""

    @property
    def fingerprint(self) -> str:
        return "stub-inference-v1"

    async def complete(
        self, stage: Stage, instruction: str, payload: JsonValue
    ) -> str:
        assert isinstance(payload, dict)
        if stage == "recall":
            text = str(payload.get("text", ""))
            cands = []
            if "Elena Rostova" in text:
                cands.append({"value": "Elena Rostova", "label": "person"})
            return json.dumps({"candidates": cands})

        if stage == "local":
            decisions = []
            for cand in payload.get("candidates", []):  # type: ignore[union-attr]
                val = str(cand["value"])
                cid = int(cand["id"])
                if "@" in val:
                    decisions.append(
                        {
                            "id": cid,
                            "action": "mask",
                            "replacement": "claire.mercer@cedarbrook.example",
                            "occurrences": "all",
                            "reason": "personal email",
                        }
                    )
                elif val == "Elena Rostova":
                    decisions.append(
                        {
                            "id": cid,
                            "action": "mask",
                            "replacement": "Claire Mercer",
                            "occurrences": "all",
                            "reason": "person name",
                        }
                    )
                else:
                    decisions.append(
                        {
                            "id": cid,
                            "action": "preserve",
                            "replacement": "",
                            "occurrences": (),
                            "reason": "non-pii",
                        }
                    )
            return json.dumps({"decisions": decisions})

        if stage in {"context", "context_confirmation", "review", "review_confirmation"}:
            return 'submit_review(verdict="acceptable", issues=[], edits=[])'

        raise AssertionError(f"Unexpected stage: {stage}")


def test_sdk_text_records_and_custom_rules(tmp_path: Path) -> None:
    cfg = AnonymizerConfig(
        detector_backend="lexical-only",
        rules=(regex_rule("acme_secret", r"\bacme_[0-9a-z]{12}\b", prefix="REDACTED_ACME_"),),
        protected_rules=(
            ProtectedSpanRule("public_docs", re.compile(r"https://docs\.example\.com/\S+")),
        ),
        state_dir=tmp_path / "state",
    )
    anon = Anonymizer(cfg, inference=StubInference())
    records = TextRecordsInput(
        records=[
            TextRecord(
                id="doc-1",
                text=(
                    "Contact Elena Rostova at elena.rostova@northstar.example "
                    "with token acme_1234567890ab (see https://docs.example.com/guide)."
                ),
            )
        ]
    )
    out_file = tmp_path / "masked.jsonl"
    result = anon.run(records, output_path=out_file)
    assert result.counts["complete"] == 1
    assert out_file.exists()

    masked_text = result.texts[0].text
    assert "Elena Rostova" not in masked_text
    assert "elena.rostova@northstar.example" not in masked_text
    assert "acme_1234567890ab" not in masked_text
    assert "Claire Mercer" in masked_text
    assert "claire.mercer@cedarbrook.example" in masked_text
    assert "REDACTED_ACME_" in masked_text
    assert "https://docs.example.com/guide" in masked_text


def test_sdk_trajectory_preserves_json_tool_calls(tmp_path: Path) -> None:
    traj = Trajectory(
        sample_id="traj-1",
        messages=(
            Message(role="system", content="You are a helpful coding assistant."),
            Message(role="user", content="Email Elena Rostova at elena.rostova@northstar.example."),
            Message(
                role="assistant",
                content=None,
                tool_calls=(
                    ToolCall(
                        id="tc_1",
                        function=Function(
                            name="send_email",
                            arguments=json.dumps(
                                {
                                    "to": "elena.rostova@northstar.example",
                                    "body": "Hello Elena Rostova",
                                }
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    anon = Anonymizer(
        AnonymizerConfig(detector_backend="lexical-only", state_dir=tmp_path / "state"),
        inference=StubInference(),
    )
    res = anon.preview(TrajectoryInput(trajectories=[traj]), limit=1)
    assert res.counts["complete"] == 1
    masked_traj = res.trajectories[0]
    tool_args = json.loads(masked_traj.messages[2].tool_calls[0].function.arguments)
    assert tool_args["to"] == "claire.mercer@cedarbrook.example"
    assert tool_args["body"] == "Hello Claire Mercer"


def test_cli_validate_synthetic_examples() -> None:
    sample_path = (
        Path(__file__).resolve().parents[1] / "examples" / "synthetic_trajectories.jsonl"
    )
    if sample_path.exists():
        exit_code = cli_main(["validate", str(sample_path), "--input-format", "production"])
        assert exit_code == 0
    anon = Anonymizer()
    report = anon.validate(JsonlFileInput(path=sample_path, format="production"))
    assert report.valid is True
    assert report.sample_count > 0


def test_sdk_guardrails_detector_url_metadata_duplicates_and_held(tmp_path: Path) -> None:
    # Missing detector_url raises instead of silently falling back to lexical-only
    anon_missing = Anonymizer(
        AnonymizerConfig(detector_backend="pii-tracer", detector_url=None),
        inference=StubInference(),
    )
    with pytest.raises(ValueError, match="detector_url is required"):
        anon_missing.run(TextRecordsInput(records=[TextRecord(id="d1", text="hello")]))

    # PiiTracer normalizes bare host:port URLs to /detect
    store = Store(tmp_path / "tracer_state", budget_usd=1.0)
    try:
        det = PiiTracer("http://127.0.0.1:8097", store, revision=TRACER_REVISION)
        assert det.endpoints == ("http://127.0.0.1:8097/detect",)
    finally:
        store.close()

    # Metadata preservation + duplicate ID rejection + limit on run()
    anon = Anonymizer(
        AnonymizerConfig(detector_backend="lexical-only", state_dir=tmp_path / "s1"),
        inference=StubInference(),
    )
    res = anon.run(
        TextRecordsInput(
            records=[
                TextRecord(id="d1", text="Hello Elena Rostova", metadata={"src": "unit"}),
                TextRecord(id="d2", text="Second record"),
            ]
        ),
        limit=1,
    )
    assert len(res.texts) == 1
    assert res.texts[0].metadata == {"src": "unit"}

    with pytest.raises(ValueError, match="Duplicate sample_id"):
        anon.run(
            TextRecordsInput(
                records=[
                    TextRecord(id="dup", text="a"),
                    TextRecord(id="dup", text="b"),
                ]
            )
        )

    # Held trajectories are excluded from output_path by default (fail-closed)
    class HoldReviewInference(StubInference):
        async def complete(
            self, stage: Stage, instruction: str, payload: JsonValue
        ) -> str:
            if stage == "review":
                return 'submit_review(verdict="review", issues=["ambiguous"], edits=[])'
            return await super().complete(stage, instruction, payload)

    anon_hold = Anonymizer(
        AnonymizerConfig(detector_backend="lexical-only", state_dir=tmp_path / "s2"),
        inference=HoldReviewInference(),
    )
    out_file = tmp_path / "held_out.jsonl"
    held_res = anon_hold.run(
        TextRecordsInput(records=[TextRecord(id="h1", text="Hello Elena Rostova")]),
        output_path=out_file,
    )
    assert held_res.counts["held"] == 1
    assert out_file.read_text(encoding="utf-8") == ""
