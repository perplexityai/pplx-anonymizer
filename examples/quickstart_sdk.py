"""Quickstart example for the pplx-anonymizer Python SDK."""

import os
from pathlib import Path

from pii_mask import (
    Anonymizer,
    AnonymizerConfig,
    JsonlFileInput,
    TextRecord,
    TextRecordsInput,
)


def main() -> None:
    # Uses Perplexity Orchestrator API (https://api.perplexity.ai/orchestrator/v1)
    # and reads PERPLEXITY_API_KEY from the environment.
    config = AnonymizerConfig(
        recall_model="openai/gpt-6-luna",
        review_model="openai/gpt-6.2-sol",
        detector_backend="lexical-only",  # Or "pii-tracer" with detector_url="http://127.0.0.1:8097/detect"
    )
    anonymizer = Anonymizer(config)

    # 1. Validate a trajectory file without making any LLM calls
    sample_file = Path(__file__).parent / "synthetic_trajectories.jsonl"
    validation = anonymizer.validate(JsonlFileInput(path=sample_file, format="production"))
    print(
        f"Validated {validation.sample_count} trajectories "
        f"({validation.total_fields} editable fields), valid={validation.valid}"
    )

    # 2. Preview anonymization on plain-text records (requires PERPLEXITY_API_KEY)
    records = TextRecordsInput(
        records=[
            TextRecord(
                id="doc-1",
                text="Please invoice Elena Rostova at elena.rostova@northstar.example or 415-555-0192.",
            )
        ]
    )
    if os.environ.get("PERPLEXITY_API_KEY"):
        result = anonymizer.preview(records, limit=1)
        print(result.texts)
    else:
        print("Set PERPLEXITY_API_KEY to run live preview on:", [r.id for r in records.records])


if __name__ == "__main__":
    main()
