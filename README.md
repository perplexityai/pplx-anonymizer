# pplx-anonymizer

Context-aware PII anonymization for long-context agentic trajectories, powered by the [Perplexity Orchestrator API](https://docs.perplexity.ai/docs/orchestrator/models) (or any OpenAI-compatible endpoint).

## Why `pplx-anonymizer`

Standard NER-based PII anonymization pipelines break on long agentic trajectories in several ways:

- **Cross-turn leakage:** recurring PII leaks across messages, tool arguments, and observations.
- **Structural corruption:** edits break structured fields such as embedded JSON in tool calls and tool outputs.
- **Over-masking:** over-emphasizing recall redacts non-sensitive tokens such as code identifiers, file paths, and public figures or entities.
- **Incoherent replacements:** stateless or templated replacement breaks coreference across turns (e.g., replacing "John" and "John Smith" with unrelated names).

`pplx-anonymizer` addresses these failure modes with four components:

1. **Deterministic structural protection**: parses trajectories into editable text fields (including nested JSON strings in tool calls and outputs), applies pluggable secret/token rules first, and guarantees valid JSON after every edit.
2. **System/tool context audit**: audits system prompts and tool schemas once per unique context and caches approved aliases.
3. **Candidate detection**: combines neural detection via [`PII-Tracer`](https://huggingface.co/perplexity-ai/PII-Tracer), lexical detectors, and lightweight user-turn LLM detection for recall.
4. **Draft masking + full-trajectory review & final edit**: resolves candidates into an initial masked draft, then reviews the full trajectory to apply final repair edits for cross-turn alias coherence, residual PII, and over-masking (with a confirmation check whenever repair edits are applied).

## Architecture

```mermaid
flowchart TD
    In[Input Trajectories] --> Rules[Parse & Deterministic Rules]
    Rules --> Ctx[System/Tool Context Audit]
    Rules --> Detect[Candidate Detection]
    Ctx --> Draft[Draft Masking]
    Detect --> Draft
    Draft --> Review[Full-Trajectory Review & Final Edit]
    Review -->|Pass| Pass[complete]
    Review -->|Fail-Closed| Fail[held / failed]
```

All LLM calls route through an OpenAI-compatible inference gateway with SQLite response caching, spend budgets, and bounded retries.

## Installation

```bash
uv pip install -e ".[dev]"
```

Set your Perplexity API key (used by default with `https://api.perplexity.ai/orchestrator/v1`):

```bash
export PERPLEXITY_API_KEY="pplx-..."
```

## Data Handling & Caching

- **What is sent to the API:** Editable text fields of input trajectories or records are sent to your configured `base_url` (by default `https://api.perplexity.ai/orchestrator/v1`) for user-turn candidate recall, candidate-level local decisions, system/tool context audit, and full-trajectory review. Custom deterministic `Rule` redactions run locally before any LLM call, and spans matched by `ProtectedSpanRule` are excluded from editable fields. When using `detector_backend="pii-tracer"` or `"gliner"`, editable text chunks are sent only to your configured `detector_url`.
- **What is cached locally:** `Store` writes a mode-`0600` SQLite database (`receipts.sqlite`) under `state_dir` containing content-hashed LLM/detector responses, audited system/tool contexts, and per-call cost and latency receipts. When `state_dir` is omitted in `run()` or `preview()`, a temporary directory is used and deleted when the call finishes. Set `state_dir` to a private path for resumable runs and review your API provider's data retention terms before sending sensitive inputs.

## Quickstart (Python SDK)

```python
from pii_mask import Anonymizer, AnonymizerConfig, TextRecord, TextRecordsInput

config = AnonymizerConfig(
    recall_model="openai/gpt-6-luna",             # Stage 1: user-turn candidate recall
    review_model="openai/gpt-6.2-sol",            # Stages 2-3: local decisions & full-trajectory review
    detector_backend="lexical-only",              # No GPU required; or "pii-tracer" with detector_url="http://127.0.0.1:8097/detect"
)

anonymizer = Anonymizer(config)
records = TextRecordsInput(
    records=[
        TextRecord(
            id="doc-1",
            text="Please invoice Elena Rostova at elena.rostova@northstar.example.",
        )
    ]
)

preview = anonymizer.preview(records, limit=1)
print(preview.texts)
```

For lower cost in batch production on Flex-supported models (such as `openai/gpt-6.1-sol`), set `use_flex_tier=True` (or `--flex-tier` in the CLI); note that Flex tier can occasionally drop individual requests under load.

## Optional `PII-Tracer` GPU Server

To run with `detector_backend="pii-tracer"`, install the detector extra on a CUDA GPU machine and start the sidecar server (default port `8097`, `/detect` and `/detect-batch`):

```bash
uv pip install -e ".[detector]"
pii-mask-tracer --host 127.0.0.1 --port 8097
```

Without a GPU, set `detector_backend="lexical-only"` (or `--detector-backend lexical-only`).

## CLI

```bash
# Validate schema and editable field extraction (no LLM calls)
pii-mask validate examples/synthetic_trajectories.jsonl --input-format production

# Preview anonymization on the first 3 trajectories (no GPU required)
pii-mask preview examples/synthetic_trajectories.jsonl --input-format production --limit 3 --detector-backend lexical-only

# Run full anonymization (writes only complete trajectories in canonical format)
pii-mask run examples/synthetic_trajectories.jsonl --input-format production -o masked.jsonl --detector-backend pii-tracer --detector-url http://127.0.0.1:8097/detect

# See examples/README.md and examples/expected_synthetic_output.jsonl for a self-contained verification walkthrough.

# Sharded batch stages (writes content-addressed outcome files + manifest.json)
pii-mask stage --stage contexts --input data.jsonl --output out/
pii-mask stage --stage bodies --input data.jsonl --output out/ --shards 4 --detector-url http://127.0.0.1:8097/detect
```

## Custom Rules & Protected Spans

```python
import re
from pii_mask import AnonymizerConfig, ProtectedSpanRule, regex_rule

config = AnonymizerConfig(
    rules=(
        regex_rule("acme_token", r"\bacme_[A-Za-z0-9]{24}\b", prefix="REDACTED_ACME_"),
    ),
    protected_rules=(
        ProtectedSpanRule("public_docs", re.compile(r"https://docs\.example\.com/\S+")),
    ),
)
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
