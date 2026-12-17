# Synthetic Verification Example

This directory provides a self-contained synthetic trajectory (`synthetic_trajectories.jsonl`) and a verified reference output (`expected_synthetic_output.jsonl`) so reviewers and partners can verify end-to-end masking behavior without production data or a GPU.

## 1. Offline Schema & Field Extraction Check (No API Key)

```bash
pii-mask validate examples/synthetic_trajectories.jsonl --input-format production
```

Expected output:

```json
{
  "valid": true,
  "sample_count": 1,
  "total_fields": 7,
  "issues": []
}
```

## 2. End-to-End Masking Run

```bash
export PERPLEXITY_API_KEY="pplx-..."
pii-mask run examples/synthetic_trajectories.jsonl \
  --input-format production \
  --detector-backend lexical-only \
  -o masked.jsonl
```

Expected summary (cost and elapsed time vary slightly by run):

```json
{
  "output_path": "masked.jsonl",
  "counts": {
    "complete": 1,
    "held": 0,
    "failed": 0
  }
}
```

## 3. Verifying the Masked Output

Compare `masked.jsonl` against [`expected_synthetic_output.jsonl`](expected_synthetic_output.jsonl). Because surrogate names and emails are LLM-generated, exact alias strings may vary between runs (for example, `Ava Mercer` / `ava.mercer@private.test` mapped to `Nora Whitaker` / `nora.whitaker@example.com` in the reference output), while the following invariants hold:

- **Zero residual PII:** `Ava`, `Mercer`, and `ava.mercer@private.test` do not appear anywhere in `masked.jsonl`.
- **Cross-turn coreference coherence:** The same surrogate name and email appear consistently across the system prompt, user message, assistant reasoning, tool-call JSON arguments, tool result, and final answer.
- **Structural JSON integrity:** `messages[2].tool_calls[0].function.arguments` remains valid escaped JSON with the newline and quotes intact.
- **Non-PII preservation:** The synthetic preview URL in the tool result is preserved unchanged.
