# Changelog

All notable changes to `pplx-anonymizer` will be documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-16

### Added
- Initial open-source release of `pplx-anonymizer` (`pii-mask` Python SDK and CLI).
- Deterministic JSON-safe structural field extraction and pluggable regex secret rules.
- First-pass neural PII detection via [`PII-Tracer`](https://huggingface.co/perplexity-ai/PII-Tracer) ([paper](https://r2cdn.perplexity.ai/research/PII-Trace-202609.pdf)), with optional `GLiNER` and `lexical-only` modes.
- Architectural model routing via Perplexity Orchestrator API (or any OpenAI-compatible endpoint): `recall_model` (default `openai/gpt-6-luna`) for Stage 1 user-turn recall and `review_model` (default `openai/gpt-6.2-sol`, with optional `decision_model` override) for Stage 2 local decisions, shared-context audit, and Stage 3 full-trajectory review.
