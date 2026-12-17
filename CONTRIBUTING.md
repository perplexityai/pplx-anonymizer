# Contributing to `pplx-anonymizer`

Thank you for your interest in contributing to `pplx-anonymizer`.

## Code of Conduct

All contributors and maintainers are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Development Setup

```bash
uv pip install -e ".[dev]"
```

Run linting and unit tests before opening a pull request:

```bash
ruff check src tests examples
pytest
```

## Pull Request Process

1. **Open an issue first** for non-trivial changes, policy updates, or new detector backends so we can align on scope.
2. **Keep PRs focused** with unit tests covering new behavior or bug fixes. Never commit real user data, PII, or API keys in tests or examples — use synthetic fixtures only.
3. **Review & Triage:** We review issues and pull requests as capacity allows, with no guaranteed response time. All PRs require passing CI (`ruff` + `pytest`) and maintainer approval.

## Security & Privacy Issues

Do **not** open public GitHub issues for security vulnerabilities or PII leakage bugs. See [SECURITY.md](SECURITY.md) for responsible disclosure instructions.
