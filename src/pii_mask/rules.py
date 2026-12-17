"""Pluggable deterministic redaction rules and protected-metadata span rules.

By default, no vendor-specific rules are active. Callers can pass custom ``Rule``
instances (for deterministic credential/token masking) and ``ProtectedSpanRule``
instances (for harness/runtime metadata that must remain outside editable text).
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

from pii_mask.models import Trajectory

DEFAULT_REDACTED_PREFIX = "REDACTED_TOKEN_"


@dataclass(frozen=True)
class Rule:
    """Deterministic regex redaction rule.

    The pattern may define a named capture group ``token``; if absent, the full
    match is replaced with ``f"{prefix}{sha256(value)[:12]}"``.
    """

    name: str
    pattern: re.Pattern[str]
    prefix: str = DEFAULT_REDACTED_PREFIX


def regex_rule(
    name: str,
    pattern: str | re.Pattern[str],
    *,
    prefix: str = DEFAULT_REDACTED_PREFIX,
) -> Rule:
    """Convenience constructor for a deterministic regex `Rule`."""
    compiled = re.compile(pattern) if isinstance(pattern, str) else pattern
    return Rule(name=name, pattern=compiled, prefix=prefix)


@dataclass(frozen=True)
class ProtectedSpanRule:
    """Pattern identifying non-editable runtime metadata inside user messages.

    The pattern may define a named capture group ``metadata``; if absent, the
    full match is excluded from editable fields while preserving every byte.
    """

    name: str
    pattern: re.Pattern[str]


def session_content_parts(
    content: str,
    protected_rules: Sequence[ProtectedSpanRule] = (),
) -> tuple[str, ...]:
    """Alternate editable text and protected metadata, preserving every source byte.

    Returns an odd-length tuple ``(editable_0, protected_0, editable_1, ...)``.
    When no protected spans match, returns ``(content,)``.
    """
    if not protected_rules:
        return (content,)
    matches: list[tuple[int, int]] = []
    for rule in protected_rules:
        for match in rule.pattern.finditer(content):
            span = (
                match.span("metadata")
                if "metadata" in rule.pattern.groupindex
                else match.span()
            )
            if span[0] < span[1]:
                matches.append(span)
    if not matches:
        return (content,)
    matches.sort()
    non_overlapping: list[tuple[int, int]] = []
    cursor = 0
    for start, end in matches:
        if start >= cursor:
            non_overlapping.append((start, end))
            cursor = end
    parts: list[str] = []
    pos = 0
    for start, end in non_overlapping:
        parts.append(content[pos:start])
        parts.append(content[start:end])
        pos = end
    parts.append(content[pos:])
    return tuple(parts)


def resolve(
    trajectory: Trajectory,
    *,
    aliases_from: Trajectory | None = None,
    rules: Sequence[Rule] = (),
    protected_rules: Sequence[ProtectedSpanRule] = (),
) -> tuple[Trajectory, dict[str, str], int]:
    """Apply deterministic redaction rules consistently across all editable fields."""
    if not rules:
        return trajectory, {}, 0
    from pii_mask.text import apply_spans, fields

    discovery = trajectory if aliases_from is None else aliases_from
    replacements: dict[str, str] = {}
    for field in fields(discovery, protected_rules=protected_rules):
        for rule in rules:
            for match in rule.pattern.finditer(field.text):
                token = (
                    match.group("token")
                    if "token" in rule.pattern.groupindex
                    else match.group(0)
                )
                replacements[token] = (
                    rule.prefix + hashlib.sha256(token.encode()).hexdigest()[:12]
                )
    if not replacements:
        return trajectory, {}, 0
    spans: list[tuple[int, int, int, str]] = []
    pattern = re.compile(
        "|".join(
            re.escape(token)
            for token in sorted(replacements, key=len, reverse=True)
        )
    )
    for field in fields(trajectory, protected_rules=protected_rules):
        spans.extend(
            (field.id, match.start(), match.end(), replacements[match.group()])
            for match in pattern.finditer(field.text)
        )
    return (
        apply_spans(trajectory, tuple(spans), protected_rules=protected_rules),
        replacements,
        len(spans),
    )


def verify_resolved(
    trajectory: Trajectory,
    replacements: dict[str, str],
    *,
    protected_rules: Sequence[ProtectedSpanRule] = (),
) -> None:
    """Verify no deterministically resolved secret was reintroduced by later stages."""
    if not replacements:
        return
    from pii_mask.text import fields

    for field in fields(trajectory, protected_rules=protected_rules):
        if any(token in field.text for token in replacements):
            raise ValueError("A deterministically resolved token was reintroduced")
