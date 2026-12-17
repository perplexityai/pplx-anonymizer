"""Exact edits over allowed text leaves; structural identifiers are never targets."""

import json
from collections import defaultdict
from collections.abc import Iterator, Sequence
from copy import deepcopy

from pydantic import JsonValue, TypeAdapter

from pii_mask import projection
from pii_mask.models import Edit, TextField, Trajectory
from pii_mask.rules import ProtectedSpanRule, session_content_parts

JSON = TypeAdapter(JsonValue)


def string_leaves(
    value: JsonValue, path: tuple[str | int, ...] = ()
) -> Iterator[tuple[tuple[str | int, ...], str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from string_leaves(child, (*path, index))
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from string_leaves(child, (*path, key))


def fields(
    trajectory: Trajectory,
    *,
    protected_rules: Sequence[ProtectedSpanRule] = (),
) -> tuple[TextField, ...]:
    result: list[TextField] = []
    for index, message in enumerate(trajectory.messages):
        for kind in ("content", "reasoning_content"):
            value = getattr(message, kind)
            if isinstance(value, str):
                parts = (
                    session_content_parts(value, protected_rules)
                    if message.role == "user" and kind == "content"
                    else (value,)
                )
                if len(parts) > 1:
                    first_id = len(result)
                    result.extend(
                        TextField(
                            id=first_id + part // 2,
                            message=index,
                            kind=kind,
                            text=parts[part],
                            content_part=part,
                        )
                        for part in range(0, len(parts), 2)
                    )
                    continue
                projected = (
                    projection.fragments(value)[0]
                    if message.role == "tool" and kind == "content"
                    else (projection.Fragment((), value),)
                )
                for fragment in projected:
                    result.append(
                        TextField(
                            id=len(result),
                            message=index,
                            kind=kind,
                            text=fragment.text,
                            inner_path=fragment.path,
                            json_value=fragment.json_value,
                        )
                    )
        for call_index, call in enumerate(message.tool_calls):
            arguments = JSON.validate_json(call.function.arguments)
            for path, value in string_leaves(arguments):
                result.append(
                    TextField(
                        id=len(result),
                        message=index,
                        kind="arguments",
                        call=call_index,
                        inner_path=path,
                        text=value,
                    )
                )
    return tuple(result)


def replace_leaf(
    value: JsonValue, path: tuple[str | int | None, ...], text: str
) -> JsonValue:
    return projection.replace(value, path, text)


def same_shape(before: JsonValue, after: JsonValue) -> bool:
    if isinstance(before, str):
        return isinstance(after, str)
    if isinstance(before, list) and isinstance(after, list):
        return len(before) == len(after) and all(
            same_shape(a, b) for a, b in zip(before, after, strict=True)
        )
    if isinstance(before, dict) and isinstance(after, dict):
        return before.keys() == after.keys() and all(
            same_shape(value, after[key]) for key, value in before.items()
        )
    return type(before) is type(after) and before == after


def validate_embedded_json(before: JsonValue, after: JsonValue) -> None:
    """Preserve parseable JSON carried inside strings, including nested encodings."""
    pending = [(before, after)]
    while pending:
        old, new = pending.pop()
        if isinstance(old, str) and isinstance(new, str):
            if not old.lstrip().startswith(("{", "[", '"')):
                continue
            try:
                parsed = JSON.validate_json(old)
            except ValueError:
                continue
            try:
                updated = JSON.validate_json(new)
            except ValueError as error:
                raise ValueError("Masking invalidated embedded JSON") from error
            if not same_shape(parsed, updated):
                raise ValueError("Masking changed embedded JSON structure")
            pending.append((parsed, updated))
        elif isinstance(old, list) and isinstance(new, list):
            pending.extend(zip(old, new, strict=True))
        elif isinstance(old, dict) and isinstance(new, dict):
            pending.extend((value, new[key]) for key, value in old.items())


def apply_spans(
    trajectory: Trajectory,
    edits: tuple[tuple[int, int, int, str], ...],
    *,
    protected_rules: Sequence[ProtectedSpanRule] = (),
) -> Trajectory:
    source_fields = fields(trajectory, protected_rules=protected_rules)
    grouped: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for field_id, start, end, replacement in edits:
        if not 0 <= field_id < len(source_fields):
            raise ValueError("Unknown text field")
        grouped[field_id].append((start, end, replacement))
    messages = list(trajectory.messages)
    for field_id, spans in grouped.items():
        field = source_fields[field_id]
        text = field.text
        boundary = len(text)
        for start, end, replacement in sorted(spans, reverse=True):
            if not 0 <= start < end <= boundary:
                raise ValueError("Overlapping or out-of-range edits")
            text = text[:start] + replacement + text[end:]
            boundary = start
        validate_embedded_json(field.text, text)
        message = messages[field.message]
        if field.kind == "arguments":
            if field.call is None:
                raise ValueError("Missing tool call index")
            calls = list(message.tool_calls)
            call = calls[field.call]
            before = JSON.validate_json(call.function.arguments)
            after = replace_leaf(deepcopy(before), field.inner_path, text)
            if not same_shape(before, after):
                raise ValueError("Tool argument structure changed")
            function = call.function.model_copy(
                update={"arguments": json.dumps(after, ensure_ascii=False)}
            )
            calls[field.call] = call.model_copy(update={"function": function})
            messages[field.message] = message.model_copy(
                update={"tool_calls": tuple(calls)}
            )
        else:
            before = getattr(message, field.kind)
            replacement = JSON.validate_json(text) if field.json_value else text
            if field.content_part is not None:
                if not isinstance(before, str):
                    raise ValueError("Missing session content")
                parts = list(session_content_parts(before, protected_rules))
                if field.content_part >= len(parts):
                    raise ValueError("Masking changed the session metadata layout")
                parts[field.content_part] = text
                after = "".join(parts)
            else:
                after = projection.replace(before, field.inner_path, replacement)
            validate_embedded_json(before, after)
            messages[field.message] = message.model_copy(update={field.kind: after})
    result = trajectory.model_copy(update={"messages": tuple(messages)})
    if [field.model_copy(update={"text": ""}) for field in source_fields] != [
        field.model_copy(update={"text": ""})
        for field in fields(result, protected_rules=protected_rules)
    ]:
        raise ValueError("Masking changed the projected field layout")
    return result


def apply_review(
    trajectory: Trajectory,
    edits: tuple[Edit, ...],
    *,
    protected_rules: Sequence[ProtectedSpanRule] = (),
) -> tuple[Trajectory, int]:
    source_fields = fields(trajectory, protected_rules=protected_rules)
    spans: list[tuple[int, int, int, str]] = []
    for edit in edits:
        if edit.original == edit.replacement or not edit.original:
            continue
        candidate_ids = [edit.field_id]
        if len(edit.original) >= 6:
            candidate_ids.extend((edit.field_id - 1, edit.field_id + 1))
        target_id: int | None = None
        for fid in candidate_ids:
            if 0 <= fid < len(source_fields) and edit.original in source_fields[fid].text:
                target_id = fid
                break
        if target_id is None:
            continue
        text = source_fields[target_id].text
        start = text.find(edit.original)
        while start >= 0:
            spans.append(
                (target_id, start, start + len(edit.original), edit.replacement)
            )
            start = text.find(edit.original, start + len(edit.original))
    if edits and not spans:
        raise ValueError("Review edit not grounded in the specified field")
    # Resolve nested/overlapping review edits (e.g. "John Smith" and "Smith")
    # by preferring the longest span first, matching the local stage's policy.
    accepted: list[tuple[int, int, int, str]] = []
    for span in sorted(spans, key=lambda s: (s[1] - s[2], s[0], s[1])):
        if any(
            span[0] == old[0] and span[1] < old[2] and old[1] < span[2]
            for old in accepted
        ):
            continue
        accepted.append(span)
    return (
        apply_spans(trajectory, tuple(accepted), protected_rules=protected_rules),
        len(accepted),
    )
