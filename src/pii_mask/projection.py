"""Reversible views of known runtime envelopes embedded in tool-result text.

Paths use None to cross a JSON-encoded string. Unknown payloads stay intact,
including numeric values and keys: an arbitrary ``id`` is not runtime metadata.
"""

import json
import re
from dataclasses import dataclass

from pydantic import JsonValue, TypeAdapter

JSON = TypeAdapter(JsonValue)
PROJECTION_VERSION = 2
BRIDGE_CALL = re.compile(r"(?:tool|call|remotebox|pc)_[A-Za-z0-9_-]{12,}")


def metadata_keys(
    value: dict[str, JsonValue], *, external_text: bool = False
) -> frozenset[str]:
    """Recognize standard tool/message envelopes by shape, never by a single key."""
    call_id = value.get("call_id")
    if (
        isinstance(call_id, str)
        and BRIDGE_CALL.fullmatch(call_id)
        and value.get("action") in ("execute", "get_schema")
        and isinstance(value.get("ok"), bool)
    ):
        return frozenset({"call_id", "action", "ok"})
    if (
        value.get("type") == "text"
        and isinstance(value.get("text"), str)
        and value.keys() <= {"type", "text", "cache_control", "phase"}
    ):
        return frozenset({"type", "cache_control", "phase"})
    if (
        external_text
        and isinstance(value.get("text"), str)
        and value.keys() <= {"text", "cache_control", "phase"}
    ):
        return frozenset({"cache_control", "phase"})
    return frozenset()


@dataclass(frozen=True)
class Fragment:
    path: tuple[str | int | None, ...]
    text: str
    json_value: bool = False


def unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key in tool output")
        result[key] = value
    return result


def decode(text: str) -> JsonValue:
    return JSON.validate_python(json.loads(text, object_pairs_hook=unique_object))


@dataclass(frozen=True)
class ProjectedValue:
    path: tuple[str | int | None, ...]
    value: JsonValue

    def materialize(self) -> Fragment:
        match self.value:
            case str() as text:
                return Fragment(self.path, text)
            case _:
                return Fragment(
                    self.path, json.dumps(self.value, ensure_ascii=False), True
                )


def projected_values(
    value: JsonValue,
    path: tuple[str | int | None, ...],
    *,
    depth: int,
    external_text: bool,
) -> tuple[ProjectedValue, ...] | None:
    match depth >= 24:
        case True:
            return None
    match value:
        case str() if value.lstrip().startswith(("{", "[")):
            try:
                parsed = decode(value)
            except (ValueError, RecursionError):
                return None
            return projected_values(
                parsed, (*path, None), depth=depth + 1, external_text=False
            )
        case dict() as mapping:
            excluded = metadata_keys(mapping, external_text=external_text)
            items = mapping.items()
            child_external_text = mapping.keys() == {"Text"}
        case list() as values:
            excluded = frozenset()
            items = enumerate(values)
            child_external_text = False
        case _:
            return None
    children: list[ProjectedValue] = []
    changed = bool(excluded)
    for key, child in items:
        match key in excluded:
            case True:
                continue
        nested = projected_values(
            child,
            (*path, key),
            depth=depth + 1,
            external_text=child_external_text,
        )
        match nested:
            case None:
                children.append(ProjectedValue((*path, key), child))
            case _:
                children.extend(nested)
                changed = True
    match changed:
        case True:
            return tuple(children)
        case False:
            return None


def fragments(
    value: JsonValue,
    path: tuple[str | int | None, ...] = (),
    *,
    depth: int = 0,
    external_text: bool = False,
) -> tuple[tuple[Fragment, ...], bool]:
    """Serialize only retained fields, not every ancestor and discarded subtree."""
    projected = projected_values(value, path, depth=depth, external_text=external_text)
    if projected is None:
        return (ProjectedValue(path, value).materialize(),), False
    return tuple(item.materialize() for item in projected), True


def replace(
    value: JsonValue, path: tuple[str | int | None, ...], replacement: JsonValue
) -> JsonValue:
    """Replace one projected fragment, re-encoding only its ancestor strings."""
    if not path:
        return replacement
    head, *tail = path
    if head is None and isinstance(value, str):
        updated = replace(decode(value), tuple(tail), replacement)
        return json.dumps(updated, ensure_ascii=False)
    if isinstance(value, dict) and isinstance(head, str):
        value[head] = replace(value[head], tuple(tail), replacement)
        return value
    if isinstance(value, list) and isinstance(head, int):
        value[head] = replace(value[head], tuple(tail), replacement)
        return value
    raise ValueError("Projected edit path does not match the source")
