"""Pinned PII-Tracer wire contract shared by the CPU client and GPU service.

Reference: PII-Trace technical report — https://r2cdn.perplexity.ai/research/PII-Trace-202609.pdf
"""

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TRACER_MODEL = "perplexity-ai/PII-Tracer"
TRACER_REVISION = "d25c16f2e57e321f6d2527715c01df9112f956f5"
TRACER_LABELS = frozenset(
    {
        "private_person",
        "account_number",
        "private_url",
        "private_date",
        "private_address",
        "private_email",
        "private_phone",
        "other_pii",
        "secret",
    }
)


class TracerEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str
    label: str


class TracerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Literal["perplexity-ai/PII-Tracer"]
    revision: str
    offset_unit: Literal["unicode_codepoints"]
    coverage: tuple[tuple[int, int], ...]
    entities: tuple[TracerEntity, ...]


class TracerBatchItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text_sha256: str
    result: TracerResponse


class TracerBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    results: tuple[TracerBatchItem, ...]


def windows(
    text: str, token_count: Callable[[str], int]
) -> tuple[tuple[int, int], ...]:
    result: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + 6000, len(text))
        # predict() truncates implicitly. Bound every window with the identical
        # tokenizer first, including special tokens, so no suffix can disappear.
        while token_count(text[start:end]) > 4096:
            end = start + (end - start) // 2
            if end == start:
                raise ValueError("A single character exceeds the model token limit")
        result.append((start, end))
        if end == len(text):
            break
        start = end - min(240, (end - start) // 4)
    return tuple(result)
