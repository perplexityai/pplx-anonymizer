"""Grounded detector candidates and lexical recall never authorize masking.

Primary neural detector: PII-Tracer (https://r2cdn.perplexity.ai/research/PII-Trace-202609.pdf).
"""

import asyncio
import hashlib
import logging
import random
import re
from itertools import cycle
from typing import Protocol

import httpx
import meteorjson as orjson
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from pii_mask.models import Candidate, Occurrence, RecallValue, TextField
from pii_mask.rules import DEFAULT_REDACTED_PREFIX
from pii_mask.store import Store, digest
from pii_mask.tracer import (
    TRACER_LABELS,
    TRACER_MODEL,
    TracerBatchResponse,
    TracerResponse,
)

logger = logging.getLogger(__name__)

LABELS = (
    "first_name",
    "last_name",
    "email",
    "phone_number",
    "user_name",
    "street_address",
    "city",
    "state",
    "country",
    "postcode",
    "coordinate",
    "date_of_birth",
    "age",
    "occupation",
    "company_name",
    "organization_name",
    "university",
    "place_name",
    "url",
    "ipv4",
    "ipv6",
    "api_key",
    "password",
    "http_cookie",
    "account_number",
    "customer_id",
    "employee_id",
    "device_identifier",
    "unique_id",
    "file_path",
    "filename",
    "hostname",
    "server_name",
    "jwt",
    "bearer_token",
    "private_key",
    "access_token",
)
PATTERNS = (
    (
        "email",
        re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ),
    (
        "api_key",
        re.compile(r"\b(?:sk-|hf_|gh[pousr]_|xox[baprs]-)[A-Za-z0-9_-]{12,}\b"),
    ),
    (
        "api_key",
        re.compile(
            r"\b[A-Z0-9]{2,}(?:[-_](?:SECRET|TOKEN|API[_-]?KEY|PRIVATE[_-]?KEY))[-_][A-Za-z0-9_-]{12,}\b"
        ),
    ),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ),
    (
        "ipv4",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
    ),
    (
        "device_identifier",
        re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b"),
    ),
    (
        "url",
        re.compile(
            r"https?://(?:www\.)?perplexity\.ai/computer/tasks/[0-9a-fA-F-]{36}"
        ),
    ),
)


DETECTOR_PREFIX = "detector:"
JSON_HEADERS = {"Content-Type": "application/json"}


class Detector(Protocol):
    async def detect(self, text: str) -> tuple[RecallValue, ...]: ...


class Entity(BaseModel):
    model_config = ConfigDict(extra="ignore")
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str
    label: str


class Entities(BaseModel):
    entities: tuple[Entity, ...]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    content: str


class Choice(BaseModel):
    model_config = ConfigDict(extra="ignore")
    message: ChatMessage


class DetectorResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    choices: tuple[Choice, ...] = Field(min_length=1)


class HttpDetector:
    def __init__(
        self,
        endpoint: str,
        store: Store,
        *,
        revision: str,
        concurrency: int = 4,
        max_attempts: int = 3,
        cached_only: bool = False,
    ) -> None:
        if concurrency < 1 or max_attempts < 1 or not revision:
            raise ValueError("Detector concurrency and revision must be specified")
        self.max_attempts = max_attempts
        self.concurrency = concurrency
        self.endpoints = tuple(value.strip() for value in endpoint.split(","))
        match all(self.endpoints) and len(set(self.endpoints)) == len(self.endpoints):
            case False:
                raise ValueError("Detector endpoints must be nonempty and distinct")
        self.routes = cycle(range(len(self.endpoints)))
        self.store = store
        self.revision = revision
        self.cached_only = cached_only
        self.slots = asyncio.Semaphore(concurrency)
        self.client: httpx.AsyncClient | None = None

    async def aclose(self) -> None:
        if self.client is not None:
            await self.client.aclose()
            self.client = None

    async def request(
        self, payload: dict[str, JsonValue], *, batch: bool = False
    ) -> httpx.Response:
        if self.cached_only:
            raise ValueError("Detector cache miss; complete the detect stage first")
        route = next(self.routes)
        body = orjson.dumps(payload)
        for attempt in range(self.max_attempts):
            try:
                async with self.slots:
                    if self.client is None:
                        # Retire idle connections quickly while retaining the shared
                        # client and its bounded connection pool.
                        self.client = httpx.AsyncClient(
                            timeout=180,
                            limits=httpx.Limits(
                                max_connections=self.concurrency,
                                max_keepalive_connections=self.concurrency,
                                keepalive_expiry=1.0,
                            ),
                        )
                    endpoint = self.endpoints[(route + attempt) % len(self.endpoints)]
                    match batch:
                        case True:
                            endpoint += "-batch"
                    response = await self.client.post(
                        endpoint, content=body, headers=JSON_HEADERS
                    )
                    response.raise_for_status()
            except (
                httpx.NetworkError,
                httpx.TimeoutException,
                httpx.RemoteProtocolError,
            ) as error:
                if attempt + 1 == self.max_attempts:
                    raise
                error_type = type(error).__name__
            except httpx.HTTPStatusError as error:
                if (
                    error.response.status_code not in {429, 502, 503, 504}
                    or attempt + 1 == self.max_attempts
                ):
                    raise
                error_type = f"HTTP{error.response.status_code}"
            else:
                return response
            # Detection is read-only. Retry the identical chunk, not the whole
            # trajectory; never reset a client used by other in-flight calls.
            logger.warning(
                "detector_retry attempt=%d error_type=%s", attempt + 1, error_type
            )
            await asyncio.sleep(0.25 * 2**attempt + random.uniform(0, 0.1))
        raise RuntimeError("Detector attempts exhausted")


class Gliner(HttpDetector):
    async def detect(self, text: str) -> tuple[RecallValue, ...]:
        key = DETECTOR_PREFIX + digest(
            {
                "revision": self.revision,
                "text": text,
                "labels": list(LABELS),
                "threshold": 0.35,
            }
        )
        cached = self.store.get(key)
        cache_hit = cached is not None
        if cached is None:
            payload: dict[str, JsonValue] = {
                "model": "nvidia/gliner-pii",
                "messages": [{"role": "user", "content": text}],
                "labels": list(LABELS),
                "threshold": 0.35,
                "chunk_length": 1200,
                "overlap": 120,
                "flat_ner": True,
                "batch_size": 8,
            }
            response = await self.request(payload)
            envelope = DetectorResponse.model_validate_json(response.content)
            cached = envelope.choices[0].message.content
        entities = Entities.model_validate_json(cached)
        for entity in entities.entities:
            if text[entity.start : entity.end] != entity.text:
                raise ValueError("GLiNER returned an ungrounded span")
        if not cache_hit:
            self.store.put(key, cached)
        return tuple(
            RecallValue(value=entity.text, label=entity.label)
            for entity in entities.entities
        )


class PiiTracer(HttpDetector):
    def __init__(
        self,
        endpoint: str,
        store: Store,
        *,
        revision: str,
        concurrency: int = 4,
        max_attempts: int = 3,
        cached_only: bool = False,
    ) -> None:
        normalized = ",".join(
            value.strip().rstrip("/")
            if value.strip().rstrip("/").endswith("/detect")
            else value.strip().rstrip("/") + "/detect"
            for value in endpoint.split(",")
            if value.strip()
        )
        super().__init__(
            normalized,
            store,
            revision=revision,
            concurrency=concurrency,
            max_attempts=max_attempts,
            cached_only=cached_only,
        )

    def cache_key(self, text: str) -> str:
        return DETECTOR_PREFIX + digest(
            {
                "backend": "pii-tracer-v1",
                "model": TRACER_MODEL,
                "revision": self.revision,
                "text": text,
            }
        )

    async def detect(self, text: str) -> tuple[RecallValue, ...]:
        key = self.cache_key(text)
        cached = self.store.get(key)
        if cached is None:
            response = await self.request({"text": text, "revision": self.revision})
            raw = response.text
        else:
            raw = cached
        result = TracerResponse.model_validate_json(raw)
        values = self.validate(text, result)
        if cached is None:
            self.store.put(key, raw)
        return values

    def check_batch(self, texts: tuple[str, ...]) -> None:
        if not 1 <= len(texts) <= 64 or not all(
            endpoint.endswith("/detect") for endpoint in self.endpoints
        ):
            raise ValueError(
                "Batched detection needs 1-64 texts and a /detect endpoint"
            )

    async def detect_many(
        self, texts: tuple[str, ...]
    ) -> list[tuple[RecallValue, ...]]:
        self.check_batch(texts)
        resolved: dict[str, tuple[RecallValue, ...]] = {}
        missing: list[str] = []
        for text in dict.fromkeys(texts):
            cached = self.store.get(self.cache_key(text))
            if cached is None:
                missing.append(text)
            else:
                resolved[text] = self.validate(
                    text, TracerResponse.model_validate_json(cached)
                )
        if missing:
            resolved.update(
                zip(missing, await self.infer_many(tuple(missing)), strict=True)
            )
        return [resolved[text] for text in texts]

    async def infer_many(self, texts: tuple[str, ...]) -> list[tuple[RecallValue, ...]]:
        """Detect texts known to be uncached and commit them together."""
        self.check_batch(texts)
        response = await self.request(
            {"texts": list(texts), "revision": self.revision}, batch=True
        )
        batch = TracerBatchResponse.model_validate_json(response.content)
        if len(batch.results) != len(texts):
            raise ValueError("PII-Tracer returned an incomplete batch")
        values: list[tuple[RecallValue, ...]] = []
        writes: list[tuple[str, str]] = []
        for text, item in zip(texts, batch.results, strict=True):
            if item.text_sha256 != hashlib.sha256(text.encode()).hexdigest():
                raise ValueError("PII-Tracer batch text identity mismatch")
            values.append(self.validate(text, item.result))
            writes.append((self.cache_key(text), item.result.model_dump_json()))
        # Commit only after every response passes identity, coverage and span checks.
        self.store.put_many(writes)
        return values

    def validate(self, text: str, result: TracerResponse) -> tuple[RecallValue, ...]:
        if result.revision != self.revision:
            raise ValueError(
                "PII-Tracer revision differs from the requested checkpoint"
            )
        covered = 0
        for start, end in result.coverage:
            if not 0 <= start <= covered < end <= len(text):
                raise ValueError("PII-Tracer returned incomplete or invalid coverage")
            covered = end
        if covered != len(text):
            raise ValueError("PII-Tracer silently truncated the supplied text")
        for entity in result.entities:
            if (
                not 0 <= entity.start < entity.end <= len(text)
                or text[entity.start : entity.end] != entity.text
                or entity.label not in TRACER_LABELS
            ):
                raise ValueError("PII-Tracer returned an ungrounded or invalid span")
        return tuple(
            RecallValue(value=entity.text, label=entity.label)
            for entity in result.entities
        )


def chunks(text: str, size: int = 6000, overlap: int = 240) -> tuple[str, ...]:
    if size <= overlap or overlap < 0:
        raise ValueError("Invalid detector chunk sizes")
    return tuple(
        text[start : start + size] for start in range(0, len(text), size - overlap)
    )


def lexical(text: str) -> tuple[RecallValue, ...]:
    return tuple(
        RecallValue(value=match.group(), label=label)
        for label, pattern in PATTERNS
        for match in pattern.finditer(text)
    )


def candidates(
    source_fields: tuple[TextField, ...], proposals: tuple[RecallValue, ...]
) -> tuple[Candidate, ...]:
    labels: dict[str, set[str]] = {}
    for proposal in proposals:
        if DEFAULT_REDACTED_PREFIX not in proposal.value:
            labels.setdefault(proposal.value, set()).add(proposal.label)
    result: list[Candidate] = []
    for value in sorted(labels):
        occurrences: list[Occurrence] = []
        contexts: list[str] = []
        for field in source_fields:
            for match in re.finditer(re.escape(value), field.text):
                start, end = match.span()
                left_continues = bool(
                    value[0].isalnum() and start and field.text[start - 1].isalnum()
                )
                right_continues = (
                    value[-1].isalnum()
                    and end < len(field.text)
                    and field.text[end].isalnum()
                )
                if left_continues and re.search(
                    r"\\(?:[nrt]|u000[aAdD9])$", field.text[:start]
                ):
                    left_continues = False
                if left_continues or right_continues:
                    continue
                occurrences.append(Occurrence(field_id=field.id, start=start, end=end))
                if len(contexts) < 4:
                    contexts.append(
                        field.text[
                            max(0, start - 120) : min(len(field.text), end + 120)
                        ]
                    )
        if occurrences:
            result.append(
                Candidate(
                    id=len(result),
                    value=value,
                    labels=tuple(sorted(labels[value])),
                    occurrences=tuple(occurrences),
                    contexts=tuple(contexts),
                )
            )
    return tuple(result)


def batches(values: tuple[Candidate, ...]) -> tuple[tuple[Candidate, ...], ...]:
    result: list[tuple[Candidate, ...]] = []
    batch: list[Candidate] = []
    size = 0
    for value in values:
        length = len(value.model_dump_json())
        if batch and (len(batch) >= 32 or size + length > 24000):
            result.append(tuple(batch))
            batch, size = [], 0
        batch.append(value)
        size += length
    if batch:
        result.append(tuple(batch))
    return tuple(result)
