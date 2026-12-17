"""Perplexity Orchestrator API (and OpenAI-compatible) inference gateway.

Handles model routing, bounded retry/fallback chains, OpenAI Flex tier gating,
SQLite response caching, and per-call cost/latency receipts.
"""

import asyncio
import json
import logging
import os
import random
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Literal, Protocol, runtime_checkable

import openai
from pydantic import JsonValue, ValidationError

from pii_mask.models import ReviewRoute
from pii_mask.store import Store, digest

ORCHESTRATOR_BASE_URL = "https://api.perplexity.ai/orchestrator/v1"
DEFAULT_API_KEY_ENV = "PERPLEXITY_API_KEY"

logger = logging.getLogger(__name__)
_WARNED_UNPRICED_MODELS: set[str] = set()

RECALL_TRANSPORT_ATTEMPTS = 2
RECALL_VALIDATION_ATTEMPTS = 2

# Per-million-token USD pricing from https://docs.perplexity.ai/docs/orchestrator/models
# Format: model_id -> (input_le_272k, input_gt_272k, output_le_272k, output_gt_272k, cache_read_le_272k, cache_read_gt_272k)
ORCHESTRATOR_PRICING_PER_1M: dict[str, tuple[float, float, float, float, float, float]] = {
    "perplexity/glm-5.3": (1.40, 1.40, 4.40, 4.40, 0.26, 0.26),
    "perplexity/glm-5.3-flash": (0.15, 0.15, 0.50, 0.50, 0.03, 0.03),
    "perplexity/deepseek-v4-pro-0813": (1.32, 1.32, 3.96, 3.96, 0.044, 0.044),
    "perplexity/kimi-k3": (3.00, 3.00, 15.00, 15.00, 0.30, 0.30),
    "openai/gpt-6.2-sol": (2.00, 4.00, 10.00, 15.00, 0.10, 0.20),
    "openai/gpt-6.2-astra": (8.00, 16.00, 40.00, 60.00, 0.40, 0.80),
    "openai/gpt-6.1-sol": (2.00, 4.00, 10.00, 15.00, 0.10, 0.20),
    "openai/gpt-6.1-terra": (1.00, 2.00, 5.00, 7.50, 0.05, 0.10),
    "openai/gpt-6-astra": (10.00, 20.00, 50.00, 75.00, 1.00, 2.00),
    "openai/gpt-6-sol": (2.00, 4.00, 10.00, 15.00, 0.20, 0.40),
    "openai/gpt-6-luna": (0.10, 0.20, 0.50, 0.75, 0.01, 0.02),
    "openai/gpt-5.6-sol": (5.00, 10.00, 30.00, 45.00, 0.50, 1.00),
    "openai/gpt-5.6-terra": (2.00, 4.00, 12.00, 18.00, 0.20, 0.40),
    "openai/gpt-5.6-luna": (0.20, 0.40, 1.20, 1.80, 0.02, 0.04),
    "anthropic/claude-opus-5-5": (4.00, 4.00, 20.00, 20.00, 0.20, 0.20),
    "anthropic/claude-sonnet-5-5": (2.00, 2.00, 10.00, 10.00, 0.10, 0.10),
    "anthropic/claude-haiku-5-5": (0.10, 0.50, 0.50, 2.50, 0.01, 0.05),
    "google/gemini-4-carbon": (4.00, 4.00, 20.00, 20.00, 0.20, 0.20),
    "google/gemini-4-neon": (3.00, 3.00, 15.00, 15.00, 0.15, 0.15),
    "google/gemini-3.8-flash": (0.75, 0.75, 3.75, 3.75, 0.075, 0.075),
}

# Models that reject service_tier="flex" with HTTP 400 on Orchestrator API
FLEX_UNSUPPORTED_OPENAI_MODELS = frozenset({"openai/gpt-6.2-sol", "openai/gpt-6.2-astra"})

Stage = Literal[
    "recall",
    "local",
    "context",
    "context_confirmation",
    "review",
    "review_confirmation",
]

REVIEW_ROUTES: ContextVar[list[ReviewRoute] | None] = ContextVar(
    "review_routes", default=None
)


@contextmanager
def capture_review_routes() -> Iterator[list[ReviewRoute]]:
    routes: list[ReviewRoute] = []
    token = REVIEW_ROUTES.set(routes)
    try:
        yield routes
    finally:
        REVIEW_ROUTES.reset(token)


def supports_flex(model: str) -> bool:
    """Return True if the Orchestrator API accepts service_tier='flex' for this model."""
    if model in FLEX_UNSUPPORTED_OPENAI_MODELS:
        return False
    return model.startswith("openai/")


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
    *,
    flex: bool = False,
) -> float | None:
    """Compute approximate USD cost using published Orchestrator API rates."""
    rates = ORCHESTRATOR_PRICING_PER_1M.get(model)
    if rates is None:
        return None
    in_lo, in_hi, out_lo, out_hi, cache_lo, cache_hi = rates
    threshold = 100_000 if model == "anthropic/claude-haiku-5-5" else 272_000
    high = prompt_tokens > threshold
    in_rate = in_hi if high else in_lo
    out_rate = out_hi if high else out_lo
    cache_rate = cache_hi if high else cache_lo
    uncached = max(0, prompt_tokens - cached_tokens)
    cost = (
        (uncached * in_rate) + (cached_tokens * cache_rate) + (completion_tokens * out_rate)
    ) / 1_000_000.0
    if flex and supports_flex(model):
        cost *= 0.5
    return cost


@dataclass(frozen=True)
class Route:
    model: str
    effort: Literal["low", "high"]
    flex: bool


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration for Perplexity Orchestrator API or any OpenAI-compatible endpoint."""

    base_url: str = ORCHESTRATOR_BASE_URL
    api_key: str | None = None
    api_key_env: str = DEFAULT_API_KEY_ENV
    recall_model: str = "openai/gpt-6-luna"
    review_model: str = "openai/gpt-6.2-sol"
    decision_model: str | None = None
    recall_fallbacks: tuple[str, ...] = (
        "anthropic/claude-haiku-5-5",
        "openai/gpt-5.6-luna",
    )
    review_max_output_tokens: int = 65536
    default_output_tokens: int = 16384
    use_flex_tier: bool = False
    concurrency: int = 64
    requests_per_second: float = 16.0
    timeout_seconds: float = 900.0
    reservation_usd: float = 0.0
    max_request_chars: int = 900_000

    @property
    def effective_decision_model(self) -> str:
        return self.decision_model or self.review_model

    def resolve_api_key(self) -> str:
        key = self.api_key or os.environ.get(self.api_key_env, "")
        if not key:
            raise ValueError(
                f"Missing API key: set {self.api_key_env} or pass InferenceConfig(api_key=...)"
            )
        return key

    def route(self, stage: Stage) -> Route:
        if stage == "recall":
            return Route(self.recall_model, "low", False)
        if stage in {"review", "review_confirmation"}:
            return Route(
                self.review_model,
                "high",
                self.use_flex_tier and supports_flex(self.review_model),
            )
        decision = self.effective_decision_model
        return Route(
            decision,
            "low" if stage == "local" else "high",
            self.use_flex_tier and supports_flex(decision),
        )

    def attempts(self, stage: Stage) -> list[Route]:
        primary = self.route(stage)
        decision = self.effective_decision_model
        decision_flex = self.use_flex_tier and supports_flex(decision)
        decision_regular = Route(decision, primary.effort, False)
        match stage:
            case "recall":
                return [primary] * RECALL_TRANSPORT_ATTEMPTS + [
                    Route(model, primary.effort, False)
                    for model in self.recall_fallbacks
                ]
            case "review" | "review_confirmation" if primary.model != decision:
                if decision_flex:
                    return [primary, replace(decision_regular, flex=True), decision_regular]
                return [primary, decision_regular]
            case _ if primary.flex:
                return [primary, primary, replace(primary, flex=False)]
            case _:
                return [primary, primary, primary]


class IncompleteResponse(ValueError):
    """A model response ended before completing its structured output."""


class RetryExhausted(RuntimeError):
    """A single case exhausted its model attempts; unrelated cases may continue."""


class InvalidResponse(ValueError):
    """A completed answer failed format or edit validation."""

    def __init__(self, message: str, response: str = "") -> None:
        super().__init__(message)
        self.response = response


async def validate_completion[T](
    complete: Callable[[dict[str, JsonValue]], Awaitable[str]],
    payload: dict[str, JsonValue],
    validate: Callable[[str], T],
    *,
    retry_transport: bool = False,
) -> T:
    """Allow one retry, sharing that allowance with transport when requested."""
    request = payload
    for attempt in range(2):
        response = ""
        try:
            response = await complete(request)
        except RetryExhausted:
            if attempt or not retry_transport:
                raise
            continue
        except IncompleteResponse as error:
            if attempt:
                raise
            feedback = str(error)
        else:
            try:
                return validate(response)
            except ValueError as error:
                feedback = (
                    str(error.errors(include_input=False, include_url=False))
                    if isinstance(error, ValidationError)
                    else str(error)
                )
                if attempt:
                    raise InvalidResponse(feedback) from error
        request = {
            **payload,
            "correction": {
                "error": feedback,
                "previous_response": response,
                "instruction": (
                    "Return a corrected complete answer in the format required by the "
                    "stage instruction. Use exact current-field text for edits, preserve "
                    "embedded JSON, and keep explanations concise. Do not omit candidates."
                ),
            },
        }
    raise RuntimeError("Corrective attempts exhausted")


def is_flex_unavailable(error: BaseException) -> bool:
    if isinstance(error, openai.APIStatusError):
        text = str(error).lower()
        return "flex_unavailable" in text or (
            error.status_code == 429 and "flex" in text
        )
    return False


class Inference(Protocol):
    @property
    def fingerprint(self) -> str: ...

    async def complete(
        self, stage: Stage, instruction: str, payload: JsonValue
    ) -> str: ...


@runtime_checkable
class ValidatedInference(Protocol):
    """Optional transport-owned validation to share retry and fallback budgets."""

    async def complete_validated[T](
        self,
        stage: Stage,
        instruction: str,
        payload: dict[str, JsonValue],
        validate: Callable[[str], T],
        *,
        fallback_instruction: str | None = None,
    ) -> T: ...


class OrchestratorGateway:
    """Async gateway to Perplexity Orchestrator API (OpenAI Chat Completions format)."""

    def __init__(
        self,
        config: InferenceConfig,
        store: Store,
        *,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        if (
            config.concurrency < 1
            or config.requests_per_second <= 0
            or config.timeout_seconds <= 0
        ):
            raise ValueError("Invalid inference limits")
        if config.review_max_output_tokens < 1 or config.default_output_tokens < 1:
            raise ValueError("Invalid output token limits")
        self.config = config
        self.store = store
        self._owns_client = client is None
        self.client = client or openai.AsyncOpenAI(
            api_key=config.resolve_api_key(),
            base_url=config.base_url,
            max_retries=0,
            timeout=config.timeout_seconds,
        )
        self.slots = asyncio.Semaphore(config.concurrency)
        self.pacing = asyncio.Lock()
        self.next_request = 0.0

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.close()

    @property
    def fingerprint(self) -> str:
        return digest(
            {
                "version": 7,
                "transport": "orchestrator_openai",
                "base_url": self.config.base_url,
                "decision_model": self.config.effective_decision_model,
                "recall_model": self.config.recall_model,
                "recall_fallbacks": list(self.config.recall_fallbacks),
                "review_model": self.config.review_model,
                "review_max_output_tokens": self.config.review_max_output_tokens,
                "default_output_tokens": self.config.default_output_tokens,
                "use_flex_tier": self.config.use_flex_tier,
                "timeout_seconds": self.config.timeout_seconds,
            }
        )

    async def pace(self) -> None:
        async with self.pacing:
            await asyncio.sleep(max(0.0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + 1.0 / self.config.requests_per_second

    async def complete(self, stage: Stage, instruction: str, payload: JsonValue) -> str:
        return await self._run(stage, instruction, payload, lambda response: response)

    async def complete_validated[T](
        self,
        stage: Stage,
        instruction: str,
        payload: dict[str, JsonValue],
        validate: Callable[[str], T],
        *,
        fallback_instruction: str | None = None,
    ) -> T:
        if stage == "recall":
            return await self._recall_validated(instruction, payload, validate)
        return await self._run(
            stage, instruction, payload, validate, fallback_instruction
        )

    async def _recall_validated[T](
        self,
        instruction: str,
        payload: dict[str, JsonValue],
        validate: Callable[[str], T],
    ) -> T:
        request = payload
        last_error: Exception | None = None
        for _ in range(RECALL_VALIDATION_ATTEMPTS):
            try:
                return await self._run("recall", instruction, request, validate)
            except (InvalidResponse, IncompleteResponse) as error:
                last_error = error
                response = error.response if isinstance(error, InvalidResponse) else ""
                request = {
                    **payload,
                    "correction": {
                        "error": str(error),
                        "previous_response": response,
                        "instruction": (
                            "Return a corrected complete answer in the required format, "
                            "preserving exact source text."
                        ),
                    },
                }
        raise RetryExhausted(
            "Recall stage exhausted its corrective attempt"
        ) from last_error

    async def _run[T](
        self,
        stage: Stage,
        instruction: str,
        payload: JsonValue,
        validate: Callable[[str], T],
        fallback_instruction: str | None = None,
    ) -> T:
        primary = self.config.route(stage)
        request = payload
        last_error: Exception | None = None
        previous_model = primary.model
        routes = self.config.attempts(stage)
        for attempt, route in enumerate(routes):
            if route.model != previous_model:
                request = payload
            selected_instruction = (
                instruction
                if route.model == primary.model
                else (fallback_instruction or instruction)
            )
            try:
                return await self._complete(
                    stage, selected_instruction, request, route, validate
                )
            except (
                openai.APIError,
                TimeoutError,
                IncompleteResponse,
                InvalidResponse,
            ) as error:
                if stage == "recall" and isinstance(
                    error, (IncompleteResponse, InvalidResponse)
                ):
                    raise
                # Non-retryable auth/billing errors surface immediately on every stage
                if (
                    isinstance(error, openai.APIStatusError)
                    and error.status_code in {401, 402, 403}
                ):
                    raise
                last_error = error
                if isinstance(error, InvalidResponse) and isinstance(payload, dict):
                    request = {
                        **payload,
                        "correction": {
                            "error": str(error),
                            "previous_response": error.response,
                            "instruction": (
                                "Return a corrected complete answer in the required format, "
                                "preserving exact current-field text and embedded JSON."
                            ),
                        },
                    }
                previous_model = route.model
                if attempt + 1 < len(routes):
                    await asyncio.sleep(
                        min(30.0, 1.5**attempt) + random.uniform(0, 0.5)
                    )
        raise RetryExhausted(
            "Model request exhausted its attempt chain"
        ) from last_error

    async def _complete[T](
        self,
        stage: Stage,
        instruction: str,
        payload: JsonValue,
        route: Route,
        validate: Callable[[str], T],
    ) -> T:
        request_text = json.dumps(payload, ensure_ascii=False)
        if len(instruction) + len(request_text) > self.config.max_request_chars:
            raise ValueError(
                "Request exceeds configured size limit; no truncation is allowed"
            )
        key = digest(
            {
                "gateway": self.fingerprint,
                "stage": stage,
                "instruction": instruction,
                "payload": payload,
                "route": [route.model, route.effort, route.flex],
            }
        )
        result = self.store.get("call:" + key)
        if result is None:
            async with self.slots:
                await self.pace()
                result = await self.request(stage, instruction, request_text, route, key)
        try:
            validated = validate(result)
        except ValueError as error:
            feedback = (
                str(error.errors(include_input=False, include_url=False))
                if isinstance(error, ValidationError)
                else str(error)
            )
            raise InvalidResponse(feedback, result) from error
        self.store.put("call:" + key, result)
        review_routes = REVIEW_ROUTES.get()
        if stage in {"review", "review_confirmation"} and isinstance(review_routes, list):
            review_routes.append(
                ReviewRoute(
                    stage=stage,  # type: ignore[arg-type]
                    model=route.model,
                    flex=route.flex,
                    request_key=key,
                )
            )
        return validated

    async def _create_completion(
        self, stage: Stage, route: Route, instruction: str, request_text: str
    ) -> openai.types.chat.ChatCompletion:
        max_tokens = (
            self.config.review_max_output_tokens
            if stage in {"review", "review_confirmation", "context", "context_confirmation"}
            else self.config.default_output_tokens
        )
        kwargs: dict[str, object] = {
            "model": route.model,
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": request_text},
            ],
            "max_completion_tokens": max_tokens,
            "reasoning_effort": route.effort,
        }
        if route.flex and supports_flex(route.model):
            kwargs["service_tier"] = "flex"
        return await self.client.chat.completions.create(**kwargs)  # type: ignore[arg-type]

    async def request(
        self, stage: Stage, instruction: str, request_text: str, route: Route, key: str
    ) -> str:
        call_id = self.store.reserve(key, stage, self.config.reservation_usd)
        started = time.monotonic()
        try:
            async with asyncio.timeout(self.config.timeout_seconds):
                response = await self._create_completion(
                    stage, route, instruction, request_text
                )
        except BaseException as error:
            status_code = (
                error.status_code if isinstance(error, openai.APIStatusError) else None
            )
            request_id = (
                error.request_id if isinstance(error, openai.APIStatusError) else None
            )
            self.store.finish(
                call_id,
                None,
                time.monotonic() - started,
                json.dumps(
                    {
                        "error_type": type(error).__name__,
                        "status_code": status_code,
                        "model": route.model,
                        "requested_tier": "flex" if route.flex else "default",
                        "flex_unavailable": is_flex_unavailable(error),
                        "request_id": request_id,
                    }
                ),
            )
            raise

        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        cached_tokens = 0
        if usage and usage.prompt_tokens_details and usage.prompt_tokens_details.cached_tokens:
            cached_tokens = usage.prompt_tokens_details.cached_tokens
        cost = estimate_cost_usd(
            route.model,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            flex=route.flex,
        )
        if cost is None and usage is not None:
            reported_cost = getattr(usage, "cost", None)
            if isinstance(reported_cost, (int, float)) and reported_cost >= 0:
                cost = float(reported_cost)
        if cost is None and route.model not in _WARNED_UNPRICED_MODELS:
            _WARNED_UNPRICED_MODELS.add(route.model)
            logger.warning(
                "No built-in pricing for model %r; call cost will be counted as unpriced",
                route.model,
            )
        choice = response.choices[0] if response.choices else None
        finish_reason = choice.finish_reason if choice else None
        text = (choice.message.content or "") if choice and choice.message else ""
        receipt = {
            "id": response.id,
            "model": route.model,
            "served_model": response.model,
            "requested_tier": "flex" if route.flex else "default",
            "requested_effort": route.effort,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "estimated_cost_usd": cost,
        }
        self.store.finish(
            call_id, cost, time.monotonic() - started, json.dumps(receipt)
        )
        if str(finish_reason) not in {"stop", "end_turn"}:
            raise IncompleteResponse(
                f"Model response finished with {finish_reason!r}; produce a concise complete structured answer"
            )
        return text
