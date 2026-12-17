"""Bounded independent work and one corrective attempt for invalid model output."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence

from pydantic import JsonValue

from pii_mask.inference import Inference, Stage, ValidatedInference, validate_completion


async def bounded_map[T, R](
    function: Callable[[T], Awaitable[R]], values: Sequence[T], concurrency: int
) -> list[R]:
    if concurrency < 1:
        raise ValueError("Concurrency must be positive")
    remaining = iter(enumerate(values))
    results: dict[int, R] = {}

    async def worker() -> None:
        for index, value in remaining:
            results[index] = await function(value)

    tasks = [
        asyncio.create_task(worker()) for _ in range(min(concurrency, len(values)))
    ]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return [results[index] for index in range(len(values))]


async def validated_complete[T](
    inference: Inference,
    stage: Stage,
    instruction: str,
    payload: dict[str, JsonValue],
    validate: Callable[[str], T],
    *,
    fallback_instruction: str | None = None,
) -> T:
    if isinstance(inference, ValidatedInference):
        return await inference.complete_validated(
            stage,
            instruction,
            payload,
            validate,
            fallback_instruction=fallback_instruction,
        )

    async def complete(request: dict[str, JsonValue]) -> str:
        return await inference.complete(stage, instruction, request)

    return await validate_completion(complete, payload, validate)
