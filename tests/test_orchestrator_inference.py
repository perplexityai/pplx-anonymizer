"""Tests for Perplexity Orchestrator API inference gateway, Flex gating, pricing, and retries."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pii_mask.inference import (
    InferenceConfig,
    OrchestratorGateway,
    estimate_cost_usd,
    supports_flex,
)
from pii_mask.store import BudgetExceededError, Store


def test_supports_flex_gating() -> None:
    assert supports_flex("openai/gpt-6.1-sol") is True
    assert supports_flex("openai/gpt-6-luna") is True
    assert supports_flex("openai/gpt-5.6-luna") is True
    # Non-OpenAI models and gpt-6.2-* reject service_tier='flex' with HTTP 400
    assert supports_flex("perplexity/glm-5.3") is False
    assert supports_flex("anthropic/claude-haiku-5-5") is False
    assert supports_flex("openai/gpt-6.2-sol") is False
    assert supports_flex("openai/gpt-6.2-astra") is False


def test_orchestrator_pricing_and_flex_discount() -> None:
    # perplexity/glm-5.3: $1.40 in / $4.40 out / $0.26 cache per 1M
    glm_cost = estimate_cost_usd(
        "perplexity/glm-5.3",
        prompt_tokens=1_000_000,
        completion_tokens=100_000,
        cached_tokens=500_000,
        flex=True,  # Ignored since glm-5.3 doesn't support flex
    )
    assert glm_cost is not None
    expected_glm = (500_000 * 1.40 + 500_000 * 0.26 + 100_000 * 4.40) / 1_000_000
    assert glm_cost == pytest.approx(expected_glm)

    # openai/gpt-6.1-sol <= 272k with flex (0.5x)
    flex_cost = estimate_cost_usd(
        "openai/gpt-6.1-sol",
        prompt_tokens=100_000,
        completion_tokens=10_000,
        flex=True,
    )
    reg_cost = estimate_cost_usd(
        "openai/gpt-6.1-sol",
        prompt_tokens=100_000,
        completion_tokens=10_000,
        flex=False,
    )
    assert flex_cost is not None and reg_cost is not None
    assert flex_cost == pytest.approx(reg_cost * 0.5)

    # >272k context tier doubles input rate on gpt-6.1-sol ($4 vs $2)
    long_cost = estimate_cost_usd(
        "openai/gpt-6.1-sol",
        prompt_tokens=300_000,
        completion_tokens=0,
        flex=False,
    )
    assert long_cost == pytest.approx(300_000 * 4.00 / 1_000_000)


def test_attempt_chains() -> None:
    cfg = InferenceConfig(
        recall_model="openai/gpt-6-luna",
        review_model="perplexity/glm-5.3",
        decision_model="openai/gpt-6.1-sol",
        use_flex_tier=True,
    )
    review_attempts = cfg.attempts("review")
    assert [(r.model, r.flex) for r in review_attempts] == [
        ("perplexity/glm-5.3", False),
        ("openai/gpt-6.1-sol", True),
        ("openai/gpt-6.1-sol", False),
    ]

    local_attempts = cfg.attempts("local")
    assert [(r.model, r.flex) for r in local_attempts] == [
        ("openai/gpt-6.1-sol", True),
        ("openai/gpt-6.1-sol", True),
        ("openai/gpt-6.1-sol", False),
    ]

    recall_attempts = cfg.attempts("recall")
    assert [r.model for r in recall_attempts] == [
        "openai/gpt-6-luna",
        "openai/gpt-6-luna",
        "anthropic/claude-haiku-5-5",
        "openai/gpt-5.6-luna",
    ]

    # When decision_model is omitted, it defaults to review_model
    unified = InferenceConfig(review_model="openai/gpt-6.2-sol", use_flex_tier=True)
    assert unified.effective_decision_model == "openai/gpt-6.2-sol"
    assert unified.route("local").model == "openai/gpt-6.2-sol"


@pytest.mark.asyncio
async def test_gateway_flex_header_and_caching(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return SimpleNamespace(
            id="req-123",
            model=kwargs["model"],
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content='{"ok": true}'),
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=1000,
                completion_tokens=50,
                prompt_tokens_details=SimpleNamespace(cached_tokens=200),
            ),
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    store = Store(tmp_path / "state", budget_usd=10.0)
    try:
        gw = OrchestratorGateway(
            InferenceConfig(api_key="test-key", use_flex_tier=True),
            store,
            client=fake_client,  # type: ignore[arg-type]
        )
        # Default review stage uses openai/gpt-6.2-sol (does not support flex) and 65536 output cap
        out1 = await gw.complete("review", "sys", {"x": 1})
        assert out1 == '{"ok": true}'
        assert "service_tier" not in calls[0]
        assert calls[0]["model"] == "openai/gpt-6.2-sol"
        assert calls[0]["max_completion_tokens"] == 65536

        # Repeated identical call hits SQLite cache (no second HTTP call)
        out1_cached = await gw.complete("review", "sys", {"x": 1})
        assert out1_cached == '{"ok": true}'
        assert len(calls) == 1

        # Flex-capable decision model explicitly configured -> MUST send service_tier='flex'
        gw_flex = OrchestratorGateway(
            InferenceConfig(
                api_key="test-key",
                decision_model="openai/gpt-6.1-sol",
                use_flex_tier=True,
            ),
            store,
            client=fake_client,  # type: ignore[arg-type]
        )
        out2 = await gw_flex.complete("local", "sys", {"x": 2})
        assert out2 == '{"ok": true}'
        assert calls[1]["model"] == "openai/gpt-6.1-sol"
        assert calls[1]["service_tier"] == "flex"
        assert calls[1]["max_completion_tokens"] == 16384
        assert store.total_spend() > 0.0
    finally:
        store.close()


def test_store_enforces_spend_budget(tmp_path: Path) -> None:
    store = Store(tmp_path / "state", budget_usd=0.01)
    try:
        call_id = store.reserve("k1", "review", 0.005)
        store.finish(call_id, 0.008, 0.1, "{}")
        with pytest.raises(BudgetExceededError):
            store.reserve("k2", "review", 0.005)
    finally:
        store.close()
