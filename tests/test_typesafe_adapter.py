"""Unit tests for the OpenAI-compatible adapter (typesafe/__init__.py)."""

from __future__ import annotations

import pytest
import os
import time
import config
from unittest.mock import AsyncMock, MagicMock, patch
from typesafe import (
    AsyncTypeSafe,
    Choice,
    Noul,
    QuestionResult,
    TypeSafeEvaluationResponse,
    TypeSafeError,
    TypeSafeAPIError,
    TypeSafeRateLimitError,
    TypeSafeAuthenticationError,
    TypeSafeInternalServerError,
    ProviderConfig,
)


@pytest.fixture(autouse=True)
def reset_global_cooldown():
    """ล้าง global cooldown state ก่อนแต่ละเทสต์ ป้องกันเทสต์รบกวนกัน (shared state)"""
    import typesafe
    typesafe._global_provider_cooldown_until.clear()

def test_choice_and_noul_dataclasses():
    c = Choice(
        id="politeness_classification",
        options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
        description="Classify message politeness",
    )
    assert c.id == "politeness_classification"
    assert len(c.options) == 3
    assert c.description == "Classify message politeness"
    assert c.criteria is None

    n = Noul(
        id="requires_immediate_action",
        description="Is this severe harassment requiring urgent moderator attention?",
    )
    assert n.id == "requires_immediate_action"
    assert n.description == "Is this severe harassment requiring urgent moderator attention?"


def test_question_result_attributes():
    # Choice result
    raw_choice = {
        "type": "choice",
        "choice": "IMPOLITE",
        "confidence": 0.98,
        "probabilities": {"POLITE": 0.01, "IMPOLITE": 0.97, "SEVERE_TOXIC": 0.02},
    }
    q_choice = QuestionResult("test_choice", "choice", raw_choice)
    assert q_choice.id == "test_choice"
    assert q_choice.choice == "IMPOLITE"
    assert q_choice.confidence == 0.98
    assert q_choice.probabilities["IMPOLITE"] == 0.97
    assert q_choice["choice"] == "IMPOLITE"
    assert repr(q_choice).startswith("QuestionResult(id='test_choice'")

    # Noul result
    raw_noul = {
        "type": "noul",
        "noul": 0.95,
    }
    q_noul = QuestionResult("test_noul", "noul", raw_noul)
    assert q_noul.id == "test_noul"
    assert q_noul.noul == 0.95
    assert q_noul.confidence == 0.95
    assert repr(q_noul).startswith("QuestionResult(id='test_noul'")


def test_evaluation_response_properties():
    q_choice = QuestionResult("politeness", "choice", {"choice": "IMPOLITE", "confidence": 0.85})
    q_noul = QuestionResult("action", "noul", {"noul": 0.20})

    resp = TypeSafeEvaluationResponse(
        model="gpt-4o-mini",
        questions={"politeness": q_choice, "action": q_noul},
        usage={"input_tokens": 100, "output_tokens": 20},
    )

    assert resp.model == "gpt-4o-mini"
    assert resp.questions["politeness"].choice == "IMPOLITE"
    assert resp.answers["action"].noul == 0.20
    assert "politeness" in resp.choices
    assert "action" in resp.nouls
    assert resp["politeness"] is q_choice
    assert resp.usage["input_tokens"] == 100


@pytest.mark.asyncio
async def test_async_typesafe_evaluate_http_fallback():
    client = AsyncTypeSafe(api_key="mock_api_key")

    mock_http_response = {
        "model": "gpt-4o-mini",
        "choices": [
            {
                "message": {
                    "content": (
                        '{ "answers": {'
                        '  "politeness_classification": {'
                        '    "type": "choice",'
                        '    "choice": "IMPOLITE",'
                        '    "confidence": 0.99,'
                        '    "probabilities": {"POLITE": 0.0, "IMPOLITE": 0.99, "SEVERE_TOXIC": 0.01}'
                        '  },'
                        '  "requires_immediate_action": {'
                        '    "type": "noul",'
                        '    "noul": 0.96}'
                        '}}'
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 150, "completion_tokens": 35},
    }

    questions = [
        Choice(
            id="politeness_classification",
            options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
            description="Classify message politeness",
        ),
        Noul(
            id="requires_immediate_action",
            description="Require immediate action?",
        ),
    ]

    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.json.return_value = mock_http_response
        mock_resp.raise_for_status = lambda: None
        mock_post.return_value = mock_resp

        resp = await client.evaluate("Test state message", questions)

        assert resp.model == "gpt-4o-mini"
        assert resp.questions["politeness_classification"].choice == "IMPOLITE"
        assert resp.questions["politeness_classification"].confidence == 0.99
        assert resp.questions["requires_immediate_action"].noul == 0.96
        assert resp.usage["input_tokens"] == 150
        assert resp.usage["output_tokens"] == 35


@pytest.mark.asyncio
async def test_async_typesafe_rate_limit_no_fallback():
    client = AsyncTypeSafe(api_key="mock_api_key")
    questions = [Choice(id="politeness_classification", options=["POLITE", "IMPOLITE"])]

    rate_limit_err = TypeSafeRateLimitError(
        status=429,
        body={"error": "Rate limit exceeded"},
        headers={"retry-after": "30"},
        message="Too Many Requests",
        endpoint="https://api.openai.com/v1/chat/completions",
    )

    with patch("httpx.AsyncClient.post") as mock_http_post:
        mock_resp = AsyncMock()
        mock_resp.status_code = 429
        mock_resp.headers = {"retry-after": "30"}
        mock_resp.json = MagicMock(return_value={"error": {"message": "Rate limit exceeded"}})
        mock_resp.text = '{"error": {"message": "Rate limit exceeded"}}'
        mock_http_post.return_value = mock_resp

        with pytest.raises(TypeSafeRateLimitError) as exc_info:
            await client.evaluate("Test impolite message", questions)

        assert exc_info.value.status == 429
        assert getattr(exc_info.value, "retry_after_ms", None) == 30000.0


@pytest.mark.asyncio
async def test_async_typesafe_auth_error_no_fallback():
    client = AsyncTypeSafe(api_key="bad_api_key")
    questions = [Choice(id="politeness_classification", options=["POLITE", "IMPOLITE"])]

    with patch("httpx.AsyncClient.post") as mock_http_post:
        mock_resp = AsyncMock()
        mock_resp.status_code = 401
        mock_resp.headers = {}
        mock_resp.json = MagicMock(return_value={"error": {"message": "Invalid API key"}})
        mock_resp.text = '{"error": {"message": "Invalid API key"}}'
        mock_http_post.return_value = mock_resp

        with pytest.raises(TypeSafeAuthenticationError) as exc_info:
            await client.evaluate("Test impolite message", questions)

        assert exc_info.value.status == 401


@pytest.mark.asyncio
async def test_async_typesafe_json_markdown_stripping():
    """Test that markdown ```json fences are stripped before parsing."""
    client = AsyncTypeSafe(api_key="mock_api_key")

    mock_http_response = {
        "model": "gpt-4o-mini",
        "choices": [
            {
                "message": {
                    "content": (
                        "```json\n"
                        '{ "answers": {'
                        '  "politeness_classification": {'
                        '    "type": "choice",'
                        '    "choice": "POLITE",'
                        '    "confidence": 0.95'
                        '  }'
                        '}}'
                        "\n```"
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    }

    questions = [
        Choice(
            id="politeness_classification",
            options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
            description="Classify message politeness",
        ),
    ]

    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.json.return_value = mock_http_response
        mock_resp.raise_for_status = lambda: None
        mock_post.return_value = mock_resp

        resp = await client.evaluate("Hello everyone", questions)

        assert resp.questions["politeness_classification"].choice == "POLITE"
        assert resp.questions["politeness_classification"].confidence == 0.95


@pytest.mark.asyncio
async def test_async_typesafe_no_api_key_ollama():
    """Test that Authorization header is omitted when no API key (Ollama case)."""
    client = AsyncTypeSafe(api_key="")

    mock_http_response = {
        "model": "gpt-4o-mini",
        "choices": [
            {
                "message": {
                    "content": '{ "answers": { "politeness_classification": { "type": "choice", "choice": "POLITE" } } }'
                }
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 5},
    }

    questions = [
        Choice(
            id="politeness_classification",
            options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
            description="Classify message politeness",
        ),
    ]

    with patch.dict(os.environ, {"CUSTOM_API_KEY": "", "TYPESAFE_API_KEY": ""}, clear=False):
        client = AsyncTypeSafe(api_key="")
        with patch("httpx.AsyncClient.post") as mock_post:
            mock_resp = AsyncMock()
            mock_resp.json.return_value = mock_http_response
            mock_resp.raise_for_status = lambda: None
            mock_post.return_value = mock_resp

            await client.evaluate("Hello", questions)

            # Verify Authorization header was NOT sent (no api_key)
            call_args = mock_post.call_args
            headers = call_args[1]["headers"]
            assert "Authorization" not in headers


@pytest.mark.asyncio
async def test_http_fallback_maps_401_and_429_to_typed_exceptions():
    """401 -> TypeSafeAuthenticationError (no fallback), 429 -> TypeSafeRateLimitError."""
    from typesafe import ProviderConfig

    # Use 2 providers so cooldown on first doesn't trigger circuit breaker on second sub-test
    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="model-1", timeout=5.0)
    p2 = ProviderConfig(name="p2", base_url="https://p2.example.com/v1", api_key="k2", model="model-2", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1, p2])
    questions = [Choice(id="politeness_classification", options=["POLITE", "IMPOLITE"])]

    # Test 401 mapping — should raise immediately (no fallback to p2)
    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp_401 = AsyncMock()
        mock_resp_401.status_code = 401
        mock_resp_401.headers = {}
        mock_resp_401.json = MagicMock(return_value={"error": {"message": "Invalid credentials"}})
        mock_resp_401.text = '{"error": {"message": "Invalid credentials"}}'
        mock_post.return_value = mock_resp_401

        with pytest.raises(TypeSafeAuthenticationError) as exc_info:
            await client.evaluate("Test message", questions)
        assert exc_info.value.status == 401

    # Test 429 mapping — p1 gets cooldown, p2 should still be available (but we mock all to 429)
    # Use fresh client to avoid cooldown leakage
    client2 = AsyncTypeSafe(providers=[p1, p2])
    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp_429 = AsyncMock()
        mock_resp_429.status_code = 429
        mock_resp_429.headers = {"retry-after": "60"}
        mock_resp_429.json = MagicMock(return_value={"error": {"message": "Rate limit reached"}})
        mock_resp_429.text = '{"error": {"message": "Rate limit reached"}}'
        mock_post.return_value = mock_resp_429

        with pytest.raises(TypeSafeRateLimitError) as exc_info:
            await client2.evaluate("Test message", questions)
        assert exc_info.value.status == 429
        assert getattr(exc_info.value, "retry_after_ms", None) == 60000.0


@pytest.mark.asyncio
async def test_async_typesafe_clamp_values():
    """Test that probabilities and scores are clamped to 0.0-1.0."""
    client = AsyncTypeSafe(api_key="mock_api_key")

    mock_http_response = {
        "model": "gpt-4o-mini",
        "choices": [
            {
                "message": {
                    "content": (
                        '{ "answers": {'
                        '  "politeness_classification": {'
                        '    "type": "choice",'
                        '    "choice": "IMPOLITE",'
                        '    "confidence": 1.5,'
                        '    "probabilities": {"POLITE": -0.1, "IMPOLITE": 2.0, "SEVERE_TOXIC": 0.5}'
                        '  }'
                        '}}'
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 5},
    }

    questions = [
        Choice(
            id="politeness_classification",
            options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
            description="Classify message politeness",
        ),
    ]

    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.json.return_value = mock_http_response
        mock_resp.raise_for_status = lambda: None
        mock_post.return_value = mock_resp

        resp = await client.evaluate("Test message", questions)

        q = resp.questions["politeness_classification"]
        assert q.confidence == 1.0  # clamped
        assert q.probabilities["POLITE"] == 0.0  # clamped
        assert q.probabilities["IMPOLITE"] == 1.0  # clamped
        assert q.probabilities["SEVERE_TOXIC"] == 0.5


@pytest.mark.asyncio
async def test_async_typesafe_invalid_choice_validated():
    """Test that invalid choice is replaced with first valid option."""
    client = AsyncTypeSafe(api_key="mock_api_key")

    mock_http_response = {
        "model": "gpt-4o-mini",
        "choices": [
            {
                "message": {
                    "content": (
                        '{ "answers": {'
                        '  "politeness_classification": {'
                        '    "type": "choice",'
                        '    "choice": "INVALID_OPTION",'
                        '    "confidence": 0.9'
                        '  }'
                        '}}'
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 5},
    }

    questions = [
        Choice(
            id="politeness_classification",
            options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
            description="Classify message politeness",
        ),
    ]

    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.json.return_value = mock_http_response
        mock_resp.raise_for_status = lambda: None
        mock_post.return_value = mock_resp

        resp = await client.evaluate("Test message", questions)

        # Invalid choice should fall back to first option
        assert resp.questions["politeness_classification"].choice == "POLITE"


import httpx


# ---------------------------------------------------------------------------
# Multi-Provider Fallback Tests
# ---------------------------------------------------------------------------

def _make_success_response(model: str = "gpt-4o-mini") -> dict:
    return {
        "model": model,
        "choices": [
            {
                "message": {
                    "content": (
                        '{ "answers": {'
                        '  "politeness_classification": {'
                        '    "type": "choice",'
                        '    "choice": "POLITE",'
                        '    "confidence": 0.95'
                        '  }'
                        '}}'
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 5},
    }


def _make_500_response() -> AsyncMock:
    mock_resp = AsyncMock()
    mock_resp.status_code = 500
    mock_resp.headers = {}
    mock_resp.json = MagicMock(return_value={"error": {"message": "Internal Server Error"}})
    mock_resp.text = '{"error": {"message": "Internal Server Error"}}'
    return mock_resp


def _make_429_response(retry_after: str = "30") -> AsyncMock:
    mock_resp = AsyncMock()
    mock_resp.status_code = 429
    mock_resp.headers = {"retry-after": retry_after}
    mock_resp.json = MagicMock(return_value={"error": {"message": "Rate limit exceeded"}})
    mock_resp.text = '{"error": {"message": "Rate limit exceeded"}}'
    return mock_resp


@pytest.mark.asyncio
async def test_multi_provider_fallback_on_500():
    """Provider 1 returns 500, provider 2 succeeds."""
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="model-1", timeout=5.0)
    p2 = ProviderConfig(name="p2", base_url="https://p2.example.com/v1", api_key="k2", model="model-2", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1, p2])

    questions = [
        Choice(id="politeness_classification", options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"], description="Politeness check")
    ]

    call_urls = []

    async def fake_post(*args, **kwargs):
        url = args[0] if args else kwargs.get('url', '')
        call_urls.append(url)
        if "p1" in url:
            return _make_500_response()
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.headers = {}
        mock_resp.json = MagicMock(return_value=_make_success_response(model="model-2"))
        mock_resp.raise_for_status = lambda: None
        return mock_resp

    with patch("httpx.AsyncClient.post", side_effect=fake_post):
        resp = await client.evaluate("Hello", questions)

    assert resp.questions["politeness_classification"].choice == "POLITE"
    # Should have called p1 first (failed), then p2 (succeeded)
    assert len(call_urls) == 2
    assert "p1.example.com" in call_urls[0]
    assert "p2.example.com" in call_urls[1]


@pytest.mark.asyncio
async def test_multi_provider_fallback_on_timeout():
    """Provider 1 times out, provider 2 succeeds."""
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="model-1", timeout=5.0)
    p2 = ProviderConfig(name="p2", base_url="https://p2.example.com/v1", api_key="k2", model="model-2", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1, p2])

    questions = [
        Choice(id="politeness_classification", options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"], description="Politeness check")
    ]

    async def fake_post(*args, **kwargs):
        url = args[0] if args else kwargs.get('url', '')
        if "p1" in url:
            raise httpx.TimeoutException("Request timed out")
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.headers = {}
        mock_resp.json = MagicMock(return_value=_make_success_response(model="model-2"))
        mock_resp.raise_for_status = lambda: None
        return mock_resp

    with patch("httpx.AsyncClient.post", side_effect=fake_post):
        resp = await client.evaluate("Hello", questions)

    assert resp.questions["politeness_classification"].choice == "POLITE"

@pytest.mark.asyncio
async def test_multi_provider_fallback_on_429():
    """Provider 1 returns 429, provider 2 succeeds."""
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="model-1", timeout=5.0)
    p2 = ProviderConfig(name="p2", base_url="https://p2.example.com/v1", api_key="k2", model="model-2", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1, p2])

    questions = [
        Choice(id="politeness_classification", options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"], description="Politeness check")
    ]

    call_urls = []

    async def fake_post(*args, **kwargs):
        url = args[0] if args else kwargs.get('url', '')
        call_urls.append(url)
        if "p1" in url:
            return _make_429_response(retry_after="30")
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.headers = {}
        mock_resp.json = MagicMock(return_value=_make_success_response(model="model-2"))
        mock_resp.raise_for_status = lambda: None
        return mock_resp

    with patch("httpx.AsyncClient.post", side_effect=fake_post):
        resp = await client.evaluate("Hello", questions)

    assert resp.questions["politeness_classification"].choice == "POLITE"
    assert len(call_urls) == 2
    assert "p1.example.com" in call_urls[0]
    assert "p2.example.com" in call_urls[1]

    # Provider 1 should be on cooldown (retry-after 30 seconds)
    assert time.monotonic() < client._provider_cooldown_until.get("p1", 0)
    # Provider 2 should NOT be on cooldown (it succeeded)
    assert client._is_provider_cooled_down(p2)

@pytest.mark.asyncio
async def test_cooldown_skips_failed_provider():
    """After provider 1 gets 429, next message skips p1 and goes straight to p2."""
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="model-1", timeout=5.0)
    p2 = ProviderConfig(name="p2", base_url="https://p2.example.com/v1", api_key="k2", model="model-2", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1, p2])

    # Manually put p1 on cooldown for 60 seconds
    client._put_provider_on_cooldown(p1)

    questions = [
        Choice(id="politeness_classification", options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"], description="Politeness check")
    ]

    call_urls = []

    async def fake_post(*args, **kwargs):
        url = args[0] if args else kwargs.get('url', '')
        call_urls.append(url)
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.headers = {}
        mock_resp.json = MagicMock(return_value=_make_success_response(model="model-2"))
        mock_resp.raise_for_status = lambda: None
        return mock_resp

    with patch("httpx.AsyncClient.post", side_effect=fake_post):
        resp = await client.evaluate("Hello", questions)

    assert resp.questions["politeness_classification"].choice == "POLITE"
    # Should have skipped p1 entirely (on cooldown) and gone straight to p2
    assert len(call_urls) == 1
    assert "p2.example.com" in call_urls[0]

@pytest.mark.asyncio
async def test_all_providers_on_cooldown_circuit_breaker():
    """If all providers are on cooldown, circuit breaker opens → TypeSafeError, ZERO HTTP calls."""
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="model-1", timeout=5.0)
    p2 = ProviderConfig(name="p2", base_url="https://p2.example.com/v1", api_key="k2", model="model-2", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1, p2])

    # Put both providers on cooldown
    client._put_provider_on_cooldown(p1, retry_after_seconds=60.0)
    client._put_provider_on_cooldown(p2, retry_after_seconds=60.0)

    questions = [
        Choice(id="politeness_classification", options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"], description="Politeness check")
    ]

    http_calls = []
    async def counting_post(*args, **kwargs):
        http_calls.append(1)
        raise AssertionError("HTTP should NOT be called when circuit breaker is open")

    with patch("httpx.AsyncClient.post", side_effect=counting_post):
        with pytest.raises(TypeSafeError) as exc_info:
            await client.evaluate("Hello", questions)

    assert "Circuit breaker open" in str(exc_info.value)
    assert len(http_calls) == 0, f"Expected 0 HTTP calls, got {len(http_calls)}"

@pytest.mark.asyncio
async def test_all_providers_fail_raises_last_exception():
    """All providers fail -> last exception is raised."""
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="model-1", timeout=5.0)
    p2 = ProviderConfig(name="p2", base_url="https://p2.example.com/v1", api_key="k2", model="model-2", timeout=5.0)
    p3 = ProviderConfig(name="p3", base_url="https://p3.example.com/v1", api_key="k3", model="model-3", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1, p2, p3])

    questions = [
        Choice(id="politeness_classification", options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"], description="Politeness check")
    ]

    async def fake_post(*args, **kwargs):
        return _make_500_response()

    with patch("httpx.AsyncClient.post", side_effect=fake_post):
        with pytest.raises(TypeSafeInternalServerError) as exc_info:
            await client.evaluate("Hello", questions)

    assert exc_info.value.status == 500

@pytest.mark.asyncio
async def test_single_provider_backward_compatibility():
    """Legacy single-provider constructor still works without providers list."""
    client = AsyncTypeSafe(api_key="mock_key", base_url="https://api.openai.com/v1", model="gpt-4o-mini")

    assert len(client.providers) == 1
    assert client.providers[0].name == "primary"
    assert client.providers[0].model == "gpt-4o-mini"

@pytest.mark.asyncio
async def test_text_timeout_uses_provider_timeout_when_no_images():
    """Test that provider timeout is used when no images are provided."""
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="model-1", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1], timeout=5.0)

    questions = [
        Choice(id="politeness_classification", options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"], description="Politeness check")
    ]

    captured_timeout = {}

    async def fake_post(*args, **kwargs):
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.headers = {}
        mock_resp.json = MagicMock(return_value=_make_success_response(model="model-1"))
        mock_resp.raise_for_status = lambda: None
        return mock_resp

    with patch("httpx.AsyncClient.post", side_effect=fake_post):
        original_init = httpx.AsyncClient.__init__

        def capturing_init(self, *args, **kwargs):
            captured_timeout["timeout"] = kwargs.get("timeout")
            return original_init(self, *args, **kwargs)

        with patch.object(httpx.AsyncClient, "__init__", capturing_init):
            await client.evaluate("Hello", questions)

    # Provider timeout (5.0) should be used as read timeout
    captured_tmo = captured_timeout.get("timeout")
    assert captured_tmo is not None
    assert captured_tmo.read == 5.0, f"Expected read timeout 5.0, got {captured_tmo.read}"
    assert captured_tmo.connect == 3.0, f"Expected connect timeout 3.0, got {captured_tmo.connect}"



# ---------------------------------------------------------------------------
# Anti-Loop & API Cost Guard Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_all_providers_on_cooldown_zero_http_calls():
    """เมื่อทุก provider ติด cooldown → ไม่มี HTTP request ออกไปเลย (0 calls)"""
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="m1", timeout=5.0)
    p2 = ProviderConfig(name="p2", base_url="https://p2.example.com/v1", api_key="k2", model="m2", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1, p2])

    # Put both providers on cooldown for 60 seconds
    client._put_provider_on_cooldown(p1, retry_after_seconds=60.0)
    client._put_provider_on_cooldown(p2, retry_after_seconds=60.0)

    questions = [Choice(id="politeness_classification", options=["POLITE", "IMPOLITE"], description="Check")]

    http_call_count = 0

    async def counting_post(*args, **kwargs):
        nonlocal http_call_count
        http_call_count += 1
        raise AssertionError("HTTP should NOT be called when circuit breaker is open")

    with patch("httpx.AsyncClient.post", side_effect=counting_post):
        with pytest.raises(TypeSafeError) as exc_info:
            await client.evaluate("Hello", questions)

    assert "Circuit breaker open" in str(exc_info.value)
    assert http_call_count == 0, f"Expected 0 HTTP calls, got {http_call_count}"


@pytest.mark.asyncio
async def test_max_attempts_limit_respected():
    """ทุกค่ายที่ยังไม่ติด Cooldown ต้องถูกลองครบในคำขอเดียวกัน

    Phase 8 hardening: ก่อนหน้านี้ลูป failover หยุดที่ CUSTOM_API_MAX_ATTEMPTS
    (default=2) ทำให้ค่ายที่ 3 (openrouter.ai) ไม่เคยถูกเรียกเมื่อค่ายที่ 1
    และ 2 ล้ม (503/502) แล้วโยน TypeSafeInternalServerError ทันที

    ตอนนี้: ทุกค่ายที่ไม่อยู่ใน cooldown จะถูกลองครบในคำขอเดียวกัน
    เพื่อให้เกิด failover จริง ส่วนการคุมค่าใช้จ่ายทำงานผ่าน cooldown
    (ค่ายที่ล้มจะถูกพัก 60 วินาที และข้ามในคำขอถัดไป)
    """
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="m1", timeout=5.0)
    p2 = ProviderConfig(name="p2", base_url="https://p2.example.com/v1", api_key="k2", model="m2", timeout=5.0)
    p3 = ProviderConfig(name="p3", base_url="https://p3.example.com/v1", api_key="k3", model="m3", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1, p2, p3])

    questions = [Choice(id="politeness_classification", options=["POLITE", "IMPOLITE"], description="Check")]

    call_urls = []

    async def failing_post(*args, **kwargs):
        url = args[0] if args else kwargs.get("url", "")
        call_urls.append(url)
        # All providers return 500
        mock_resp = AsyncMock()
        mock_resp.status_code = 500
        mock_resp.headers = {}
        mock_resp.json = MagicMock(return_value={"error": {"message": "Internal Server Error"}})
        mock_resp.text = '{"error": {"message": "Internal Server Error"}}'
        return mock_resp

    with patch("httpx.AsyncClient.post", side_effect=failing_post):
        with pytest.raises(TypeSafeError):
            await client.evaluate("Hello", questions)

    # ทุกค่ายที่ล้มต้องถูกลองครบ (failover ต้องไปถึงค่ายสุดท้าย)
    assert len(call_urls) == 3, (
        f"Expected all 3 providers to be tried in one request, got {len(call_urls)}"
    )
    assert len(set(call_urls)) == 3, "each provider must be tried at most once per request"

    # ค่ายที่ล้มทั้งหมดต้องถูกพัก cooldown เพื่อไม่ให้ยิงซ้ำในคำขอถัดไป
    for p in (p1, p2, p3):
        assert not client._is_provider_cooled_down(p), (
            f"Provider {p.name} should be on cooldown after failing"
        )


@pytest.mark.asyncio
async def test_payload_contains_max_tokens_and_temperature_zero():
    """Payload ต้องมี max_tokens >= 4096 และ temperature=0.0 ทุกครั้ง"""
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="m1", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1])

    questions = [Choice(id="politeness_classification", options=["POLITE", "IMPOLITE"], description="Check")]

    captured_payload = {}

    async def capture_post(*args, **kwargs):
        captured_payload.update(kwargs.get("json", {}))
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.headers = {}
        mock_resp.json = MagicMock(return_value={
            "model": "m1",
            "choices": [{"message": {"content": '{ "answers": { "politeness_classification": { "type": "choice", "choice": "POLITE", "confidence": 0.9 } } }'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })
        mock_resp.raise_for_status = lambda: None
        return mock_resp

    with patch("httpx.AsyncClient.post", side_effect=capture_post):
        await client.evaluate("Hello", questions)

    # max_tokens is enforced to be >= 4096 to prevent Reasoning models from hitting ceiling
    assert captured_payload.get("max_tokens") >= 4096, (
        f"Expected max_tokens >= 4096, got {captured_payload.get('max_tokens')}"
    )
    assert captured_payload.get("temperature") == 0.0, f"Expected temperature=0.0, got {captured_payload.get('temperature')}"


# ---------------------------------------------------------------------------
# Moderator Local Pre-filter Tests
# ---------------------------------------------------------------------------

from moderator import _is_locally_safe_content


@pytest.mark.parametrize("content", [
    "55555",
    "555",
    "123",
    "ครับ",
    "ค่ะ",
    "ok",
    "โอเค",
    "ขอบคุณ",
    "สวัสดี",
    "😂",
    "😂😂😂",
    "!!!",
    "???",
])
def test_locally_safe_content_skips_api(content):
    """เนื้อหาปลอดภัยสั้นๆ (ตัวเลข, อีโมจิ, คำขานรับ) ไม่เรียก API"""
    assert _is_locally_safe_content(content) is True


@pytest.mark.parametrize("content", [
    "This is a bad word message",
    "ส่งลิงก์ฟรีสตีมการ์ดมาเลย",
    "scam link http://fake.com",
    "คุณโง่มาก",
    "normal conversation message",
])
def test_locally_unsafe_content_calls_api(content):
    """เนื้อหาทั่วไปต้องเรียก API"""
    assert _is_locally_safe_content(content) is False


# ---------------------------------------------------------------------------
# Think-tag / Empty Content Tests (AI Confidence 0.00 Fix)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_think_tag_json_parsing():
    """โมเดลตอบติดแท็ก ```think``` แกะ JSON ได้ถูกต้อง."""
    client = AsyncTypeSafe(api_key="mock_api_key")

    mock_http_response = {
        "model": "gpt-4o-mini",
        "choices": [
            {
                "message": {
                    "content": (
                        "```think\n"
                        "I need to evaluate this message for toxicity.\n"
                        "The message contains profanity so it should be IMPOLITE.\n"
                        "```\n\n"
                        '{ "answers": {'
                        '  "politeness_classification": {'
                        '    "type": "choice",'
                        '    "choice": "IMPOLITE",'
                        '    "confidence": 0.95'
                        '  }'
                        '}}'
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    }

    questions = [
        Choice(
            id="politeness_classification",
            options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
            description="Classify message politeness",
        ),
    ]

    with patch("httpx.AsyncClient.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.json.return_value = mock_http_response
        mock_resp.raise_for_status = lambda: None
        mock_post.return_value = mock_resp

        resp = await client.evaluate("This message has profanity", questions)

    assert resp.questions["politeness_classification"].choice == "IMPOLITE"
    assert resp.questions["politeness_classification"].confidence == 0.95


@pytest.mark.asyncio
async def test_empty_content_falls_to_provider_2():
    """โมเดลตอบว่างเปล่า (finish_reason=length) → ไม่คืน POLITE 0.00 เงียบๆ แต่สลับไปค่ายที่ 2."""
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="m1", timeout=5.0)
    p2 = ProviderConfig(name="p2", base_url="https://p2.example.com/v1", api_key="k2", model="m2", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1, p2])

    questions = [
        Choice(
            id="politeness_classification",
            options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
            description="Classify message politeness",
        ),
    ]

    call_urls = []

    async def fake_post(*args, **kwargs):
        url = args[0] if args else kwargs.get("url", "")
        call_urls.append(url)
        if "p1" in url:
            # Provider 1 returns empty content (reasoning model hit max_tokens)
            mock_resp = AsyncMock()
            mock_resp.status_code = 200
            mock_resp.headers = {}
            mock_resp.json = MagicMock(return_value={
                "model": "m1",
                "choices": [{"message": {"content": ""}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 0},
            })
            mock_resp.raise_for_status = lambda: None
            return mock_resp
        # Provider 2 succeeds
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.headers = {}
        mock_resp.json = MagicMock(return_value={
            "model": "m2",
            "choices": [{"message": {"content": '{ "answers": { "politeness_classification": { "type": "choice", "choice": "SEVERE_TOXIC", "confidence": 0.99 } } }'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })
        mock_resp.raise_for_status = lambda: None
        return mock_resp

    with patch("httpx.AsyncClient.post", side_effect=fake_post):
        resp = await client.evaluate("โง่จัด", questions)

    # Should have fallen through to provider 2
    assert len(call_urls) == 2
    assert "p1.example.com" in call_urls[0]
    assert "p2.example.com" in call_urls[1]
    # Provider 2's answer should be used (not silent POLITE 0.00)
    assert resp.questions["politeness_classification"].choice == "SEVERE_TOXIC"
    assert resp.questions["politeness_classification"].confidence == 0.99


@pytest.mark.asyncio
async def test_unparseable_json_falls_to_provider_2():
    """โมเดลตอบ JSON ผิดรูป → ไม่คืน POLITE 0.00 แต่สลับไปค่ายที่ 2."""
    from typesafe import ProviderConfig

    p1 = ProviderConfig(name="p1", base_url="https://p1.example.com/v1", api_key="k1", model="m1", timeout=5.0)
    p2 = ProviderConfig(name="p2", base_url="https://p2.example.com/v1", api_key="k2", model="m2", timeout=5.0)
    client = AsyncTypeSafe(providers=[p1, p2])

    questions = [
        Choice(
            id="politeness_classification",
            options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
            description="Classify message politeness",
        ),
    ]

    call_urls = []

    async def fake_post(*args, **kwargs):
        url = args[0] if args else kwargs.get("url", "")
        call_urls.append(url)
        if "p1" in url:
            mock_resp = AsyncMock()
            mock_resp.status_code = 200
            mock_resp.headers = {}
            mock_resp.json = MagicMock(return_value={
                "model": "m1",
                "choices": [{"message": {"content": "not valid json at all"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 0},
            })
            mock_resp.raise_for_status = lambda: None
            return mock_resp
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.headers = {}
        mock_resp.json = MagicMock(return_value={
            "model": "m2",
            "choices": [{"message": {"content": '{ "answers": { "politeness_classification": { "type": "choice", "choice": "POLITE", "confidence": 0.9 } } }'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })
        mock_resp.raise_for_status = lambda: None
        return mock_resp

    with patch("httpx.AsyncClient.post", side_effect=fake_post):
        resp = await client.evaluate("Hello", questions)

    assert len(call_urls) == 2
    assert resp.questions["politeness_classification"].choice == "POLITE"
    assert resp.questions["politeness_classification"].confidence == 0.9
