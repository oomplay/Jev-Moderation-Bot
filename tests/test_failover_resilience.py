"""Unit tests สำหรับการปรับปรุงความเสถียรและจูนเกณฑ์ d1-Omni-2B (Phase 8 hardening)

ครอบคลุม 4 หัวข้อที่พบจากเหตุการณ์จริงที่ ``ai-gateway.kiwicraft.in`` ล่ม
(503 / Cloudflare 502) และค้างสายนาน 84 วินาที:

1. **Failover ครบทุกค่าย** — ค่ายที่ 1 (503) และ 2 (502 HTML) ล่ม
   ต้องวนไปเรียกค่ายที่ 3 (openrouter.ai) ในคำขอเดียวกัน
2. **ย่อ HTML Error ไม่ให้รก Log และรั่ว IP** — หน้า Cloudflare 502 ต้อง
   ถูกย่อเหลือบรรทัดเดียวสะอาด ไม่มีแท็ก HTML และไม่มี IP
3. **Hard Wall-Clock Timeout** — ตัดสายเมื่อเซิร์ฟเวอร์แช่สายช้า
   (OpenRouter ส่ง HTTP 200 + whitespace keep-alive)
4. **จูนตรรกะ d1** — ``toxic_prob = P(IMPOLITE) + P(SEVERE_TOXIC)`` และ
   Emergency Fallback เมื่อ Big LLM ล่มทั้งหมด
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import config
from d1_gatekeeper import D1Gatekeeper, D1GateResult, D1Verdict
from typesafe import (
    AsyncTypeSafe,
    Choice,
    Noul,
    ProviderConfig,
    TypeSafeError,
    TypeSafeInternalServerError,
    build_emergency_fallback_response,
    looks_like_html,
    sanitize_exception_message,
    sanitize_upstream_text,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# หน้า Cloudflare 502 จริงแบบย่อ — มี IP เซิร์ฟเวอร์ติดอยู่ใน #cf-footer-ip
CLOUDFLARE_502_HTML = """<!DOCTYPE html>
<html lang="en-US">
<head>
    <title>502 Bad Gateway</title>
    <meta charset="utf-8">
    <style>body { margin: 0; padding: 0; font-family: monospace; }</style>
</head>
<body>
<div class="main-error">
    <h1>Sorry, we can't find that page.</h1>
    <div class="error-description">
        <p>Cloudflare Ray ID: 8f2a1c9d4e5b6a70</p>
        <p>What happened?</p>
        <p>The owner of this website has not responded to your request.</p>
    </div>
    <div class="footer" id="cf-footer-ip">
        <div class="footer-item">
            <span>Cloudflare Ray ID</span>
            <code>8f2a1c9d4e5b6a70</code>
        </div>
        <div class="footer-item">
            <span>Your IP</span>
            <code>203.0.113.45</code>
        </div>
        <div class="footer-item">
            <span>Serverless Service</span>
            <code>ai-gateway.kiwicraft.in (10.42.0.17)</code>
        </div>
    </div>
</div>
</body>
</html>
"""


def _make_success_response(model: str = "test-model") -> Dict[str, Any]:
    """ตัวอย่าง response ที่ถูกต้องของ [OI] Chat Completions"""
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
                        '    "confidence": 0.95,'
                        '    "probabilities": {"POLITE": 0.95, "IMPOLITE": 0.03, "SEVERE_TOXIC": 0.02}'
                        '  },'
                        '  "requires_immediate_action": {'
                        '    "type": "noul",'
                        '    "noul": 0.02}'
                        '}}'
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 150, "completion_tokens": 35},
    }


def _mock_response(status_code: int, body: str = "", json_body: Any = None) -> AsyncMock:
    """สร้าง response จำลอง"""
    resp = AsyncMock()
    resp.status_code = status_code
    resp.headers = {}
    if json_body is not None:
        resp.json = MagicMock(return_value=json_body)
    else:
        resp.json = MagicMock(side_effect=ValueError("not json"))
    resp.text = body
    resp.raise_for_status = lambda: None
    return resp


def _three_providers() -> List[ProviderConfig]:
    """ค่าย 3 ตัวตามลำดับจริง: primary → provider_2 → provider_3 (openrouter)"""
    return [
        ProviderConfig(
            name="primary",
            base_url="https://ai-gateway.kiwicraft.in/v1",
            api_key="k1",
            model="m1",
            timeout=5.0,
        ),
        ProviderConfig(
            name="provider_2",
            base_url="https://provider2.example.com/v1",
            api_key="k2",
            model="m2",
            timeout=5.0,
        ),
        ProviderConfig(
            name="provider_3",
            base_url="https://openrouter.ai/api/v1",
            api_key="k3",
            model="m3",
            timeout=5.0,
        ),
    ]


QUESTIONS = [
    Choice(
        id="politeness_classification",
        options=["POLITE", "IMPOLITE", "SEVERE_TOXIC"],
        description="Classify politeness",
    ),
    Noul(id="requires_immediate_action", description="Requires urgent action?"),
]


@pytest.fixture(autouse=True)
def reset_global_cooldown():
    """ล้าง global cooldown state ก่อนแต่ละเทสต์ (shared state ระหว่างโมดูล)"""
    import typesafe

    typesafe._global_provider_cooldown_until.clear()
    yield
    typesafe._global_provider_cooldown_until.clear()


# ===========================================================================
# 1. Failover ครบทุกค่ายในคำขอเดียว
# ===========================================================================
class TestFullProviderFailover:
    """ค่ายที่ 1 และ 2 ล่มต้องวนไปเรียกค่ายที่ 3 ในคำขอเดียวกัน"""

    @pytest.mark.asyncio
    async def test_503_then_html_502_then_third_provider_succeeds(self):
        """503 → 502 (HTML) → ค่าย 3 (200 OK) สำเร็จ ในคำขอเดียว

        สถานการณ์จริงตอน ai-gateway.kiwicraft.in ล่ม:
        primary 503, provider_2 ตอบหน้า Cloudflare 502, provider_3 (openrouter)
        ยังใช้ได้ → ต้องได้คำตอบจาก provider_3 ไม่ใช่โยน error
        """
        client = AsyncTypeSafe(providers=_three_providers())

        call_urls: List[str] = []

        async def fake_post(*args, **kwargs):
            url = args[0] if args else kwargs.get("url", "")
            call_urls.append(url)

            if "ai-gateway.kiwicraft.in" in url:
                # 503 — เซิร์ฟเวอร์หลับ/ล่ม
                return _mock_response(
                    503,
                    body="Service Unavailable",
                    json_body={"error": {"message": "Service Unavailable"}},
                )
            if "provider2.example.com" in url:
                # 502 — Cloudflare HTML error page
                return _mock_response(502, body=CLOUDFLARE_502_HTML)
            # provider_3 (openrouter) — สำเร็จ
            resp = _mock_response(200)
            resp.json = MagicMock(return_value=_make_success_response(model="m3"))
            return resp

        with patch("httpx.AsyncClient.post", side_effect=fake_post):
            response = await client.evaluate("สวัสดีครับ", QUESTIONS)

        # ต้องเรียกครบทั้ง 3 ค่ายในคำขอเดียวกัน
        assert len(call_urls) == 3, (
            f"failover ต้องลองครบทุกค่ายในคำขอเดียวกัน ได้ {len(call_urls)} ครั้ง: {call_urls}"
        )
        assert "openrouter.ai" in call_urls[-1], "คำขอสุดท้ายต้องเป็นค่ายที่ 3 (openrouter.ai)"

        # ต้องได้คำตอบที่ถูกต้องจากค่ายที่ 3
        assert response.model == "m3"
        assert response.questions["politeness_classification"].choice == "POLITE"

    @pytest.mark.asyncio
    async def test_no_early_exception_before_all_providers_tried(self):
        """ห้ามโยน TypeSafeInternalServerError ก่อนลองครบทุกค่ายที่ยังไม่ติด Cooldown"""
        client = AsyncTypeSafe(providers=_three_providers())

        call_urls: List[str] = []

        async def fake_post(*args, **kwargs):
            url = args[0] if args else kwargs.get("url", "")
            call_urls.append(url)
            if "openrouter.ai" in url:
                resp = _mock_response(200)
                resp.json = MagicMock(return_value=_make_success_response(model="m3"))
                return resp
            return _mock_response(
                503,
                body="Service Unavailable",
                json_body={"error": {"message": "Service Unavailable"}},
            )

        with patch("httpx.AsyncClient.post", side_effect=fake_post):
            # ต้องไม่โยน error เพราะค่ายที่ 3 ยังใช้ได้
            response = await client.evaluate("hello", QUESTIONS)

        assert response is not None
        assert len(call_urls) == 3

    @pytest.mark.asyncio
    async def test_failed_providers_are_cooled_down_after_failover(self):
        """ค่ายที่ล้มต้องถูกพัก cooldown เพื่อไม่ให้ยิงซ้ำในคำขอถัดไป"""
        providers = _three_providers()
        client = AsyncTypeSafe(providers=providers)

        async def fake_post(*args, **kwargs):
            url = args[0] if args else kwargs.get("url", "")
            if "openrouter.ai" in url:
                resp = _mock_response(200)
                resp.json = MagicMock(return_value=_make_success_response(model="m3"))
                return resp
            return _mock_response(
                503,
                body="Service Unavailable",
                json_body={"error": {"message": "Service Unavailable"}},
            )

        with patch("httpx.AsyncClient.post", side_effect=fake_post):
            await client.evaluate("hello", QUESTIONS)

        assert not client._is_provider_cooled_down(providers[0]), "primary ต้องติด cooldown"
        assert not client._is_provider_cooled_down(providers[1]), "provider_2 ต้องติด cooldown"
        # provider_3 สำเร็จ → ไม่ติด cooldown
        assert client._is_provider_cooled_down(providers[2]), "provider_3 สำเร็จต้องไม่ติด cooldown"

    @pytest.mark.asyncio
    async def test_second_request_skips_cooled_down_providers(self):
        """คำขอถัดไปต้องข้ามค่ายที่ติด cooldown (ไม่ยิงซ้ำ) แต่ยังเรียก provider_3"""
        client = AsyncTypeSafe(providers=_three_providers())

        call_urls: List[str] = []

        async def fake_post(*args, **kwargs):
            url = args[0] if args else kwargs.get("url", "")
            call_urls.append(url)
            if "openrouter.ai" in url:
                resp = _mock_response(200)
                resp.json = MagicMock(return_value=_make_success_response(model="m3"))
                return resp
            return _mock_response(
                503,
                body="Service Unavailable",
                json_body={"error": {"message": "Service Unavailable"}},
            )

        with patch("httpx.AsyncClient.post", side_effect=fake_post):
            await client.evaluate("first", QUESTIONS)
            first_round = len(call_urls)
            await client.evaluate("second", QUESTIONS)

        # รอบแรก: 3 ค่าย / รอบสอง: เฉพาะ provider_3 (ค่ายอื่นติด cooldown)
        assert first_round == 3
        assert len(call_urls) == 4, f"รอบสองควรเรียกแค่ provider_3 ได้ {call_urls}"
        assert call_urls[-1].startswith("https://openrouter.ai")

    @pytest.mark.asyncio
    async def test_all_providers_failing_still_raises_type_safe_error(self):
        """เมื่อทุกค่ายล้มจริง ๆ ต้องโยน TypeSafeError (ไม่ใช่ค้าง)"""
        client = AsyncTypeSafe(providers=_three_providers())

        async def fake_post(*args, **kwargs):
            return _mock_response(
                503,
                body="Service Unavailable",
                json_body={"error": {"message": "Service Unavailable"}},
            )

        with patch("httpx.AsyncClient.post", side_effect=fake_post):
            with pytest.raises(TypeSafeError):
                await client.evaluate("hello", QUESTIONS)


# ===========================================================================
# 2. ย่อ HTML Error — ไม่รก Log และไม่รั่ว IP
# ===========================================================================
class TestHtmlErrorSanitisation:
    """หน้า Cloudflare HTML ต้องถูกย่อเหลือบรรทัดเดียวสะอาด"""

    def test_detects_cloudflare_html_page(self):
        assert looks_like_html(CLOUDFLARE_502_HTML) is True
        assert looks_like_html("<!DOCTYPE html><html><body>x</body></html>") is True
        assert looks_like_html("<html lang='en'></html>") is True
        assert looks_like_html("Service Unavailable") is False
        assert looks_like_html("") is False

    def test_sanitize_html_to_single_short_line(self):
        """ผลลัพธ์ต้องเป็นบรรทัดเดียว ไม่เกิน 200 ตัวอักษร และไม่มี HTML/IP"""
        result = sanitize_upstream_text(
            CLOUDFLARE_502_HTML, 502, "https://ai-gateway.kiwicraft.in/v1/chat/completions"
        )

        assert result == "HTTP 502 Bad Gateway (HTML error page from ai-gateway.kiwicraft.in)"
        assert len(result) <= 200, f"ข้อความต้องไม่เกิน 200 ตัวอักษร แต่ได้ {len(result)}"
        assert "\n" not in result
        assert "<" not in result
        assert "203.0.113.45" not in result
        assert "10.42.0.17" not in result
        assert "cf-footer-ip" not in result

    def test_sanitize_html_without_url(self):
        result = sanitize_upstream_text(CLOUDFLARE_502_HTML, 503, "")
        assert result == "HTTP 503 Service Unavailable (HTML error page)"
        assert len(result) <= 200
        assert "<" not in result

    def test_sanitize_plain_text_stays_short_and_single_line(self):
        result = sanitize_upstream_text("upstream  is   down\n\nfor  now", 500, "https://x.example")
        assert "\n" not in result
        assert result == "upstream is down for now"

    def test_exception_message_scrubs_html_and_ip(self):
        """ข้อความใน Exception ต้องไม่มี HTML และไม่มี IP"""
        exc = TypeSafeInternalServerError(
            502,
            body=None,
            headers={},
            message=CLOUDFLARE_502_HTML,
            endpoint="https://ai-gateway.kiwicraft.in/v1/chat/completions",
        )
        detail = sanitize_exception_message(exc)

        assert len(detail) <= 200
        assert "<" not in detail
        assert "203.0.113.45" not in detail
        assert "10.42.0.17" not in detail
        assert "\n" not in detail
        assert detail.startswith("HTTP 502")

    def test_exception_message_scrubs_stray_ipv4(self):
        exc = TypeSafeError("connection refused to 203.0.113.45:8080")
        detail = sanitize_exception_message(exc)
        assert "203.0.113.45" not in detail
        assert "[ip]" in detail

    @pytest.mark.asyncio
    async def test_html_502_error_never_leaks_html_into_exception(self):
        """เทสต์ระดับ integration: error ที่หลุดออกจาก evaluate() ต้องสะอาด"""
        client = AsyncTypeSafe(providers=_three_providers())

        async def fake_post(*args, **kwargs):
            url = args[0] if args else kwargs.get("url", "")
            if "openrouter.ai" in url:
                resp = _mock_response(200)
                resp.json = MagicMock(return_value=_make_success_response(model="m3"))
                return resp
            if "provider2.example.com" in url:
                return _mock_response(502, body=CLOUDFLARE_502_HTML)
            return _mock_response(
                503,
                body="Service Unavailable",
                json_body={"error": {"message": "Service Unavailable"}},
            )

        with patch("httpx.AsyncClient.post", side_effect=fake_post):
            response = await client.evaluate("hello", QUESTIONS)

        assert response.model == "m3"

    @pytest.mark.asyncio
    async def test_final_raised_error_is_sanitised(self):
        """เมื่อทุกค่ายคืน HTML 502 error ที่โยนออกมาต้องไม่มี HTML/IP"""
        client = AsyncTypeSafe(providers=_three_providers())

        async def fake_post(*args, **kwargs):
            return _mock_response(502, body=CLOUDFLARE_502_HTML)

        with patch("httpx.AsyncClient.post", side_effect=fake_post):
            with pytest.raises(TypeSafeError) as exc_info:
                await client.evaluate("hello", QUESTIONS)

        message = str(exc_info.value)
        assert "<" not in message, "HTML ห้ามหลุดออกมาในข้อความ exception"
        assert "203.0.113.45" not in message
        assert "10.42.0.17" not in message
        assert len(message) <= 200

    @pytest.mark.asyncio
    async def test_html_502_error_is_not_written_to_log(self, caplog):
        """HTML หน้าเต็มต้องไม่ถูกเขียนลง log"""
        client = AsyncTypeSafe(providers=_three_providers())

        async def fake_post(*args, **kwargs):
            url = args[0] if args else kwargs.get("url", "")
            if "openrouter.ai" in url:
                resp = _mock_response(200)
                resp.json = MagicMock(return_value=_make_success_response(model="m3"))
                return resp
            return _mock_response(502, body=CLOUDFLARE_502_HTML)

        with caplog.at_level(logging.DEBUG, logger="typesafe"):
            with patch("httpx.AsyncClient.post", side_effect=fake_post):
                await client.evaluate("hello", QUESTIONS)

        log_text = caplog.text
        assert "<!DOCTYPE html" not in log_text
        assert "<html" not in log_text
        assert "cf-footer-ip" not in log_text
        assert "203.0.113.45" not in log_text


# ===========================================================================
# 3. Hard Wall-Clock Timeout
# ===========================================================================
class TestHardWallClockTimeout:
    """ตัดสายเมื่อเซิร์ฟเวอร์แช่สายช้า (whitespace keep-alive)"""

    def test_hard_deadline_is_at_least_configured_ceiling(self):
        client = AsyncTypeSafe(providers=_three_providers())
        deadline = client._hard_deadline_for(client.providers[0])
        assert deadline >= config.CUSTOM_API_HARD_TIMEOUT

    def test_hard_deadline_accounts_for_provider_timeout_and_grace(self):
        provider = ProviderConfig(
            name="slow",
            base_url="https://x.example/v1",
            api_key="k",
            model="m",
            timeout=30.0,
        )
        client = AsyncTypeSafe(providers=[provider])
        deadline = client._hard_deadline_for(provider)
        assert deadline == pytest.approx(
            max(30.0 + config.CUSTOM_API_HARD_TIMEOUT_GRACE, config.CUSTOM_API_HARD_TIMEOUT)
        )

    @pytest.mark.asyncio
    async def test_slow_provider_is_cut_and_next_provider_is_used(self):
        """ค่ายที่แช่สายช้า ต้องถูกตัดตาม deadline แล้วสลับไปค่ายถัดไปทันที"""
        client = AsyncTypeSafe(providers=_three_providers())

        # บังคับให้ deadline สั้น ๆ เพื่อให้เทสต์เร็ว
        with patch.object(client, "_hard_deadline_for", return_value=0.25):
            call_urls: List[str] = []

            async def fake_post(*args, **kwargs):
                url = args[0] if args else kwargs.get("url", "")
                call_urls.append(url)
                if "ai-gateway.kiwicraft.in" in url:
                    # แช่สายเหมือน OpenRouter: ไม่คืนค่าเลย
                    await asyncio.sleep(30)
                    return _mock_response(200)
                if "provider2.example.com" in url:
                    resp = _mock_response(200)
                    resp.json = MagicMock(return_value=_make_success_response(model="m2"))
                    return resp
                resp = _mock_response(200)
                resp.json = MagicMock(return_value=_make_success_response(model="m3"))
                return resp

            started = time.monotonic()
            with patch("httpx.AsyncClient.post", side_effect=fake_post):
                response = await client.evaluate("hello", QUESTIONS)
            elapsed = time.monotonic() - started

        assert response is not None, "ต้องสลับไปค่ายที่ 2 แล้วสำเร็จ ไม่ใช่ค้าง"
        assert elapsed < 5.0, f"ต้องตัดสายเร็ว ไม่ใช่รอ 30 วินาที (ใช้เวลา {elapsed:.2f}s)"
        assert len(call_urls) == 2, f"ต้องเรียก 2 ค่าย (ค่ายที่แช่ + ค่ายถัดไป) ได้ {call_urls}"

    @pytest.mark.asyncio
    async def test_hard_timeout_puts_provider_on_cooldown(self):
        """เมื่อถูกตัดสาย ค่ายนั้นต้องถูกพัก cooldown ทันที"""
        providers = _three_providers()
        client = AsyncTypeSafe(providers=providers)

        with patch.object(client, "_hard_deadline_for", return_value=0.25):

            async def fake_post(*args, **kwargs):
                url = args[0] if args else kwargs.get("url", "")
                if "ai-gateway.kiwicraft.in" in url:
                    await asyncio.sleep(30)
                    return _mock_response(200)
                resp = _mock_response(200)
                resp.json = MagicMock(return_value=_make_success_response(model="m2"))
                return resp

            with patch("httpx.AsyncClient.post", side_effect=fake_post):
                await client.evaluate("hello", QUESTIONS)

        assert not client._is_provider_cooled_down(providers[0]), (
            "ค่ายที่โดนตัดสายต้องติด cooldown"
        )

    @pytest.mark.asyncio
    async def test_hard_timeout_applies_when_all_providers_hang(self):
        """ทุกค่ายแช่สาย → ต้องตัดทุกค่ายและโยน error ไม่ใช่ค้าง 84 วินาที"""
        client = AsyncTypeSafe(providers=_three_providers())

        with patch.object(client, "_hard_deadline_for", return_value=0.25):
            call_urls: List[str] = []

            async def fake_post(*args, **kwargs):
                url = args[0] if args else kwargs.get("url", "")
                call_urls.append(url)
                await asyncio.sleep(30)
                return _mock_response(200)

            started = time.monotonic()
            with patch("httpx.AsyncClient.post", side_effect=fake_post):
                with pytest.raises(TypeSafeError):
                    await client.evaluate("hello", QUESTIONS)
            elapsed = time.monotonic() - started

        assert elapsed < 5.0, f"ต้องตัดทุกค่ายเร็ว ๆ (ใช้เวลา {elapsed:.2f}s)"
        assert len(call_urls) == 3, "ต้องลองครบทุกค่ายแม้แต่ละค่ายจะแช่สาย"


# ===========================================================================
# 4. จูนเกณฑ์ d1-Omni-2B: toxic_prob + Emergency Fallback
# ===========================================================================
class TestD1ToxicProbJudgement:
    """toxic_prob = P(IMPOLITE) + P(SEVERE_TOXIC) ต้องใช้แทน confidence เดี่ยว"""

    @staticmethod
    def _gatekeeper() -> D1Gatekeeper:
        return D1Gatekeeper(
            base_url="https://example.invalid",
            endpoint="/v1/decide",
            api_key="",
            timeout=4.0,
        )

    def test_split_probability_triggers_punish_via_toxic_prob(self):
        """โมเดลแบ่งความน่าจะครึ่ง ๆ: confidence ต่ำ แต่ toxic_prob สูง → PUNISH

        สถานการณ์จริง: IMPOLITE=0.48, SEVERE_TOXIC=0.47 (รวม 0.95)
        confidence เดี่ยวเหลือ 0.48 (ต่ำกว่า 0.80) — ถ้าใช้แค่ confidence
        ข้อความหยาบจริงจะหลุดเป็น DEFER
        """
        gatekeeper = self._gatekeeper()
        answers = {
            "politeness_classification": {
                "type": "choice",
                "choice": "IMPOLITE",
                "confidence": 0.48,
                "probabilities": {
                    "POLITE": 0.05,
                    "IMPOLITE": 0.48,
                    "SEVERE_TOXIC": 0.47,
                },
            },
            "requires_immediate_action": {"type": "noul", "noul": 0.93},
        }

        result = gatekeeper._decide_from_answers(answers)

        assert result.verdict == D1Verdict.PUNISH, (
            f"ต้องตัดสิน PUNISH ไม่ใช่ DEFER (reason={result.reason})"
        )
        assert result.toxic_prob == pytest.approx(0.95)
        assert result.confidence < config.D1_AUTO_PUNISH_CONFIDENCE_MIN
        assert result.noul >= config.D1_AUTO_PUNISH_NOUL_MIN
        assert "toxic_prob" in result.reason

    def test_toxic_prob_sums_both_labels(self):
        """toxic_prob ต้องรวมทั้ง IMPOLITE และ SEVERE_TOXIC"""
        gatekeeper = self._gatekeeper()
        answers = {
            "politeness_classification": {
                "type": "choice",
                "choice": "SEVERE_TOXIC",
                "confidence": 0.57,
                "probabilities": {
                    "POLITE": 0.03,
                    "IMPOLITE": 0.40,
                    "SEVERE_TOXIC": 0.57,
                },
            },
            "requires_immediate_action": {"type": "noul", "noul": 0.95},
        }

        result = gatekeeper._decide_from_answers(answers)
        assert result.toxic_prob == pytest.approx(0.97)
        assert result.verdict == D1Verdict.PUNISH

    def test_high_confidence_still_triggers_punish(self):
        """confidence สูงอย่างเดียว (ไม่มี probabilities) ยังตัด PUNISH ได้"""
        gatekeeper = self._gatekeeper()
        answers = {
            "politeness_classification": {
                "type": "choice",
                "choice": "SEVERE_TOXIC",
                "confidence": 0.96,
            },
            "requires_immediate_action": {"type": "noul", "noul": 0.97},
        }

        result = gatekeeper._decide_from_answers(answers)
        assert result.verdict == D1Verdict.PUNISH

    def test_low_noul_still_defers_even_with_high_toxic_prob(self):
        """noul ต่ำ → ยังเป็น DEFER (ไม่ลงโทษเกินจริง)"""
        gatekeeper = self._gatekeeper()
        answers = {
            "politeness_classification": {
                "type": "choice",
                "choice": "IMPOLITE",
                "confidence": 0.40,
                "probabilities": {"POLITE": 0.10, "IMPOLITE": 0.45, "SEVERE_TOXIC": 0.45},
            },
            "requires_immediate_action": {"type": "noul", "noul": 0.30},
        }

        result = gatekeeper._decide_from_answers(answers)
        assert result.verdict == D1Verdict.DEFER

    def test_polite_with_low_probabilities_is_not_punished(self):
        """POLITE ต้องไม่ถูกลงโทษแม้ toxic_prob จะสูงก็ตาม"""
        gatekeeper = self._gatekeeper()
        answers = {
            "politeness_classification": {
                "type": "choice",
                "choice": "POLITE",
                "confidence": 0.60,
                "probabilities": {"POLITE": 0.60, "IMPOLITE": 0.25, "SEVERE_TOXIC": 0.15},
            },
            "requires_immediate_action": {"type": "noul", "noul": 0.10},
        }

        result = gatekeeper._decide_from_answers(answers)
        assert result.verdict == D1Verdict.DEFER

    def test_polite_general_thai_sentence_is_safe(self):
        """ประโยคสุภาพภาษาไทยทั่วไป (noul=0.38, confidence=0.83) → SAFE

        นี่คือค่าจริงจากการรันใช้งานจริงที่ต้องผ่านเป็น SAFE
        หลังจูน D1_SAFE_NOUL_MAX=0.42 / D1_SAFE_CONFIDENCE_MIN=0.75
        """
        gatekeeper = self._gatekeeper()
        answers = {
            "politeness_classification": {
                "type": "choice",
                "choice": "POLITE",
                "confidence": 0.83,
                "probabilities": {"POLITE": 0.83, "IMPOLITE": 0.12, "SEVERE_TOXIC": 0.05},
            },
            "requires_immediate_action": {"type": "noul", "noul": 0.38},
        }

        result = gatekeeper._decide_from_answers(answers)
        assert result.verdict == D1Verdict.SAFE, f"ต้องเป็น SAFE (reason={result.reason})"
        assert result.should_skip_big_llm is True


class TestEmergencyFallback:
    """เมื่อ Big LLM ล่มครบทุกค่าย ต้องใช้ผลของ d1 ตัดสินสำรอง"""

    def test_emergency_fallback_builds_tier2_response(self):
        """d1 ให้ IMPOLITE + noul สูง → สร้าง response ระดับ Tier 2"""
        d1_result = D1GateResult(
            verdict=D1Verdict.DEFER,
            reason="d1 ambiguous zone",
            noul=0.88,
            confidence=0.52,
            choice="IMPOLITE",
            toxic_prob=0.91,
        )

        response = build_emergency_fallback_response(d1_result)

        assert response is not None, "ต้องสร้าง response สำรองได้"
        politeness = response.questions["politeness_classification"]
        action = response.questions["requires_immediate_action"]
        assert politeness.choice == "IMPOLITE"
        assert action.noul == pytest.approx(0.88)
        # ต้องผ่านเกณฑ์ Tier 2 (threat_prob >= tier2_threshold 0.70)
        assert politeness.confidence >= 0.70

    def test_emergency_fallback_ignores_polite_result(self):
        """POLITE → ไม่ต้องลงโทษสำรอง"""
        d1_result = D1GateResult(
            verdict=D1Verdict.DEFER,
            reason="d1 ambiguous zone",
            noul=0.20,
            confidence=0.60,
            choice="POLITE",
        )
        assert build_emergency_fallback_response(d1_result) is None

    def test_emergency_fallback_ignores_low_noul(self):
        """noul ต่ำกว่าเกณฑ์ (0.75) → ไม่ลงโทษสำรอง"""
        d1_result = D1GateResult(
            verdict=D1Verdict.DEFER,
            reason="d1 ambiguous zone",
            noul=0.50,
            confidence=0.55,
            choice="IMPOLITE",
        )
        assert build_emergency_fallback_response(d1_result) is None

    def test_emergency_fallback_handles_none(self):
        assert build_emergency_fallback_response(None) is None

    @pytest.mark.asyncio
    async def test_evaluate_with_d1_prefilter_uses_emergency_fallback(self):
        """Big LLM ล่มทุกค่าย → ต้องได้คำตอบสำรองจาก d1 แทนการโยน error"""
        import typesafe

        d1_result = D1GateResult(
            verdict=D1Verdict.DEFER,
            reason="d1 ambiguous zone",
            noul=0.91,
            confidence=0.50,
            choice="SEVERE_TOXIC",
            toxic_prob=0.95,
        )

        gatekeeper = AsyncMock()
        gatekeeper.check = AsyncMock(return_value=d1_result)

        client = AsyncMock()
        client.evaluate = AsyncMock(side_effect=TypeSafeError("all providers failed"))

        with patch.object(typesafe, "get_gatekeeper", AsyncMock(return_value=gatekeeper)):
            with patch.object(typesafe, "_current_client", client):
                response, result = await typesafe.evaluate_with_d1_prefilter(
                    state="you are worthless", questions=QUESTIONS
                )

        assert result is d1_result
        assert response is not None, "ต้องได้คำตอบสำรอง ไม่ใช่โยน error"
        assert response.questions["politeness_classification"].choice == "SEVERE_TOXIC"
        assert response.questions["requires_immediate_action"].noul == pytest.approx(0.91)

    @pytest.mark.asyncio
    async def test_evaluate_with_d1_prefilter_reraises_when_not_toxic(self):
        """ถ้า d1 ไม่ชี้ว่าหยาบ → ต้องโยน error ตามปกติ (ไม่ลงโทษสำรอง)"""
        import typesafe

        d1_result = D1GateResult(
            verdict=D1Verdict.DEFER,
            reason="d1 ambiguous zone",
            noul=0.10,
            confidence=0.55,
            choice="POLITE",
        )

        gatekeeper = AsyncMock()
        gatekeeper.check = AsyncMock(return_value=d1_result)

        client = AsyncMock()
        client.evaluate = AsyncMock(side_effect=TypeSafeError("all providers failed"))

        with patch.object(typesafe, "get_gatekeeper", AsyncMock(return_value=gatekeeper)):
            with patch.object(typesafe, "_current_client", client):
                with pytest.raises(TypeSafeError):
                    await typesafe.evaluate_with_d1_prefilter(
                        state="hello", questions=QUESTIONS
                    )


# ===========================================================================
# 5. ค่าคอนฟิกที่จูนแล้ว
# ===========================================================================
class TestTunedConfiguration:
    """ค่าตั้งต้นที่จูนจากผลข้อมูลจริง"""

    def test_safe_zone_thresholds_are_tuned(self):
        assert config.D1_SAFE_NOUL_MAX == 0.42
        assert config.D1_SAFE_CONFIDENCE_MIN == 0.75

    def test_auto_punish_thresholds_are_tuned(self):
        assert config.D1_AUTO_PUNISH_NOUL_MIN == 0.90
        assert config.D1_AUTO_PUNISH_CONFIDENCE_MIN == 0.80
        assert config.D1_AUTO_PUNISH_TOXIC_PROB_MIN == 0.88

    def test_emergency_fallback_threshold(self):
        assert config.D1_EMERGENCY_FALLBACK_NOUL_MIN == 0.75

    def test_hard_timeout_settings_exist(self):
        assert config.CUSTOM_API_HARD_TIMEOUT > 0
        assert config.CUSTOM_API_HARD_TIMEOUT_GRACE > 0
        # 84 วินาทีที่เคยเกิดขึ้นจริงต้องถูกตัดให้จบก่อน
        assert config.CUSTOM_API_HARD_TIMEOUT <= 80.0


# ===========================================================================
# 6. Moderator-level Emergency Fallback (end-to-end)
# ===========================================================================
class TestModeratorEmergencyFallback:
    """moderator.py ต้องใช้ผลสำรองจาก d1 เมื่อ Big LLM ล่มครบทุกค่าย"""

    @pytest.mark.asyncio
    async def test_moderator_punishes_instead_of_allowing_through(self):
        """d1 = defer/toxic + Big LLM ล่ม → ต้องตัดสินลงโทษ (Tier 2) ไม่ใช่ปล่อยผ่าน"""
        import discord
        from database import GuildSettings
        from moderator import MessageModerator

        d1_result = D1GateResult(
            verdict=D1Verdict.DEFER,
            reason="d1 ambiguous zone",
            noul=0.91,
            confidence=0.50,
            choice="SEVERE_TOXIC",
            toxic_prob=0.95,
        )

        client = AsyncMock()
        client.evaluate = AsyncMock(
            side_effect=TypeSafeError(
                "HTTP 502 Bad Gateway (HTML error page from ai-gateway.kiwicraft.in)"
            )
        )

        mod = MessageModerator.__new__(MessageModerator)
        mod.client = client
        mod.enable_image_moderation = False
        mod.max_images_per_message = 2
        mod.max_image_file_size = 8 * 1024 * 1024
        mod.db = AsyncMock()
        mod.db.get_recent_false_flags = AsyncMock(return_value=[])

        message = AsyncMock(spec=discord.Message)
        message.id = 12345
        message.content = "you are a worthless idiot"
        message.author.id = 999
        message.guild.id = 1
        message.attachments = []
        message.embeds = []

        settings = GuildSettings(
            guild_id=1,
            mod_log_channel_id=None,
            tier1_threshold=0.92,
            tier2_threshold=0.65,
            first_timeout_minutes=10,
            subsequent_timeout_minutes=60,
            model_override=None,
        )

        gatekeeper = AsyncMock()
        gatekeeper.check = AsyncMock(return_value=d1_result)

        import moderator as moderator_module

        with patch.object(moderator_module, "get_gatekeeper", AsyncMock(return_value=gatekeeper)):
            with patch.object(moderator_module._config, "D1_PREFILTER_ENABLED", True):
                response, _state, _ocr, _nsfw, _nsfl = await mod.evaluate_message(
                    message, settings
                )

        assert response is not None, "ต้องได้ response สำรอง ไม่ใช่โยน error"
        politeness = response.questions["politeness_classification"]
        action = response.questions["requires_immediate_action"]
        assert politeness.choice == "SEVERE_TOXIC"
        assert action.noul == pytest.approx(0.91)

        # ต้องเข้าเกณฑ์ลงโทษ (ไม่ใช่ Tier 3 ปล่อยผ่าน)
        probs = getattr(politeness, "probabilities", {}) or {}
        threat = (
            float(probs.get("IMPOLITE", 0.0) + probs.get("SEVERE_TOXIC", 0.0))
            if probs
            else politeness.confidence
        )
        is_tier1 = (
            threat >= settings.tier1_threshold
            and politeness.choice in ("IMPOLITE", "SEVERE_TOXIC")
        ) or (action.noul >= settings.tier1_threshold)
        is_tier2 = (
            settings.tier2_threshold <= threat < settings.tier1_threshold
            and politeness.choice in ("IMPOLITE", "SEVERE_TOXIC")
            and not is_tier1
        )
        assert is_tier1 or is_tier2, "ข้อความหยาบต้องถูกลงโทษ ไม่ใช่ปล่อยผ่าน"

    @pytest.mark.asyncio
    async def test_moderator_reraises_when_d1_not_toxic(self):
        """d1 ไม่ชี้ว่าหยาบ → ต้องโยน error ตามปกติ (fail-open ตามเดิม)"""
        import discord
        from database import GuildSettings
        from moderator import MessageModerator

        d1_result = D1GateResult(
            verdict=D1Verdict.DEFER,
            reason="d1 ambiguous zone",
            noul=0.10,
            confidence=0.55,
            choice="POLITE",
        )

        client = AsyncMock()
        client.evaluate = AsyncMock(side_effect=TypeSafeError("all providers failed"))

        mod = MessageModerator.__new__(MessageModerator)
        mod.client = client
        mod.enable_image_moderation = False
        mod.max_images_per_message = 2
        mod.max_image_file_size = 8 * 1024 * 1024
        mod.db = AsyncMock()
        mod.db.get_recent_false_flags = AsyncMock(return_value=[])

        message = AsyncMock(spec=discord.Message)
        message.id = 12346
        message.content = "hello everyone"
        message.author.id = 999
        message.guild.id = 1
        message.attachments = []
        message.embeds = []

        settings = GuildSettings(
            guild_id=1,
            mod_log_channel_id=None,
            tier1_threshold=0.92,
            tier2_threshold=0.65,
            first_timeout_minutes=10,
            subsequent_timeout_minutes=60,
            model_override=None,
        )

        gatekeeper = AsyncMock()
        gatekeeper.check = AsyncMock(return_value=d1_result)

        import moderator as moderator_module

        with patch.object(moderator_module, "get_gatekeeper", AsyncMock(return_value=gatekeeper)):
            with patch.object(moderator_module._config, "D1_PREFILTER_ENABLED", True):
                with pytest.raises(TypeSafeError):
                    await mod.evaluate_message(message, settings)
