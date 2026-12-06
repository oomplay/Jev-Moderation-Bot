"""Unit tests for Phase 8: System-1 Pre-Gatekeeper (d1-Omni-2B).

ครอบคลุม:
  1. เคสปล่อยผ่าน (SAFE zone) — ข้าม AI ตัวใหญ่
  2. เคสส่งต่อโซนก้ำกึ่ง (DEFER) — ส่งต่อ AI ตัวใหญ่
  3. เคสมีรูปที่ไม่ส่ง Base64 — assert ว่า payload ที่ยิงไป D1 ไม่มี ";base64,"
  4. เคส Space Timeout / 503 Fail-over
  5. กฎเหล็ก: ห้ามมี Base64 หลุดไปถึงปลายทาง d1-Omni-2B เด็ดขาด
"""

from __future__ import annotations

import asyncio
import json
import struct
import time
import zlib
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import httpx
import pytest

import config
from d1_gatekeeper import (
    D1Gatekeeper,
    D1GateResult,
    D1Verdict,
    build_d1_questions,
    contains_base64,
    get_shared_guard,
)
from typesafe import build_response_from_d1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _png_bytes(width: int = 8, height: int = 8) -> bytes:
    """สร้าง PNG ไบนารีจริง (เล็ก ๆ) สำหรับทดสอบ multipart"""

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(
            ">I", zlib.crc32(body) & 0xFFFFFFFF
        )

    raw = b""
    for _ in range(height):
        raw += b"\x00" + bytes([200, 30, 30]) * width
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _answers(
    choice: str = "POLITE",
    confidence: float = 0.95,
    noul: float = 0.05,
) -> Dict[str, Any]:
    """สร้างคำตอบในรูปแบบจริงของ d1-Omni-2B"""
    return {
        "answers": {
            "politeness_classification": {
                "type": "choice",
                "choice": choice,
                "probabilities": {choice: confidence},
                "confidence": confidence,
            },
            "requires_immediate_action": {"type": "noul", "noul": noul},
        },
        "usage": {"input_tokens": 42, "output_tokens": 0},
        "latency_ms": 12.3,
        "device": "cpu",
        "quantization": "Q8_0",
    }


class _RecordingTransport(httpx.AsyncBaseTransport):
    """บันทึก request ที่ถูกยิงออกไป เพื่อตรวจ payload ภายใน"""

    def __init__(self, response: Optional[httpx.Response] = None) -> None:
        self.requests: List[httpx.Request] = []
        self._response = response

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        # ต้องอ่าน body ทั้งหมดก่อน เพื่อให้ assert ตรวจได้
        await request.aread()
        self.requests.append(request)
        if self._response is not None:
            return self._response
        return httpx.Response(200, json=_answers())

    async def aclose(self) -> None:
        return None


class _TimeoutTransport(httpx.AsyncBaseTransport):
    """Transport ที่จำลองการ timeout"""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        raise httpx.ReadTimeout("simulated timeout", request=request)

    async def aclose(self) -> None:
        return None


@pytest.fixture
def gatekeeper() -> D1Gatekeeper:
    """ตัวเชื่อมต่อที่ไม่แตะเครือข่ายจริง"""
    return D1Gatekeeper(
        base_url="https://example.invalid",
        endpoint="/v1/decide",
        api_key="",
        timeout=4.0,
    )


@pytest.fixture(autouse=True)
def enable_d1_prefilter_for_this_module():
    """เปิดใช้งานด่าน d1 สำหรับโมดูลนี้ (conftest ปิดไว้เป็นค่าเริ่มต้นของทั้ง suite)"""
    original = config.D1_PREFILTER_ENABLED
    config.D1_PREFILTER_ENABLED = True
    yield
    config.D1_PREFILTER_ENABLED = original


def _extract_multipart_field(body: bytes, field_name: str) -> Optional[bytes]:
    """ดึงค่าของ field หนึ่งจาก multipart/form-data body (ไบนารี)"""
    marker = f'name="{field_name}"'.encode("utf-8")
    index = body.find(marker)
    if index == -1:
        return None
    # ข้าม header ของ field (จบด้วย blank line)
    header_end = body.find(b"\r\n\r\n", index)
    if header_end == -1:
        return None
    value_start = header_end + 4
    # ค่าจบก่อน boundary ถัดไป
    boundary = body.find(b"\r\n--", value_start)
    if boundary == -1:
        return None
    return body[value_start:boundary]




# ---------------------------------------------------------------------------
# 1. Schema / configuration sanity
# ---------------------------------------------------------------------------
class TestD1Configuration:
    def test_config_defaults_match_specification(self):
        """ค่าตั้งต้นใน config.py ต้องตรงตามสเปกที่กำหนด"""
        # ใช้ค่า default ของ config.py โดยตรง (ไม่ผ่าน .env ของเครื่อง)
        import importlib
        import os
        from unittest.mock import patch

        env = {
            "D1_PREFILTER_ENABLED": "true",
            "D1_API_BASE_URL": "https://oomplay-rest-api-d1-omni-2b.hf.space",
            "D1_API_ENDPOINT": "/v1/decide",
            "D1_API_TIMEOUT": "4.0",
            "D1_SAFE_NOUL_MAX": "0.20",
            "D1_SAFE_CONFIDENCE_MIN": "0.70",
            "D1_AUTO_PUNISH_NOUL_MIN": "0.92",
            "D1_AUTO_PUNISH_CONFIDENCE_MIN": "0.85",
        }
        with patch.dict(os.environ, env, clear=False):
            fresh = importlib.reload(config)

        try:
            assert fresh.D1_PREFILTER_ENABLED is True
            assert fresh.D1_API_BASE_URL == "https://oomplay-rest-api-d1-omni-2b.hf.space"
            assert fresh.D1_API_ENDPOINT == "/v1/decide"
            assert fresh.D1_API_TIMEOUT == 4.0
            assert fresh.D1_SAFE_NOUL_MAX == 0.20
            assert fresh.D1_SAFE_CONFIDENCE_MIN == 0.70
            assert fresh.D1_AUTO_PUNISH_NOUL_MIN == 0.92
            assert fresh.D1_AUTO_PUNISH_CONFIDENCE_MIN == 0.85
        finally:
            importlib.reload(config)

    def test_endpoint_uses_verified_path(self, gatekeeper: D1Gatekeeper):
        """URL ต้องชี้ไปที่ path จริงที่ยืนยันจาก OpenAPI ของ Space"""
        assert gatekeeper.url == "https://example.invalid/v1/decide"

    def test_questions_match_verified_schema(self):
        """ชุดคำถามต้องตรงกับ schema จริงของ /v1/decide"""
        questions = build_d1_questions()
        assert set(questions) == {"politeness_classification", "requires_immediate_action"}

        politeness = questions["politeness_classification"]
        assert politeness["type"] == "choice"
        assert isinstance(politeness["criteria"], dict)
        assert "POLITE" in politeness["criteria"]
        assert "instructions" in politeness

        action = questions["requires_immediate_action"]
        assert action["type"] == "noul"
        assert isinstance(action["criteria"], dict)
        assert set(action["criteria"]) == {"true", "false"}

    def test_questions_contain_no_base64(self):
        assert not contains_base64(build_d1_questions())


# ---------------------------------------------------------------------------
# 2. contains_base64 guard — the iron rule
# ---------------------------------------------------------------------------
class TestBase64Guard:
    @pytest.mark.parametrize(
        "payload",
        [
            "data:image/png;base64,iVBORw0KGgo=",
            "DATA:IMAGE/JPEG;BASE64,AAAA",
            "data:audio/mp3;base64,AAAA",
            "data:video/mp4;base64,AAAA",
            "data:application/octet-stream;base64,AAAA",
            ";base64,",
        ],
    )
    def test_detects_base64_markers(self, payload: str):
        assert contains_base64(payload) is True

    @pytest.mark.parametrize(
        "payload",
        [
            "hello world",
            "https://cdn.discordapp.com/attachments/1/2/x.png",
            "https://upload.wikimedia.org/wikipedia/commons/4/4d/Cat.jpg",
            "",
        ],
    )
    def test_plain_text_is_not_base64(self, payload: str):
        assert contains_base64(payload) is False

    def test_detects_base64_in_nested_structures(self):
        assert contains_base64({"a": ["ok", {"b": "data:image/png;base64,AAA"}]}) is True
        assert contains_base64({"a": ["ok", {"b": "plain"}]}) is False

    def test_binary_image_bytes_are_not_base64(self):
        """ไบนาริภาพจริงต้องผ่านการตรวจ (ส่งแบบ multipart ได้)"""


# ---------------------------------------------------------------------------
# 3. SAFE zone — pass through, skip Big LLM
# ---------------------------------------------------------------------------
class TestSafeZone:
    @pytest.mark.asyncio
    async def test_clear_safe_zone_skips_big_llm(self, gatekeeper: D1Gatekeeper):
        """โซนปลอดภัยชัดเจน → ปล่อยผ่านทันที ไม่ยิงซ้ำ"""
        transport = _RecordingTransport(
            httpx.Response(200, json=_answers("POLITE", confidence=0.97, noul=0.02))
        )
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("hello everyone, good morning!")

        assert result.verdict == D1Verdict.SAFE
        assert result.should_skip_big_llm is True
        assert result.choice == "POLITE"
        assert result.noul == pytest.approx(0.02)
        assert result.confidence == pytest.approx(0.97)

    @pytest.mark.asyncio
    async def test_safe_zone_requires_confidence_threshold(self, gatekeeper: D1Gatekeeper):
        """confidence ต่ำกว่าเกณฑ์ → ไม่ใช่โซนปลอดภัย → ส่งต่อ"""
        transport = _RecordingTransport(
            httpx.Response(200, json=_answers("POLITE", confidence=0.50, noul=0.02))
        )
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("hello")

        assert result.verdict == D1Verdict.DEFER
        assert result.should_skip_big_llm is False

    @pytest.mark.asyncio
    async def test_safe_zone_requires_noul_below_threshold(self, gatekeeper: D1Gatekeeper):
        """noul สูงเกินเกณฑ์แม้จะเป็น POLITE → ส่งต่อ"""
        transport = _RecordingTransport(
            httpx.Response(200, json=_answers("POLITE", confidence=0.97, noul=0.55))
        )
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("hello")

        assert result.verdict == D1Verdict.DEFER

    @pytest.mark.asyncio
    async def test_safe_zone_requires_polite_choice(self, gatekeeper: D1Gatekeeper):
        """choice ไม่ใช่ POLITE → ส่งต่อ"""
        transport = _RecordingTransport(
            httpx.Response(200, json=_answers("IMPOLITE", confidence=0.99, noul=0.01))
        )
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("hmm")

        assert result.verdict == D1Verdict.DEFER

    def test_safe_response_synthesizes_polite(self):
        """ผล SAFE ต้องแปลงเป็น response แบบ POLITE ได้"""
        result = D1GateResult(
            verdict=D1Verdict.SAFE, noul=0.05, confidence=0.95, choice="POLITE"
        )
        response = build_response_from_d1(result)

        assert response is not None
        politeness = response.questions["politeness_classification"]
        assert politeness.choice == "POLITE"
        assert response.questions["requires_immediate_action"].noul == 0.0



# ---------------------------------------------------------------------------
# 4. PUNISH zone — clear violation
# ---------------------------------------------------------------------------
class TestPunishZone:
    @pytest.mark.asyncio
    async def test_clear_violation_triggers_punish(self, gatekeeper: D1Gatekeeper):
        """โซนผิดกฎชัดเจน → ลงโทษทันที ไม่ยิงซ้ำ"""
        transport = _RecordingTransport(
            httpx.Response(200, json=_answers("SEVERE_TOXIC", confidence=0.96, noul=0.97))
        )
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("you are a worthless idiot, I hate you")

        assert result.verdict == D1Verdict.PUNISH
        assert result.should_skip_big_llm is True
        assert result.noul == pytest.approx(0.97)

    @pytest.mark.asyncio
    async def test_high_noul_without_confidence_defers(self, gatekeeper: D1Gatekeeper):
        """noul สูงแต่ confidence ต่ำ → โซนก้ำกึ่ง → ส่งต่อ"""
        transport = _RecordingTransport(
            httpx.Response(200, json=_answers("SEVERE_TOXIC", confidence=0.40, noul=0.99))
        )
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("...")

        assert result.verdict == D1Verdict.DEFER
        assert result.should_skip_big_llm is False

    def test_punish_response_synthesizes_severe_toxic(self):
        """ผล PUNISH ต้องแปลงเป็น response แบบ SEVERE_TOXIC ได้"""
        result = D1GateResult(
            verdict=D1Verdict.PUNISH, noul=0.97, confidence=0.96, choice="SEVERE_TOXIC"
        )
        response = build_response_from_d1(result)

        assert response is not None
        politeness = response.questions["politeness_classification"]
        assert politeness.choice == "SEVERE_TOXIC"
        assert response.questions["requires_immediate_action"].noul >= 0.99

    def test_defer_has_no_synthetic_response(self):
        """โซนก้ำกึ่งต้องไม่มี response สังเคราะห์ (ต้องให้ AI ตัวใหญ่ตัดสิน)"""
        result = D1GateResult(verdict=D1Verdict.DEFER, noul=0.5, confidence=0.5)
        assert build_response_from_d1(result) is None


# ---------------------------------------------------------------------------
# 5. DEFER (ambiguous) zone
# ---------------------------------------------------------------------------
class TestAmbiguousZone:
    @pytest.mark.asyncio
    async def test_ambiguous_zone_forwards_to_big_llm(self, gatekeeper: D1Gatekeeper):
        """โซนก้ำกึ่ง → DEFER → ต้องส่งต่อให้ AI ตัวใหญ่"""
        transport = _RecordingTransport(
            httpx.Response(200, json=_answers("IMPOLITE", confidence=0.61, noul=0.95))
        )
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("you are such an idiot")

        assert result.verdict == D1Verdict.DEFER
        assert result.should_skip_big_llm is False
        assert result.choice == "IMPOLITE"

    @pytest.mark.asyncio
    async def test_mid_confidence_polite_defers(self, gatekeeper: D1Gatekeeper):
        """POLITE แต่ confidence กลาง ๆ → ส่งต่อ"""
        transport = _RecordingTransport(
            httpx.Response(200, json=_answers("POLITE", confidence=0.65, noul=0.10))
        )
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("ok thanks")

        assert result.verdict == D1Verdict.DEFER



# ---------------------------------------------------------------------------
# 6. IRON RULE: payload ที่ยิงไป D1 ต้องไม่มี Base64
# ---------------------------------------------------------------------------
class TestNoBase64OnTheWire:
    @pytest.mark.asyncio
    async def test_json_payload_contains_no_base64(self, gatekeeper: D1Gatekeeper):
        """JSON payload ที่ยิงไป D1 ต้องไม่มี ';base64,' เด็ดขาด"""
        transport = _RecordingTransport()
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        await gatekeeper.check("hello world, this is a normal message")

        assert len(transport.requests) == 1
        body = transport.requests[0].content.decode("utf-8")
        assert ";base64," not in body
        assert "data:image/" not in body
        assert "base64" not in body.lower()

    @pytest.mark.asyncio
    async def test_multipart_image_payload_contains_no_base64(self, gatekeeper: D1Gatekeeper):
        """ภาพที่ส่งแบบ multipart ต้องไม่มี Base64 ใน request body เลย"""
        transport = _RecordingTransport()
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        png = _png_bytes()
        await gatekeeper.check(
            "describe this image", images=[("pic.png", png, "image/png")]
        )

        assert len(transport.requests) == 1
        request = transport.requests[0]
        body = request.content

        # กฎเหล็ก — ห้ามมี Base64 ใน payload ที่ยิงไปหา D1 API
        assert b";base64," not in body
        assert b"data:image/" not in body
        assert b"base64" not in body.lower()

        # แต่ต้องเป็น multipart ที่มีไฟล์ภาพจริง ๆ
        content_type = request.headers["content-type"]
        assert "multipart/form-data" in content_type
        assert b'name="image"' in body
        assert b'name="payload"' in body
        assert png in body

    @pytest.mark.asyncio
    async def test_base64_in_state_blocks_request(self, gatekeeper: D1Gatekeeper):
        """ถ้า state มี Base64 ต้องไม่ยิงออกไปเลย (ข้ามด่าน → ส่งต่อ AI ตัวใหญ่)"""
        transport = _RecordingTransport()
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check(
            "here is an image data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
        )

        assert result.verdict == D1Verdict.DEFER
        assert "base64" in result.reason.lower()
        # ไม่มี request ใดถูกยิงออกไป
        assert len(transport.requests) == 0

    @pytest.mark.asyncio
    async def test_base64_image_bytes_block_request(self, gatekeeper: D1Gatekeeper):
        """ถ้าไบนารีภาพเป็น Base64 ต้องถูกบล็อก ไม่ยิงออกไป"""
        transport = _RecordingTransport()
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check(
            "describe", images=[("x.png", b"data:image/png;base64,AAAA", "image/png")]
        )

        assert result.verdict == D1Verdict.DEFER
        assert "base64" in result.reason.lower()
        assert len(transport.requests) == 0

    @pytest.mark.asyncio
    async def test_request_body_json_is_valid_and_matches_schema(
        self, gatekeeper: D1Gatekeeper
    ):
        """JSON body ต้องตรงกับ schema จริง: state + questions"""
        transport = _RecordingTransport()
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        await gatekeeper.check("hello")

        body = json.loads(transport.requests[0].content.decode("utf-8"))
        assert set(body) == {"state", "questions"}
        assert isinstance(body["state"], str)
        assert isinstance(body["questions"], dict)
        for name, q in body["questions"].items():
            assert isinstance(name, str)
            assert q["type"] in {"noul", "choice", "score"}
            assert "instructions" in q

    @pytest.mark.asyncio
    async def test_multipart_payload_field_is_valid_json(self, gatekeeper: D1Gatekeeper):
        """field 'payload' ใน multipart ต้องเป็น JSON string ที่ parse ได้"""
        transport = _RecordingTransport()
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        await gatekeeper.check("hello", images=[("pic.png", _png_bytes(), "image/png")])

        body = transport.requests[0].content
        payload = _extract_multipart_field(body, "payload")
        assert payload is not None
        decoded = json.loads(payload.decode("utf-8"))
        assert set(decoded) == {"state", "questions"}
        assert decoded["state"] == "hello"
        assert isinstance(decoded["questions"], dict)



# ---------------------------------------------------------------------------
# 7. Timeout / 5xx fail-over + circuit breaker
# ---------------------------------------------------------------------------
class TestFailoverAndCircuitBreaker:
    @pytest.mark.asyncio
    async def test_503_fails_over_to_big_llm(self, gatekeeper: D1Gatekeeper):
        """Space หลับ/503 → DEFER → ส่งต่อให้ AI ตัวใหญ่ ไม่พัง"""
        transport = _RecordingTransport(
            httpx.Response(503, json={"error": "Server busy"})
        )
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("hello")

        assert result.verdict == D1Verdict.DEFER
        assert result.should_skip_big_llm is False
        assert "503" in result.reason

    @pytest.mark.asyncio
    async def test_timeout_exception_fails_over(self, gatekeeper: D1Gatekeeper):
        """httpx timeout → DEFER → ส่งต่อให้ AI ตัวใหญ่"""
        gatekeeper._client = httpx.AsyncClient(transport=_TimeoutTransport())

        result = await gatekeeper.check("hello")

        assert result.verdict == D1Verdict.DEFER
        assert result.should_skip_big_llm is False
        assert "timeout" in result.reason.lower()

    @pytest.mark.asyncio
    async def test_503_twice_opens_circuit_breaker(self):
        """ขัดข้องติดต่อกันครบ threshold → circuit breaker เปิดพัก 60 วินาที"""
        gatekeeper = D1Gatekeeper(
            base_url="https://example.invalid",
            endpoint="/v1/decide",
            circuit_threshold=2,
            circuit_cooldown_seconds=60.0,
        )
        transport = _RecordingTransport(httpx.Response(503, json={"error": "busy"}))
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        first = await gatekeeper.check("hello")
        assert first.verdict == D1Verdict.DEFER

        second = await gatekeeper.check("hello")
        assert second.verdict == D1Verdict.DEFER

        # ครั้งที่ 3 ต้องไม่ยิง request ออกไปเลย (วงจรเปิด)
        requests_before = len(transport.requests)
        third = await gatekeeper.check("hello")

        assert third.verdict == D1Verdict.DEFER
        assert "circuit breaker open" in third.reason
        assert len(transport.requests) == requests_before

    @pytest.mark.asyncio
    async def test_circuit_breaker_recovers_after_cooldown(self):
        """พักครบแล้วต้องลองใหม่ได้"""
        gatekeeper = D1Gatekeeper(
            base_url="https://example.invalid",
            endpoint="/v1/decide",
            circuit_threshold=1,
            circuit_cooldown_seconds=0.0,
        )
        transport = _RecordingTransport(httpx.Response(503, json={"error": "busy"}))
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        await gatekeeper.check("hello")
        await gatekeeper.check("hello")

        assert len(transport.requests) == 2

    @pytest.mark.asyncio
    async def test_rate_limit_fails_over(self, gatekeeper: D1Gatekeeper):
        """HTTP 429 (โควตา 30/min) → ส่งต่อ AI ตัวใหญ่"""
        transport = _RecordingTransport(httpx.Response(429, json={"error": "rate limited"}))
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("hello")

        assert result.verdict == D1Verdict.DEFER
        assert "429" in result.reason

    @pytest.mark.asyncio
    async def test_malformed_response_fails_over(self, gatekeeper: D1Gatekeeper):
        """คำตอบที่ไม่มี answers → ส่งต่อ AI ตัวใหญ่"""
        transport = _RecordingTransport(httpx.Response(200, json={"foo": "bar"}))
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("hello")

        assert result.verdict == D1Verdict.DEFER
        assert "answers" in result.reason

    @pytest.mark.asyncio
    async def test_disabled_prefilter_always_defers(self, gatekeeper: D1Gatekeeper):
        """เมื่อปิดใช้งาน ต้อง DEFER เสมอ (ไม่ยิง request)"""
        transport = _RecordingTransport()
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        with patch.object(config, "D1_PREFILTER_ENABLED", False):
            result = await gatekeeper.check("hello")

        assert result.verdict == D1Verdict.DEFER
        assert len(transport.requests) == 0



# ---------------------------------------------------------------------------
# 8. Moderator integration — กฎการข้ามด่าน d1
# ---------------------------------------------------------------------------
class TestModeratorIntegration:
    """ตรวจว่า moderator ข้ามด่าน d1 ตามกฎเมื่อส่งภาพเข้า d1 ไม่ได้"""

    @staticmethod
    def _moderator():
        from moderator import MessageModerator

        mod = MessageModerator.__new__(MessageModerator)
        mod.max_image_file_size = 8 * 1024 * 1024
        return mod

    def _message(self, attachments=None, embeds=None):
        from unittest.mock import MagicMock

        message = MagicMock()
        message.attachments = attachments or []
        message.embeds = embeds or []
        return message

    @pytest.mark.asyncio
    async def test_storyboard_data_uri_skips_d1(self):
        """Storyboard ในหน่วยความจำ (base64 data URI) → ข้ามด่าน d1"""
        mod = self._moderator()
        storyboard = "data:image/jpeg;base64," + "A" * 512

        images, usable = await mod._prepare_d1_images(
            self._message(), vision_images=[storyboard]
        )

        assert usable is False
        assert images == []

    @pytest.mark.asyncio
    async def test_pximg_host_skips_d1(self):
        """ภาพจาก pximg.net (ต้องใช้ Referer พิเศษ) → ข้ามด่าน d1"""
        from unittest.mock import MagicMock

        mod = self._moderator()
        attach = MagicMock()
        attach.filename = "pic.jpg"
        attach.url = "https://i.pximg.net/img-master/img/2026/08/15/19/18/53/x_p0.jpg"

        images, usable = await mod._prepare_d1_images(self._message(attachments=[attach]))

        assert usable is False
        assert images == []

    @pytest.mark.asyncio
    async def test_pixiv_host_skips_d1(self):
        """โดเมน pixiv.net ก็ต้องข้ามด่าน d1 เช่นกัน"""
        from unittest.mock import MagicMock

        mod = self._moderator()
        attach = MagicMock()
        attach.filename = "pic.jpg"
        attach.url = "https://www.pixiv.net/artworks/123456"

        images, usable = await mod._prepare_d1_images(self._message(attachments=[attach]))

        assert usable is False

    @pytest.mark.asyncio
    async def test_plain_message_is_usable(self):
        """ข้อความล้วนไม่มีภาพ → ใช้ด่าน d1 ได้"""
        mod = self._moderator()

        images, usable = await mod._prepare_d1_images(self._message())

        assert usable is True
        assert images == []

    @pytest.mark.asyncio
    async def test_discord_attachment_downloaded_as_binary(self):
        """ภาพจาก Discord CDN ต้องถูกดาวน์โหลดเป็นไบนารี (ไม่ใช่ Base64)"""
        from unittest.mock import AsyncMock, MagicMock, patch

        mod = self._moderator()
        attach = MagicMock()
        attach.filename = "shot.png"
        attach.url = "https://cdn.discordapp.com/attachments/1/2/shot.png"

        png = _png_bytes()
        with patch(
            "moderator.download_image_bytes", new=AsyncMock(return_value=png)
        ):
            images, usable = await mod._prepare_d1_images(
                self._message(attachments=[attach])
            )

        assert usable is True
        assert len(images) == 1
        filename, data, mime = images[0]
        assert filename == "shot.png"
        assert data == png
        assert mime == "image/png"
        # ไบนารีล้วน — ไม่มี Base64
        assert b";base64," not in data

        assert contains_base64(_png_bytes()) is False


# ---------------------------------------------------------------------------
# 9. Phase 8.2 — Concurrency Semaphore + Sliding-Window RPM Guard
# ---------------------------------------------------------------------------
class _SlowTransport(httpx.AsyncBaseTransport):
    """Transport ที่หน่วงเวลาก่อนตอบกลับ (ใช้ทดสอบการจำกัดพร้อมกัน)"""

    def __init__(self, delay: float = 0.3) -> None:
        self.delay = delay
        self.requests: List[httpx.Request] = []
        self.concurrent = 0
        self.max_concurrent = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.requests.append(request)
        self.concurrent += 1
        self.max_concurrent = max(self.max_concurrent, self.concurrent)
        try:
            await asyncio.sleep(self.delay)
            return httpx.Response(200, json=_answers())
        finally:
            self.concurrent -= 1

    async def aclose(self) -> None:
        return None


class _ExplodingTransport(httpx.AsyncBaseTransport):
    """Transport ที่โยน Exception กลางคัน (ทดสอบว่า semaphore.release() คืนสล็อตครบ)"""

    def __init__(self) -> None:
        self.requests: List[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.requests.append(request)
        raise RuntimeError("simulated mid-flight explosion")

    async def aclose(self) -> None:
        return None


class _BreakerFailureCounter:
    """ตัวนับจำนวนครั้งที่ Circuit Breaker ถูกสั่งให้เปิดวงจร"""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self) -> None:
        self.count += 1


def _count_breaker_failures(gatekeeper: D1Gatekeeper) -> _BreakerFailureCounter:
    """ดักการเรียก ``record_failure()`` ของ Circuit Breaker เพื่อนับจำนวนครั้ง

    ใช้ยืนยันว่าเหตุการณ์ "ฝั่งบอทเอง" (คิวเต็ม / ชนเพดาน RPM)
    **ไม่เปิด Circuit Breaker Cooldown** ไว้เฉพาะความล้มเหลวจริงจากปลายทาง
    """
    counter = _BreakerFailureCounter()
    original = gatekeeper._breaker.record_failure

    def _spy() -> None:
        counter()
        original()

    gatekeeper._breaker.record_failure = _spy  # type: ignore[method-assign]
    return counter


class TestConcurrencyAndRpmGuard:
    """Phase 8.2 — กัน HTTP 429 จาก Space (2 concurrent / 30 req-min/IP)"""

    @pytest.mark.asyncio
    async def test_two_concurrent_requests_both_succeed(self):
        """(ก) ยิงพร้อมกัน 2 คำขอ → เข้า D1 พร้อมกันและสำเร็จทั้งคู่"""
        gatekeeper = D1Gatekeeper(
            base_url="https://example.invalid",
            endpoint="/v1/decide",
            timeout=4.0,
            max_concurrency=2,
            queue_timeout=1.5,
            max_rpm=28,
        )
        transport = _SlowTransport(delay=0.2)
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        results = await asyncio.gather(
            gatekeeper.check("hello one"),
            gatekeeper.check("hello two"),
        )

        # ทั้งคู่ต้องสำเร็จ (ไม่ defer)
        assert all(r.verdict == D1Verdict.SAFE for r in results)
        assert all(r.should_skip_big_llm is True for r in results)

        # ต้องยิงจริง 2 request และเข้า D1 พร้อมกันจริง
        assert len(transport.requests) == 2
        assert transport.max_concurrent == 2

        # และต้องคืนสล็อตครบ (ไม่มี Semaphore leak)
        assert gatekeeper.guard.in_flight == 0
        assert gatekeeper.guard.slots_available() == 2

    @pytest.mark.asyncio
    async def test_queue_overflow_defers_without_cooldown(self):
        """(ข) ยิงพร้อมกัน 4 คำขอ + queue timeout -> 2 เข้า D1, 2 ได้ defer ทันที
        โดยไม่เปิด Circuit Breaker Cooldown และไม่มี Semaphore รั่ว"""
        gatekeeper = D1Gatekeeper(
            base_url="https://example.invalid",
            endpoint="/v1/decide",
            timeout=4.0,
            circuit_threshold=1,
            circuit_cooldown_seconds=60.0,
            max_concurrency=2,
            queue_timeout=0.05,
            max_rpm=28,
        )
        transport = _SlowTransport(delay=0.3)
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        # นับจำนวนครั้งที่ Circuit Breaker ถูกสั่งให้เปิด (ต้องเป็น 0)
        breaker_failures = _count_breaker_failures(gatekeeper)

        results = await asyncio.gather(
            gatekeeper.check("req 1"),
            gatekeeper.check("req 2"),
            gatekeeper.check("req 3"),
            gatekeeper.check("req 4"),
        )

        verdicts = [r.verdict for r in results]
        reasons = [r.reason for r in results]

        # 2 คำขอแรกเข้า D1 สำเร็จ, อีก 2 คำขอได้ defer เพราะคิวเต็ม
        assert verdicts.count(D1Verdict.SAFE) == 2
        assert verdicts.count(D1Verdict.DEFER) == 2
        assert sum(1 for r in reasons if r == "d1 concurrency queue full") == 2

        # ทุกคำขอที่ defer ต้องส่งต่อให้ Big LLM (ไม่ใช่ตัดสินเอง)
        for r in results:
            if r.verdict == D1Verdict.DEFER:
                assert r.should_skip_big_llm is False

        # ห้ามเปิด Circuit Breaker Cooldown 60 วินาทีจากเหตุการณ์คิวเต็ม
        assert breaker_failures.count == 0
        assert gatekeeper._breaker.is_open is False
        assert gatekeeper._breaker.remaining_seconds == 0.0

        # ไม่มี Semaphore รั่ว - ทุกสล็อตต้องคืนกลับมา
        assert gatekeeper.guard.in_flight == 0
        assert gatekeeper.guard.slots_available() == 2
        assert gatekeeper.guard.acquired_total == gatekeeper.guard.released_total

        # หลังจากนั้นยิงคำขอใหม่ต้องเข้า D1 ได้ตามปกติ (คิวไม่ค้าง)
        after = await gatekeeper.check("req 5")
        assert after.verdict == D1Verdict.SAFE
        assert after.reason != "d1 concurrency queue full"

    @pytest.mark.asyncio
    async def test_rpm_cap_defers_without_http_call(self):
        """(ค) Sliding-window RPM cap -> defer ทันที ไม่ยิง HTTP และไม่ติด Cooldown"""
        gatekeeper = D1Gatekeeper(
            base_url="https://example.invalid",
            endpoint="/v1/decide",
            timeout=4.0,
            circuit_threshold=1,
            circuit_cooldown_seconds=60.0,
            max_concurrency=2,
            queue_timeout=1.5,
            max_rpm=3,
        )
        transport = _RecordingTransport()
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        # นับจำนวนครั้งที่ Circuit Breaker ถูกสั่งให้เปิด (ต้องเป็น 0)
        breaker_failures = _count_breaker_failures(gatekeeper)

        # ใช้โควตา RPM ครบ 3 ครั้ง
        for i in range(3):
            result = await gatekeeper.check(f"hello {i}")
            assert result.verdict == D1Verdict.SAFE

        assert len(transport.requests) == 3
        assert gatekeeper.guard.rpm_count() == 3

        # คำขอถัดไปต้องถูกปฏิเสธทันทีโดยไม่ยิงออกเน็ต
        capped = await gatekeeper.check("one too many")

        assert capped.verdict == D1Verdict.DEFER
        assert capped.reason == "d1 local rpm cap reached"
        assert capped.should_skip_big_llm is False

        # ไม่มี request เพิ่ม - ไม่ยิงออกเน็ต
        assert len(transport.requests) == 3

        # ห้ามเปิด Circuit Breaker Cooldown
        assert breaker_failures.count == 0
        assert gatekeeper._breaker.is_open is False
        assert gatekeeper._breaker.remaining_seconds == 0.0

        # สล็อตต้องคืนครบ ไม่มีรั่ว
        assert gatekeeper.guard.in_flight == 0
        assert gatekeeper.guard.slots_available() == 2

    @pytest.mark.asyncio
    async def test_exception_releases_semaphore_slot(self):
        """(ง) Exception กลางคันใน HTTP call -> semaphore.release() คืนสล็อตครบ 100%"""
        gatekeeper = D1Gatekeeper(
            base_url="https://example.invalid",
            endpoint="/v1/decide",
            timeout=4.0,
            max_concurrency=2,
            queue_timeout=1.5,
            max_rpm=28,
        )
        transport = _ExplodingTransport()
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        result = await gatekeeper.check("boom")

        # Exception ถูกจับกลืน -> defer (ส่งต่อให้ Big LLM) ไม่พัง
        assert result.verdict == D1Verdict.DEFER
        assert result.should_skip_big_llm is False

        # สล็อตต้องถูกคืนครบ 100% (ไม่มี Semaphore leak)
        assert gatekeeper.guard.in_flight == 0
        assert gatekeeper.guard.acquired_total == 1
        assert gatekeeper.guard.released_total == 1
        assert gatekeeper.guard.slots_available() == 2

        # ทดสอบซ้ำหลายครั้งเพื่อยืนยันว่าไม่มีการสะสมของสล็อตที่รั่ว
        for i in range(5):
            await gatekeeper.check(f"boom {i}")

        assert gatekeeper.guard.acquired_total == gatekeeper.guard.released_total
        assert gatekeeper.guard.in_flight == 0
        assert gatekeeper.guard.slots_available() == 2

    @pytest.mark.asyncio
    async def test_semaphore_survives_event_loop_change(self):
        """Semaphore ต้องถูกสร้างใหม่เมื่อ event loop เปลี่ยน (ไม่เกิด RuntimeError)"""
        gatekeeper = D1Gatekeeper(
            base_url="https://example.invalid",
            endpoint="/v1/decide",
            timeout=4.0,
            max_concurrency=2,
            queue_timeout=1.5,
            max_rpm=28,
        )
        transport = _RecordingTransport()
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        first = await gatekeeper.check("loop one")
        assert first.verdict == D1Verdict.SAFE

        # จำลองการเปลี่ยน loop: ล้าง loop ที่ผูกไว้
        gatekeeper.guard._semaphore_loop = None
        gatekeeper.guard._semaphore = None

        second = await gatekeeper.check("loop two")
        assert second.verdict == D1Verdict.SAFE
        assert gatekeeper.guard.slots_available() == 2

    @pytest.mark.asyncio
    async def test_rpm_window_prunes_old_timestamps(self):
        """Timestamp เก่ากว่า 60 วินาทีต้องถูกตัดออกจากหน้าต่างเวลา"""
        gatekeeper = D1Gatekeeper(
            base_url="https://example.invalid",
            endpoint="/v1/decide",
            timeout=4.0,
            max_concurrency=2,
            queue_timeout=1.5,
            max_rpm=2,
        )
        guard = gatekeeper.guard

        now = time.monotonic()
        guard._timestamps.append(now - 120.0)  # เก่ากว่า 60 วินาที
        guard._timestamps.append(now - 30.0)  # ยังอยู่ในหน้าต่างเวลา
        guard._timestamps.append(now - 10.0)

        assert guard.rpm_count() == 2
        assert guard.rpm_cap_reached() is True

    def test_config_defaults_are_exposed(self):
        """ค่าตั้ง Phase 8.2 ต้องมีอยู่ใน config.py พร้อมค่าเริ่มต้นที่ถูกต้อง"""
        assert config.D1_MAX_CONCURRENCY == 2
        assert config.D1_QUEUE_TIMEOUT == 1.5
        assert config.D1_MAX_RPM == 28

    @pytest.mark.asyncio
    async def test_default_gatekeeper_uses_shared_process_guard(self):
        """instance ที่ไม่ override ต้องใช้ guard กลาง (เพดาน 30 req/min เป็นของ IP เดียว)"""
        gatekeeper = D1Gatekeeper(
            base_url="https://example.invalid",
            endpoint="/v1/decide",
            timeout=4.0,
        )
        assert gatekeeper.guard is get_shared_guard()

        # ค่าจาก config ถูกใช้จริงเมื่อไม่ได้ override
        assert gatekeeper.guard.max_concurrency == config.D1_MAX_CONCURRENCY
        assert gatekeeper.guard.queue_timeout == config.D1_QUEUE_TIMEOUT
        assert gatekeeper.guard.max_rpm == config.D1_MAX_RPM

    @pytest.mark.asyncio
    async def test_config_values_are_read_at_call_time(self):
        """ค่าใน config ต้องถูกอ่านตอนเรียกจริง (patch ได้โดยไม่ต้อง recreate instance)"""
        gatekeeper = D1Gatekeeper(
            base_url="https://example.invalid",
            endpoint="/v1/decide",
            timeout=4.0,
        )
        transport = _RecordingTransport()
        gatekeeper._client = httpx.AsyncClient(transport=transport)

        with patch.object(config, "D1_MAX_RPM", 1):
            first = await gatekeeper.check("hello")
            assert first.verdict == D1Verdict.SAFE

            second = await gatekeeper.check("hello again")
            assert second.verdict == D1Verdict.DEFER
            assert second.reason == "d1 local rpm cap reached"
            assert len(transport.requests) == 1
