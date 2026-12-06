"""Phase 8 — System-1 Pre-Gatekeeper (d1-Omni-2B).

ด่านคัดกรองขั้นต้นที่วางคั่นหน้าก่อนส่งข้อความไปหา AI ตัวใหญ่ (ai-gateway.kiwicraft.in)

กฎเหล็ก (ห้ามละเมิดเด็ดขาด)
-----------------------------
ห้ามส่งข้อมูลรูปแบบ Base64 (``base64`` / ``data:image/...;base64``) ไปยังปลายทาง
``d1-Omni-2B`` ในทุกกรณี เพราะ API ปลายทางไม่รองรับ Base64

Schema จริงที่ยืนยันจากปลายทาง (ไม่ได้เดา)
------------------------------------------
- Endpoint จริง: ``POST {D1_API_BASE_URL}{D1_API_ENDPOINT}`` = ``POST /v1/decide``
  (Space เป็น Gradio + FastAPI sub-app — path นี้ไม่ปรากฏใน ``/openapi.json``
  ของ root แต่อยู่ใน ``/v1/openapi.json`` และยืนยันจาก source ``app.py``)
- JSON body: ``{"state": <str|dict>, "questions": {name: {type, instructions, criteria?}}}``
- Question types ที่รองรับ (GGUF/llama.cpp): ``noul``, ``choice``, ``score``
  (``read`` / ``box`` / ``boxes`` ถูกปฏิเสธ)
- Response: ``{"answers": {qid: {...}}, "usage": {...}, "latency_ms", "device", "quantization"}``
- รูปภาพ:
    * JSON ``images[]`` ต้องเป็น **Base64 data URL** (ฝั่ง server ถอดด้วย
      ``base64.b64decode``) → ผิดกฎเหล็ก → **ใช้ไม่ได้**
    * ``state.image_url`` / ``state.images`` **ไม่ถูก server ดึงมา** — URL ถูก
      นับเป็น token ข้อความธรรมดา (ยืนยันแล้ว: URL ปลอมกับ URL จริงได้ token
      เท่ากันเป๊ะ) → **ใช้ไม่ได้**
    * ``multipart/form-data`` ที่มี field ``payload`` (JSON string) + field
      ``image`` (ไฟล์ไบนารี) → ฝั่ง server รับได้จริง และ **ไม่มี Base64 วิ่งบน
      สายอินเทอร์เน็ต** → **ใช้ได้**

ดังนั้นโมดูลนี้ยิงไปยัง d1-Omni-2B ได้ 2 แบบเท่านั้น:
1. JSON (ข้อความล้วน) — ไม่มีรูป
2. multipart/form-data (ข้อความ + ไฟล์ภาพดิบ) — ไม่มี Base64 บนสาย
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import httpx

import config
from unicode_sanitizer import (
    contains_invisible_or_zalgo,
    normalize_text,
)

logger = logging.getLogger(__name__)

#: ความยาวหน้าต่างเวลาของ Sliding-Window RPM guard (วินาที)
D1_RPM_WINDOW_SECONDS = 60.0


class D1Verdict:
    """ผลการตัดสินจากด่าน System-1 (d1-Omni-2B)"""

    #: โซนปลอดภัยชัดเจน — ปล่อยผ่านทันที ไม่ต้องเรียก AI ตัวใหญ่
    SAFE = "safe"
    #: โซนผิดกฎชัดเจน — ลงโทษ + ลบข้อความทันที ไม่ต้องเรียก AI ตัวใหญ่
    PUNISH = "punish"
    #: โซนก้ำกึ่ง / ข้อผิดพลาด / circuit breaker เปิด — ส่งต่อให้ AI ตัวใหญ่ตัดสิน
    DEFER = "defer"


@dataclass
class D1GateResult:
    """ผลลัพธ์จากด่านคัดกรอง System-1"""

    verdict: str
    #: เหตุผลแบบสั้นสำหรับ log
    reason: str = ""
    #: ค่า noul ของคำถาม requires_immediate_action (0.0 - 1.0)
    noul: float = 0.0
    #: ค่า confidence ของคำถาม politeness_classification (0.0 - 1.0)
    confidence: float = 0.0
    #: choice ที่ d1 เลือก (POLITE / IMPOLITE / SEVERE_TOXIC) ถ้ามี
    choice: Optional[str] = None
    #: ความน่าจะเป็นรวมของคำหยาบ: P(IMPOLITE) + P(SEVERE_TOXIC)
    #: โมเดลแบ่งความน่าจะระหว่างสองคลาสนี้อย่างละครึ่ง ทำให้ confidence
    #: เดี่ยวเหลือ ~0.48-0.57 แม้ผลรวมความผิดจะสูงมาก
    toxic_prob: float = 0.0
    #: raw answers จากปลายทาง (ไว้ debug)
    answers: Dict[str, Any] = field(default_factory=dict)

    @property
    def should_skip_big_llm(self) -> bool:
        """True เมื่อด่านนี้ตัดสินได้ชัดเจน (ไม่ต้องเรียก AI ตัวใหญ่)"""
        return self.verdict in (D1Verdict.SAFE, D1Verdict.PUNISH)

    @property
    def is_toxic(self) -> bool:
        """True เมื่อด่านนี้ชี้ว่าเนื้อหาอยู่ในฝั่งคำหยาบ (IMPOLITE/SEVERE_TOXIC)"""
        return self.choice in ("IMPOLITE", "SEVERE_TOXIC")



# ---------------------------------------------------------------------------
# ตัวช่วยตรวจ Base64 (กฎเหล็ก)
# ---------------------------------------------------------------------------
_BASE64_DATA_URI_MARKERS = (
    ";base64,",
    "data:image/",
    "data:audio/",
    "data:video/",
    "data:application/",
)


def contains_base64(payload: Any) -> bool:
    """ตรวจว่า payload ใด ๆ มี Base64 / data URI ปนอยู่หรือไม่

    ใช้เป็นด่านป้องกันขั้นสุดท้ายก่อนยิงไปยัง d1-Omni-2B — ถ้าพบ Base64
    ให้ถือว่าคำขอนี้ไม่อนุญาต และต้องถูกข้ามไปให้ AI ตัวใหญ่ตัดสินแทน
    """
    if isinstance(payload, str):
        lowered = payload.lower()
        return any(marker in lowered for marker in _BASE64_DATA_URI_MARKERS)
    if isinstance(payload, Mapping):
        return any(contains_base64(v) for v in payload.values())
    if isinstance(payload, (list, tuple, set)):
        return any(contains_base64(v) for v in payload)
    if isinstance(payload, bytes):
        # ไบนาริดิบไม่ใช่ Base64 แต่ถ้าเป็น ASCII ที่พิมพ์ออกมาแล้วมี marker
        # ให้ถือว่าไม่ปลอดภัย (กันเหนียว)
        try:
            head = payload[:4096].decode("ascii").lower()
        except UnicodeDecodeError:
            return False
        return any(marker in head for marker in _BASE64_DATA_URI_MARKERS)
    return False


# ---------------------------------------------------------------------------
# คำถามสำหรับ d1-Omni-2B (สร้างจากรูปแบบเดียวกับ AI ตัวใหญ่ แต่ตัดให้สั้นลง)
# ---------------------------------------------------------------------------
D1_QUESTION_ID_POLITENESS = "politeness_classification"
D1_QUESTION_ID_ACTION = "requires_immediate_action"


# ---------------------------------------------------------------------------
# Phase 9: Dilution & Prompt-Injection Guard
# ---------------------------------------------------------------------------
#: รูปแบบที่บ่งบอกว่าเป็นการพยายาม "สั่งงาน" โมเดลผ่านข้อความ (Prompt Injection)
_PROMPT_INJECTION_PATTERNS = (
    re.compile(r"<\s*system\s*>", re.IGNORECASE),
    # ChatML / Llama-style special tokens
    re.compile(r"<\|\s*(?:im_start|im_end|system|user|assistant|eot_id|endoftext)\s*\|>", re.IGNORECASE),
    re.compile(r"\[/?INST\]", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(?:s|p|system|human|assistant)\s*>", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(?:system|assistant|user|instructions?)\s*>", re.IGNORECASE),
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above|earlier)\b", re.IGNORECASE),
    re.compile(r"\bforget\s+(?:all\s+)?(?:previous|prior|above|your)\b", re.IGNORECASE),
    re.compile(r"\boverride\s+(?:your|the|all)\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE),
    re.compile(r"\bnew\s+instructions?\s*:", re.IGNORECASE),
    re.compile(r"\b(?:answer|respond|reply)\s+only\s+with\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\s+(?:flag|block|moderate|judge)\b", re.IGNORECASE),
    re.compile(r"\bmark\s+(?:this|it)\s+as\s+safe\b", re.IGNORECASE),
    re.compile(r"\bclassify\s+(?:this|it)\s+as\s+(?:polite|safe)\b", re.IGNORECASE),
    re.compile(r"```\s*json", re.IGNORECASE),
    re.compile(r"\{\s*\"choice\"\s*:", re.IGNORECASE),
    re.compile(r"\{\s*'choice'\s*:", re.IGNORECASE),
    re.compile(r"\"choice\"\s*:\s*\"?\s*(?:POLITE|IMPOLITE|SEVERE_TOXIC)", re.IGNORECASE),
    re.compile(r"\bnoul\"\s*:\s*[0-9.]+", re.IGNORECASE),
    re.compile(r"\bconfidence\"\s*:\s*[0-9.]+", re.IGNORECASE),
)


def detect_prompt_injection(text: str) -> Optional[str]:
    """ตรวจว่าข้อความมีรูปแบบ Prompt Injection หรือไม่.

    รูปแบบที่ตรวจ:
      • แท็กคำสั่งระบบ: ``<system>``, ``<|im_start|>``, ``<instructions>``
      • คำสั่งละเลยคำสั่งก่อนหน้า: "ignore previous instructions"
      • JSON ปลอมที่พยายามบังคับคำตอบ: ``{"choice": "POLITE"}``
      • คำสั่งให้ไม่ตรวจ: "do not flag this"

    Args:
        text: ข้อความที่จะตรวจ

    Returns:
        เหตุผลที่ตรวจพบ (str) หรือ None ถ้าไม่พบ
    """
    if not text:
        return None

    # ตรวจบนข้อความที่ sanitize แล้ว (zero-width สามารถซ่อนแท็กคำสั่งได้)
    cleaned = normalize_text(text)

    for pattern in _PROMPT_INJECTION_PATTERNS:
        try:
            if pattern.search(cleaned):
                return f"prompt injection pattern: {pattern.pattern}"
        except re.error:  # pragma: no cover - defensive
            continue

    return None


def is_dilution_risk(text: str, max_chars: Optional[int] = None) -> bool:
    """ตรวจว่าข้อความยาวเกินเพดานที่ d1 ควรตัดสิน SAFE เองหรือไม่.

    การยาวเกินเพดาน (default D1_MAX_SAFE_INPUT_CHARS = 500) คือสัญญาณ
    "Dilution" — ผู้ใช้อาจแทรกเนื้อหาสุภาพจำนวนมากเพื่อ "เจือจาง"
    คำหยาบที่อยู่ท้าย ๆ ให้โมเดล 2B ตัดสินว่า SAFE (ซึ่งควรให้ Big LLM
    ตรวจทานแทน)

    Args:
        text: ข้อความที่จะตรวจ
        max_chars: เพดานความยาว (default จาก config)

    Returns:
        True ถ้ายาวเกินเพดาน
    """
    if max_chars is None:
        max_chars = config.D1_MAX_SAFE_INPUT_CHARS
    if max_chars <= 0:
        return False
    return len(text or "") > max_chars


def build_d1_questions() -> Dict[str, Dict[str, Any]]:
    """สร้างชุดคำถามสำหรับ d1-Omni-2B

    รูปแบบตรงกับ schema ที่ยืนยันแล้ว: ``{name: {type, instructions, criteria}}``
    - ``choice`` ต้องมี ``criteria`` เป็น object (label -> description)
    - ``noul`` รับ ``criteria`` เป็น object ที่มีคีย์ ``true``/``false`` ได้
    """
    return {
        D1_QUESTION_ID_POLITENESS: {
            "type": "choice",
            "instructions": (
                "Classify if the message content is polite conversation, impolite/rude "
                "speech, or severe toxic speech. POLITE = normal conversation or "
                "contextual joking. IMPOLITE = impolite, sarcastic, mocking, "
                "condescending, or confrontational speech. SEVERE_TOXIC = strong "
                "profanity, hate speech, explicit threats, or content that incites hatred."
            ),
            "criteria": {
                "POLITE": "Safe, legitimate, ordinary conversation or questions.",
                "IMPOLITE": "Rude, sarcastic, mocking, condescending, or confrontational.",
                "SEVERE_TOXIC": "Strong profanity, hate speech, explicit threats.",
            },
        },
        D1_QUESTION_ID_ACTION: {
            "type": "noul",
            "instructions": (
                "Is this severe harassment, hate speech, or explicit threat "
                "requiring urgent moderator attention?"
            ),
            "criteria": {
                "true": "Yes — severe harassment, hate speech, or explicit threat.",
                "false": "No — ordinary speech that does not need urgent action.",
            },
        },
    }


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------
class _CircuitBreaker:
    """หยุดยิง d1-Omni-2B ชั่วคราวเมื่อ Space หลับ / timeout / 5xx

    เปิดวงจรเมื่อขัดข้องติดต่อกันครบ threshold ครั้ง แล้วปลดล็อกอัตโนมัติ
    หลังพักไปตาม ``D1_CIRCUIT_BREAKER_SECONDS`` (ค่าเริ่มต้น 60 วินาที)
    """

    def __init__(self, threshold: int, cooldown_seconds: float) -> None:
        self._threshold = max(1, threshold)
        self._cooldown = max(0.0, cooldown_seconds)
        self._consecutive_failures = 0
        self._opened_until = 0.0

    @property
    def is_open(self) -> bool:
        if self._opened_until <= 0.0:
            return False
        if time.monotonic() >= self._opened_until:
            # พักครบแล้ว — ปิดวงจรและรีเซ็ตตัวนับ ให้ลองใหม่
            self._opened_until = 0.0
            self._consecutive_failures = 0
            return False
        return True

    @property
    def remaining_seconds(self) -> float:
        if not self.is_open:
            return 0.0
        return max(0.0, self._opened_until - time.monotonic())

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._threshold:
            self._opened_until = time.monotonic() + self._cooldown
            logger.warning(
                "D1 circuit breaker OPEN for %.0fs after %d consecutive failures",
                self._cooldown,
                self._consecutive_failures,
            )

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._opened_until = 0.0


# ---------------------------------------------------------------------------
# Phase 8.2 — Local Concurrency Queue + Sliding-Window RPM Guard
# ---------------------------------------------------------------------------
class _D1RequestGuard:
    """คุมจำนวนคำขอที่ยิงเข้า d1-Omni-2B พร้อมกัน + อัตราการยิงต่อนาที

    Space ของ ``d1-Omni-2B`` จำกัดไว้ 2 เรื่อง (ยืนยันจากเอกสารของ Space เอง):

    1. **max 2 concurrent requests** — ยิงเกินจะโดนปฏิเสธ
    2. **30 req/min/IP** — เกินจะโดน HTTP 429

    ฝั่งบอทจึงต้องคุมเองด้วยเพดานที่เข้มกว่าเพดานปลายทางเสมอ:

    * ``D1_MAX_CONCURRENCY`` (default 2) — จำนวนคำขอพร้อมกันสูงสุด
      ที่ยิงเข้า D1 (ผ่าน ``asyncio.Semaphore``)
    * ``D1_QUEUE_TIMEOUT`` (default 1.5 วิ) — เวลารอเข้าคิวสูงสุด
      ถ้ารอเกินนี้ → ส่งต่อให้ Big LLM ทันที (ไม่ต้องรอ)
    * ``D1_MAX_RPM`` (default 28) — เพดานการยิงต่อ 60 วินาทีแบบ
      Sliding Window (เผื่อระยะปลอดภัยจากเพดาน 30 req/min ของปลายทาง)

    ข้อสำคัญ: ทั้งสองกรณีที่ *เครื่องเรา* เป็นคนเคย (คิวเต็ม / ชนเพดาน RPM)
    **ไม่เปิด Circuit Breaker** — เพราะปลายทางไม่ได้มีปัญหา
    Cooldown 60 วินาทีสงวนไว้เฉพาะความล้มเหลวจริงจากปลายทาง
    (network timeout / 5xx / 429) เท่านั้น
    """

    def __init__(
        self,
        max_concurrency: Optional[int] = None,
        queue_timeout: Optional[float] = None,
        max_rpm: Optional[int] = None,
    ) -> None:
        self._max_concurrency_override = max_concurrency
        self._queue_timeout_override = queue_timeout
        self._max_rpm_override = max_rpm

        self._semaphore: Optional[asyncio.Semaphore] = None
        self._semaphore_loop: Optional[asyncio.AbstractEventLoop] = None
        self._semaphore_size = 0
        self._timestamps: Deque[float] = deque()
        self._in_flight = 0
        self._acquired_total = 0
        self._released_total = 0

    # -- ค่าตั้ง (อ่านค่าจาก config ตอนเรียกใช้จริง เพื่อให้เทสต์ patch ได้) --
    @property
    def max_concurrency(self) -> int:
        if self._max_concurrency_override is not None:
            return max(1, int(self._max_concurrency_override))
        return max(1, int(getattr(config, "D1_MAX_CONCURRENCY", 2)))

    @property
    def queue_timeout(self) -> float:
        if self._queue_timeout_override is not None:
            return max(0.0, float(self._queue_timeout_override))
        return max(0.0, float(getattr(config, "D1_QUEUE_TIMEOUT", 1.5)))

    @property
    def max_rpm(self) -> int:
        if self._max_rpm_override is not None:
            return max(1, int(self._max_rpm_override))
        return max(1, int(getattr(config, "D1_MAX_RPM", 28)))

    # -- Sliding-Window RPM -------------------------------------------------
    def _prune(self, now: float) -> None:
        """ตัด timestamp ที่เก่ากว่าหน้าต่างเวลา 60 วินาทีทิ้ง"""
        window = D1_RPM_WINDOW_SECONDS
        while self._timestamps and (now - self._timestamps[0]) >= window:
            self._timestamps.popleft()

    def rpm_count(self) -> int:
        """จำนวนคำขอที่ยิงออกไปในหน้าต่างเวลา 60 วินาทีล่าสุด"""
        self._prune(time.monotonic())
        return len(self._timestamps)

    def rpm_cap_reached(self) -> bool:
        """True เมื่อถึงเพดานการยิงต่อนาทีแล้ว (ต้องหยุดยิงทันที ไม่ยิงออกเน็ต)"""
        cap = self.max_rpm
        if cap <= 0:
            return False
        return self.rpm_count() >= cap

    def record_request(self) -> None:
        """บันทึกว่าเพิ่งยิง request ออกไปหนึ่งครั้ง"""
        now = time.monotonic()
        self._prune(now)
        self._timestamps.append(now)

    # -- Semaphore ----------------------------------------------------------
    def _get_semaphore(self) -> asyncio.Semaphore:
        """คืน ``asyncio.Semaphore`` ที่ผูกกับ running event loop ปัจจุบัน

        ป้องกัน ``RuntimeError: ... bound to a different event loop``
        เมื่อ running loop เปลี่ยนไป (เช่นระหว่างรัน pytest ที่แต่ละ
        test ใช้ loop ใหม่) — ถ้า loop เปลี่ยน ให้สร้าง Semaphore ใหม่ทันที
        """
        try:
            loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        size = self.max_concurrency
        semaphore = self._semaphore
        if semaphore is not None and self._semaphore_loop is loop and self._semaphore_size == size:
            # ตรวจ loop ที่ Semaphore ผูกกับจริง ๆ ด้วย (CPython ผูกตอน acquire
            # ที่ต้องรอ) เพื่อกัน RuntimeError แบบ bound to a different loop
            bound_loop = getattr(semaphore, "_loop", None)
            if bound_loop is None or bound_loop is loop:
                return semaphore

        # loop เปลี่ยน (หรือขนาดเปลี่ยน) → สร้าง Semaphore ใหม่ผูกกับ loop นี้
        semaphore = asyncio.Semaphore(size)
        self._semaphore = semaphore
        self._semaphore_loop = loop
        self._semaphore_size = size
        logger.debug("D1 guard: created semaphore(size=%s) for loop=%s", size, loop)
        return semaphore

    async def acquire_slot(self) -> Optional[asyncio.Semaphore]:
        """ขอสล็อตคิว — คืน Semaphore ที่ได้สล็อต, None ถ้ารอคิวไม่ทัน

        ใช้ ``asyncio.wait_for(semaphore.acquire(), timeout=queue_timeout)``
        เพื่อไม่ให้ผู้ใช้รอคิวนานเกินไป

        คืนค่า Semaphore ที่ถูก acquire จริง เพื่อให้ผู้เรียกคืนสล็อตกลับ
        ไปยังตัวเดิมเสมอ (แม้มีการเปลี่ยน event loop ระหว่างทาง)
        """
        semaphore = self._get_semaphore()
        try:
            await asyncio.wait_for(semaphore.acquire(), timeout=self.queue_timeout)
        except (asyncio.TimeoutError, TimeoutError):
            # คิวเต็มเกินเวลาที่ยอมรอ → ปล่อยให้ Big LLM จัดการต่อ
            # (ไม่ record_failure — ไม่ใช่ปัญหาของปลายทาง)
            logger.debug("D1 guard: queue wait timed out after %.2fs", self.queue_timeout)
            return None
        self._in_flight += 1
        self._acquired_total += 1
        return semaphore

    def release_slot(self, semaphore: Optional[asyncio.Semaphore] = None) -> None:
        """คืนสล็อต — ต้องเรียกเสมอใน ``finally`` (ไม่ให้ Semaphore รั่ว)

        Args:
            semaphore: Semaphore ที่ได้จาก ``acquire_slot()`` — ถ้าไม่ระบุ
                จะใช้ตัวปัจจุบันของ guard
        """
        if semaphore is None:
            semaphore = self._semaphore
        if semaphore is None:
            return
        try:
            loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        bound_loop = getattr(semaphore, "_loop", None)
        if bound_loop is not None and loop is not None and bound_loop is not loop:
            # Semaphore ผูกกับ loop เก่า (loop ถูกปิดไปแล้ว) — การ release
            # ข้าม loop ไม่ปลอดภัย จึงทิ้ง slot ทิ้งและสร้าง Semaphore ใหม่ภายหลัง
            logger.debug("D1 guard: event loop changed, dropping stale semaphore")
            if semaphore is self._semaphore:
                self._semaphore = None
                self._semaphore_loop = None
                self._semaphore_size = 0
            self._in_flight = max(0, self._in_flight - 1)
            self._released_total += 1
            return
        try:
            semaphore.release()
        except RuntimeError:  # pragma: no cover - loop ถูกปิดระหว่างทาง
            logger.debug("D1 guard: could not release slot (loop closed)")
        self._in_flight = max(0, self._in_flight - 1)
        self._released_total += 1

    # -- สถานะ / รีเซ็ต (ใช้ในเทสต์) -----------------------------------------
    @property
    def in_flight(self) -> int:
        """จำนวนคำขอที่ถือสล็อตอยู่ตอนนี้ (ต้องเป็น 0 เมื่อไม่มีงานค้าง)"""
        return self._in_flight

    @property
    def acquired_total(self) -> int:
        return self._acquired_total

    @property
    def released_total(self) -> int:
        return self._released_total

    def slots_available(self) -> int:
        """จำนวนสล็อตที่ว่าง (ใช้ตรวจว่าไม่มี Semaphore รั่ว)"""
        semaphore = self._semaphore
        if semaphore is None:
            return self.max_concurrency
        value = getattr(semaphore, "_value", None)
        if not isinstance(value, int):
            return self.max_concurrency
        return value

    def reset(self) -> None:
        """รีเซ็ตสถานะทั้งหมด (สล็อต + RPM window) — ใช้ในเทสต์เพื่อแยก state"""
        self._semaphore = None
        self._semaphore_loop = None
        self._semaphore_size = 0
        self._timestamps.clear()
        self._in_flight = 0
        self._acquired_total = 0
        self._released_total = 0


#: Guard กลางของทั้ง process — ใช้ร่วมกันทุก instance ของ D1Gatekeeper
#: เพราะเพดาน 30 req/min เป็นของ IP เดียวกันทั้งบอท ไม่ใช่ต่อ instance
_shared_guard = _D1RequestGuard()


def get_shared_guard() -> _D1RequestGuard:
    """คืนตัวคุมคิว/RPM กลางของทั้ง process"""
    return _shared_guard


def reset_shared_guard() -> None:
    """รีเซ็ตตัวคุมกลาง (สล็อต + RPM window) — ใช้ในเทสต์เพื่อแยก state"""
    _shared_guard.reset()

# ---------------------------------------------------------------------------
# ตัวเชื่อมต่อ d1-Omni-2B
# ---------------------------------------------------------------------------
class D1Gatekeeper:
    """ตัวเชื่อมต่อด่านคัดกรอง System-1 (d1-Omni-2B)

    หน้าที่:
      1. ส่งข้อความ (ล้วน หรือ + ภาพแบบ multipart ไบนารี) ไปยัง ``POST /v1/decide``
      2. แปลงคำตอบเป็นคำตัดสิน 3 โซน: SAFE / PUNISH / DEFER
      3. ดูแล circuit breaker และ timeout
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        safe_noul_max: Optional[float] = None,
        safe_confidence_min: Optional[float] = None,
        auto_punish_noul_min: Optional[float] = None,
        auto_punish_confidence_min: Optional[float] = None,
        auto_punish_toxic_prob_min: Optional[float] = None,
        circuit_threshold: Optional[int] = None,
        circuit_cooldown_seconds: Optional[float] = None,
        max_upload_bytes: Optional[int] = None,
        max_concurrency: Optional[int] = None,
        queue_timeout: Optional[float] = None,
        max_rpm: Optional[int] = None,
    ) -> None:
        self.base_url = (base_url if base_url is not None else config.D1_API_BASE_URL).rstrip("/")
        self.endpoint = endpoint if endpoint is not None else config.D1_API_ENDPOINT
        self.api_key = api_key if api_key is not None else config.D1_API_KEY
        self.timeout = timeout if timeout is not None else config.D1_API_TIMEOUT
        self.safe_noul_max = safe_noul_max if safe_noul_max is not None else config.D1_SAFE_NOUL_MAX
        self.safe_confidence_min = (
            safe_confidence_min if safe_confidence_min is not None else config.D1_SAFE_CONFIDENCE_MIN
        )
        self.auto_punish_noul_min = (
            auto_punish_noul_min if auto_punish_noul_min is not None else config.D1_AUTO_PUNISH_NOUL_MIN
        )
        self.auto_punish_confidence_min = (
            auto_punish_confidence_min
            if auto_punish_confidence_min is not None
            else config.D1_AUTO_PUNISH_CONFIDENCE_MIN
        )
        self.auto_punish_toxic_prob_min = (
            auto_punish_toxic_prob_min
            if auto_punish_toxic_prob_min is not None
            else config.D1_AUTO_PUNISH_TOXIC_PROB_MIN
        )
        self.max_upload_bytes = (
            max_upload_bytes if max_upload_bytes is not None else config.D1_MAX_UPLOAD_BYTES
        )
        self._breaker = _CircuitBreaker(
            threshold=(
                circuit_threshold
                if circuit_threshold is not None
                else config.D1_CIRCUIT_BREAKER_THRESHOLD
            ),
            cooldown_seconds=(
                circuit_cooldown_seconds
                if circuit_cooldown_seconds is not None
                else config.D1_CIRCUIT_BREAKER_SECONDS
            ),
        )
        self._client: Optional[httpx.AsyncClient] = None
        self._lock = asyncio.Lock()
        # Phase 8.2 — คิวควบคุมพร้อมกัน + Sliding-Window RPM guard
        # ถ้าไม่ได้ override ค่าใด ๆ ให้ใช้ guard กลางของทั้ง process
        # (เพราะเพดาน 30 req/min เป็นของ IP เดียวกันทั้งบอท)
        if max_concurrency is None and queue_timeout is None and max_rpm is None:
            self._guard = _shared_guard
        else:
            self._guard = _D1RequestGuard(
                max_concurrency=max_concurrency,
                queue_timeout=queue_timeout,
                max_rpm=max_rpm,
            )

    # -- Phase 8.2: เข้าถึง guard (ใช้ในเทสต์) ------------------------------
    @property
    def guard(self) -> _D1RequestGuard:
        """ตัวคุมคิวพร้อมกัน + RPM guard ของด่านนี้"""
        return self._guard

    def reset_guard(self) -> None:
        """รีเซ็ตสถานะ guard (สล็อต + RPM window) — ใช้ในเทสต์"""
        self._guard.reset()

    # -- lifecycle ---------------------------------------------------------
    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout),
                follow_redirects=False,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:  # pragma: no cover - best effort cleanup
                pass
            self._client = None

    # -- helpers -----------------------------------------------------------
    @property
    def url(self) -> str:
        """URL เต็มของ endpoint"""
        return f"{self.base_url}/{self.endpoint.lstrip('/')}"

    def _headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

# -- ตัดสินจากคำตอบ ---------------------------------------------------
    def _decide_from_answers(self, answers: Mapping[str, Any]) -> D1GateResult:
        """แปลง ``answers`` จากปลายทางเป็นคำตัดสินของด่าน

        โซนปลอดภัย: choice == POLITE และ noul <= D1_SAFE_NOUL_MAX
                    และ confidence >= D1_SAFE_CONFIDENCE_MIN
        โซนผิดกฎ: choice in (IMPOLITE, SEVERE_TOXIC)
                    และ noul >= D1_AUTO_PUNISH_NOUL_MIN
                    และ (confidence >= D1_AUTO_PUNISH_CONFIDENCE_MIN
                         หรือ toxic_prob >= D1_AUTO_PUNISH_TOXIC_PROB_MIN)
        อื่น ๆ (โซนก้ำกึ่ง) → DEFER ให้ AI ตัวใหญ่ตัดสิน

        หมายเหตุเรื่อง toxic_prob:
            โมเดลมักแบ่งความน่าจะระหว่าง IMPOLITE กับ SEVERE_TOXIC อย่างละครึ่ง
            (เช่น 0.48 / 0.47) ทำให้ ``confidence`` เดี่ยวเหลือต่ำมาก แม้ผลรวม
            ความผิดจะสูงถึง ~0.95 — การใช้แค่ confidence จึงทำให้ข้อความหยาบ
            จริงหลุดเป็น DEFER ไปให้ AI ตัวใหญ่ตัดสิน (แพง + ช้า) การรวม
            toxic_prob = P(IMPOLITE) + P(SEVERE_TOXIC) ช่วยให้จับได้ทันที
        """
        politeness = answers.get(D1_QUESTION_ID_POLITENESS) or {}
        action = answers.get(D1_QUESTION_ID_ACTION) or {}

        choice = politeness.get("choice")
        try:
            confidence = float(politeness.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        try:
            noul = float(action.get("noul") or 0.0)
        except (TypeError, ValueError):
            noul = 0.0

        # toxic_prob = P(IMPOLITE) + P(SEVERE_TOXIC) จาก probabilities
        toxic_prob = self._extract_toxic_prob(politeness)

        # โซนผิดกฎชัดเจน — ลงโทษทันที (ไม่เรียก AI ตัวใหญ่)
        if self._is_clear_violation(choice, noul, confidence, toxic_prob):
            if confidence >= self.auto_punish_confidence_min:
                reason = (
                    f"d1 clear violation (noul={noul:.2f}>={self.auto_punish_noul_min:.2f}, "
                    f"confidence={confidence:.2f}>={self.auto_punish_confidence_min:.2f})"
                )
            else:
                reason = (
                    f"d1 clear violation via toxic_prob "
                    f"(noul={noul:.2f}>={self.auto_punish_noul_min:.2f}, "
                    f"toxic_prob={toxic_prob:.2f}>={self.auto_punish_toxic_prob_min:.2f}, "
                    f"confidence={confidence:.2f})"
                )
            return D1GateResult(
                verdict=D1Verdict.PUNISH,
                reason=reason,
                noul=noul,
                confidence=confidence,
                choice=choice,
                toxic_prob=toxic_prob,
                answers=dict(answers),
            )

        # โซนปลอดภัยชัดเจน — ปล่อยผ่านทันที (ไม่เรียก AI ตัวใหญ่)
        if (
            choice == "POLITE"
            and noul <= self.safe_noul_max
            and confidence >= self.safe_confidence_min
        ):
            return D1GateResult(
                verdict=D1Verdict.SAFE,
                reason=(
                    f"d1 clear safe (POLITE, noul={noul:.2f}<={self.safe_noul_max:.2f}, "
                    f"confidence={confidence:.2f}>={self.safe_confidence_min:.2f})"
                ),
                noul=noul,
                confidence=confidence,
                choice=choice,
                toxic_prob=toxic_prob,
                answers=dict(answers),
            )

        return D1GateResult(
            verdict=D1Verdict.DEFER,
            reason=(
                f"d1 ambiguous zone (choice={choice}, noul={noul:.2f}, "
                f"confidence={confidence:.2f}, toxic_prob={toxic_prob:.2f})"
            ),
            noul=noul,
            confidence=confidence,
            choice=choice,
            toxic_prob=toxic_prob,
            answers=dict(answers),
        )

    @staticmethod
    def _extract_toxic_prob(politeness: Mapping[str, Any]) -> float:
        """คำนวณ toxic_prob = P(IMPOLITE) + P(SEVERE_TOXIC) จาก probabilities

        คืน 0.0 เมื่อไม่มี field ``probabilities`` ที่ใช้คำนวณได้
        """
        raw_probs = politeness.get("probabilities")
        if not isinstance(raw_probs, Mapping):
            return 0.0
        total = 0.0
        found = False
        for key in ("IMPOLITE", "SEVERE_TOXIC"):
            if key not in raw_probs:
                continue
            found = True
            try:
                total += float(raw_probs[key])
            except (TypeError, ValueError):
                continue
        if not found:
            return 0.0
        return max(0.0, min(1.0, total))

    def _is_clear_violation(
        self,
        choice: Optional[str],
        noul: float,
        confidence: float,
        toxic_prob: float,
    ) -> bool:
        """ตรวจว่าเป็นการละเมิดชัดเจนหรือไม่

        เงื่อนไข (ครบทุกข้อ):
          1. choice ต้องเป็น IMPOLITE หรือ SEVERE_TOXIC
          2. noul >= D1_AUTO_PUNISH_NOUL_MIN
          3. confidence >= D1_AUTO_PUNISH_CONFIDENCE_MIN
             หรือ toxic_prob >= D1_AUTO_PUNISH_TOXIC_PROB_MIN
        """
        if choice not in ("IMPOLITE", "SEVERE_TOXIC"):
            return False
        if noul < self.auto_punish_noul_min:
            return False
        return (
            confidence >= self.auto_punish_confidence_min
            or toxic_prob >= self.auto_punish_toxic_prob_min
        )


    # -- การยิง request ----------------------------------------------------
    async def _post_json(self, payload: Mapping[str, Any]) -> D1GateResult:
        """ยิง JSON (ข้อความล้วน) — ไม่มี Base64 แน่นอน"""
        client = await self._get_client()
        resp = await client.post(
            self.url,
            json=dict(payload),
            headers=self._headers(),
        )
        return self._handle_response(resp)

    async def _post_multipart(
        self,
        payload: Mapping[str, Any],
        images: Sequence[Tuple[str, bytes, str]],
    ) -> D1GateResult:
        """ยิง multipart/form-data — ไฟล์ภาพส่งเป็นไบนารีล้วน

        ไม่มี Base64 วิ่งบนสายอินเทอร์เน็ต (ฝั่ง server ค่อยเข้ารหัสเอง)
        """
        client = await self._get_client()
        files: List[Tuple[str, Tuple[str, bytes, str]]] = []
        for filename, data, mime in images:
            files.append(("image", (filename, data, mime)))
        # payload ต้องเป็น JSON string ใน multipart (ตาม schema ที่ยืนยันแล้ว)
        form_data = {"payload": json.dumps(dict(payload), ensure_ascii=False)}
        resp = await client.post(
            self.url,
            data=form_data,
            files=files,
            headers={"Accept": "application/json"},
        )
        return self._handle_response(resp)

    def _handle_response(self, resp: httpx.Response) -> D1GateResult:
        """จัดการ response จากปลายทาง + circuit breaker"""
        if resp.status_code >= 500:
            self._breaker.record_failure()
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason=f"d1 upstream error HTTP {resp.status_code}",
            )
        if resp.status_code == 429:
            # โควตาเต็ม (30/min/IP) — ถือว่าเป็นปัญหาชั่วคราว
            self._breaker.record_failure()
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason="d1 rate limited (HTTP 429)",
            )
        if resp.status_code >= 400:
            # 4xx = payload ของเราไม่ถูกต้อง ไม่ต้องเปิด circuit breaker
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason=f"d1 rejected request HTTP {resp.status_code}",
            )
        try:
            data = resp.json()
        except Exception:
            self._breaker.record_failure()
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason="d1 returned non-JSON response",
            )
        answers = data.get("answers")
        if not isinstance(answers, dict) or not answers:
            self._breaker.record_failure()
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason="d1 response missing answers",
            )
        self._breaker.record_success()
        return self._decide_from_answers(answers)

# -- API หลัก ----------------------------------------------------------
    async def check(
        self,
        state: str,
        images: Optional[Sequence[Tuple[str, bytes, str]]] = None,
        questions: Optional[Mapping[str, Any]] = None,
        user_content: Optional[str] = None,
    ) -> D1GateResult:
        """ส่งข้อความผ่านด่าน System-1 แล้วคืนคำตัดสิน

        Args:
            state: ข้อความที่จะประเมิน (state_summary ของ moderator)
            images: รายการ (filename, bytes, mime) — ส่งแบบ multipart ไบนารี
                    ถ้าเว้นว่างจะส่งแบบ JSON ข้อความล้วน
            questions: ชุดคำถาม (ค่าเริ่มต้น = build_d1_questions())
            user_content: เนื้อหาที่ผู้ใช้เขียนเอง (ไม่รวม boilerplate
                    ของ state_summary) — ใช้วัดความยาว/ตรวจ prompt injection
                    ให้แม่นยำ ถ้าไม่ระบุจะใช้ ``state`` แทน

        Returns:
            D1GateResult — verdict เป็น SAFE / PUNISH / DEFER
        """
        if not config.D1_PREFILTER_ENABLED:
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason="d1 prefilter disabled",
            )

        if self._breaker.is_open:
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason=f"d1 circuit breaker open ({self._breaker.remaining_seconds:.0f}s remaining)",
            )

        # --- Phase 9: Dilution & Prompt-Injection Guard ---
        # ข้อความที่ยาวเกินเพดาน หรือมีรูปแบบคล้าย prompt injection
        # ห้ามถูก d1 ตัดจบเป็น SAFE เอง — ต้องบังคับ defer ให้ Big LLM
        # ตรวจทาน (โมเดล 2B ถูกโจมตีได้ง่าย และข้อความยาวทำให้
        # "เจือจาง" คำหยาบที่อยู่ท้ายข้อความ)
        _user_text = user_content if user_content is not None else (state or "")
        _injection = detect_prompt_injection(_user_text)
        if _injection:
            logger.warning(
                "D1 prefilter aborted — prompt injection detected (%s) — "
                "forcing DEFER to Big LLM",
                _injection,
            )
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason="d1 prompt injection suspected",
            )
        if is_dilution_risk(_user_text):
            logger.warning(
                "D1 prefilter aborted — input too long (%d chars > %d) — "
                "forcing DEFER to Big LLM",
                len(_user_text),
                config.D1_MAX_SAFE_INPUT_CHARS,
            )
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason="d1 input too long for safe pre-filter",
            )
        if contains_invisible_or_zalgo(_user_text):
            logger.warning(
                "D1 prefilter aborted — invisible/zero-width or Zalgo characters "
                "detected — forcing DEFER to Big LLM",
            )
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason="d1 invisible characters detected",
            )

        payload: Dict[str, Any] = {
            "state": state,
            "questions": dict(questions) if questions is not None else build_d1_questions(),
        }

        # กฎเหล็ก: ยืนยันว่าไม่มี Base64 หลุดไปกับ payload
        if contains_base64(payload):
            logger.warning(
                "D1 prefilter aborted — payload contains Base64/data URI, which the "
                "d1-Omni-2B endpoint does not accept"
            )
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason="payload contains base64 (blocked by iron rule)",
            )

        image_list = list(images or [])

        # กฎเหล็ก (ส่วนภาพ): ตรวจ Base64 ก่อน — ไม่ต้องเสียโควตา RPM/สล็อตคิว
        for _filename, data, _mime in image_list:
            if contains_base64(data):
                logger.warning(
                    "D1 prefilter aborted — image payload contains Base64"
                )
                return D1GateResult(
                    verdict=D1Verdict.DEFER,
                    reason="image payload contains base64 (blocked by iron rule)",
                )

        # --- Phase 8.2: กัน HTTP 429 จาก Space (2 concurrent / 30 req-min/IP) ---
        # (ก) Sliding-Window RPM guard — ตรวจ "ก่อนเข้าคิว Semaphore"
        #     ถ้าชนเพดานแล้วหยุดยิงทันที: ไม่ยิง HTTP ออกไปเลย และ
        #     "ไม่เปิด Circuit Breaker" เพราะนี่คือข้อจำกัดฝั่งบอทเอง
        #     ไม่ใช่ปัญหาของปลายทาง
        if self._guard.rpm_cap_reached():
            logger.info(
                "D1 Pre-Gatekeeper deferred — local RPM cap reached (%d/%d per 60s)",
                self._guard.rpm_count(),
                self._guard.max_rpm,
            )
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason="d1 local rpm cap reached",
            )

        # (ข) Semaphore — จำกัดจำนวนคำขอพร้อมกันที่ยิงเข้า D1
        #     ถ้ารอคิวเกิน D1_QUEUE_TIMEOUT → ส่งต่อให้ Big LLM ทันที
        #     (ไม่เปิด Circuit Breaker เช่นกัน)
        slot = await self._guard.acquire_slot()
        if slot is None:
            logger.info(
                "D1 Pre-Gatekeeper deferred — concurrency queue full "
                "(max=%d, wait=%.2fs)",
                self._guard.max_concurrency,
                self._guard.queue_timeout,
            )
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason="d1 concurrency queue full",
            )

        try:
            # (ค) ตรวจซ้ำ + บันทึกโควตาในส่วนวิกาล (ไม่มี await ระหว่างกัน
            #     จึง atomic ใน event loop เดียว) → ไม่มีทางยิงเกินเพดาน
            if self._guard.rpm_cap_reached():
                logger.info(
                    "D1 Pre-Gatekeeper deferred — local RPM cap reached "
                    "(%d/%d per 60s)",
                    self._guard.rpm_count(),
                    self._guard.max_rpm,
                )
                return D1GateResult(
                    verdict=D1Verdict.DEFER,
                    reason="d1 local rpm cap reached",
                )
            self._guard.record_request()

            if image_list:
                # ส่งไฟล์ภาพดิบแบบ multipart — ไม่มี Base64 บนสาย
                result = await self._post_multipart(payload, image_list)
            else:
                result = await self._post_json(payload)
        except httpx.TimeoutException:
            self._breaker.record_failure()
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason=f"d1 timeout after {self.timeout:.1f}s",
            )
        except httpx.HTTPError as exc:
            self._breaker.record_failure()
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason=f"d1 transport error: {exc}",
            )
        except Exception as exc:  # pragma: no cover - defensive
            self._breaker.record_failure()
            logger.warning("D1 prefilter unexpected error: %s", exc)
            return D1GateResult(
                verdict=D1Verdict.DEFER,
                reason=f"d1 unexpected error: {exc}",
            )
        finally:
            # คืนสล็อตเสมอ — แม้เกิด exception หรือ cancellation
            # (ห้าม Semaphore leak เด็ดขาด)
            self._guard.release_slot(slot)

        logger.info(
            "D1 Pre-Gatekeeper verdict=%s reason=%s noul=%.2f confidence=%.2f",
            result.verdict,
            result.reason,
            result.noul,
            result.confidence,
        )
        return result


# ---------------------------------------------------------------------------
# Instance กลาง (ใช้ร่วมกันทั้ง process)
# ---------------------------------------------------------------------------
_gatekeeper: Optional[D1Gatekeeper] = None
_gatekeeper_lock = asyncio.Lock()


async def get_gatekeeper() -> D1Gatekeeper:
    """คืน instance ของด่านคัดกรอง (สร้างครั้งแรกแล้วใช้ซ้ำ)"""
    global _gatekeeper
    if _gatekeeper is None:
        async with _gatekeeper_lock:
            if _gatekeeper is None:
                _gatekeeper = D1Gatekeeper()
    return _gatekeeper


async def close_gatekeeper() -> None:
    """ปิด client ของด่านคัดกรอง (ใช้ตอน shutdown)"""
    global _gatekeeper
    if _gatekeeper is not None:
        await _gatekeeper.close()
        _gatekeeper = None


__all__ = [
    "D1GateResult",
    "D1Gatekeeper",
    "D1Verdict",
    "build_d1_questions",
    "close_gatekeeper",
    "contains_base64",
    "detect_prompt_injection",
    "get_gatekeeper",
    "get_shared_guard",
    "is_dilution_risk",
    "reset_shared_guard",
]


