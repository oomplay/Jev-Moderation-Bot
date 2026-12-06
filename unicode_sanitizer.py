"""Phase 9: Unicode Sanitizer — ล้างอักขระล่องหน / Homoglyph / Zalgo.

โมดูลนี้เป็น **แกนกลาง** ที่ทุกจุดที่รับ "ข้อความที่ผู้ใช้ควบคุมได้" ต้องเรียกใช้
ก่อนนำไปตัดสินใจใด ๆ ได้แก่:

  1. Local URL Guard (moderator._extract_blocked_url)
  2. Safe Pre-filter (moderator._is_locally_safe_content)
  3. Anti-Flood Duplicate Hash (moderator._check_anti_flood)
  4. Nickname Guard (main._process_nickname_guard)
  5. D1 Pre-Gatekeeper (d1_gatekeeper)
  6. Big LLM Prompt (moderator._sanitize_user_content_for_prompt)

ช่องโหว่ที่แก้:
  • **Zero-Width** (Z W S P) ทำให้ regex ตรวจ URL / โดเมนที่อยู่ใน
    BLOCKED_DOMAINS พลาดไป เช่น htt + ZWSP + p://discord.gg/xxxx
  • **RTL Override** (U+202A..U+202E) ทำให้ข้อความแสดงผลกลับด้าน
    และหลบการตรวจแบบ string-match ของโดเมน
  • **Homoglyph** (Cyrillic a vs Latin a) ทำให้ discord.gg กลายเป็น
    disсord.gg แล้วหลุดจาก invite-block
  • **Zalgo** (combining marks ซ้อนกันหลายชั้น) ทำให้โมเดลมองไม่ออก
    และสร้างอักขระมองไม่เห็นที่หลุดจากการตรวจแบบ exact-match

กลยุทธ์ (3 ชั้น):
  1. ตัดอักขระ invisible / format ทั้งหมดออก (zero-width, bidi, BOM, soft hyphen)
  2. unicodedata.normalize("NFKC", ...) — รวม compatibility forms
     (full-width -> ASCII, superscript, ligature)
  3. จำกัดจำนวนชั้นของ combining marks ต่ออักษรฐานไว้ที่ MAX_COMBINING_MARKS
     (เกินกำหนด -> ตัดทิ้ง) เพื่อกัน Zalgo

หมายเหตุเรื่อง Homoglyph: การ *แปลง* Cyrillic -> Latin ทั้งหมดอาจทำให้
ข้อความภาษารัสเซียผิดเพี้ยน ดังนั้นเราใช้แนวทางแบบ **"โดเมนแบบ Confusable"**
แทน: โดเมนที่อยู่ในรายการบล็อกจะถูกเทียบเทียบกับเวอร์ชัน "ย่อข้ามอักขระ
confusable" อัตโนมัติ โดยไม่แก้ไขเนื้อหาข้อความต้นฉบับ
"""

from __future__ import annotations

import unicodedata
from typing import List, Optional, Set

try:  # pragma: no cover - config is always importable in this project
    from config import MAX_COMBINING_MARKS
except Exception:  # pragma: no cover - defensive fallback
    MAX_COMBINING_MARKS = 3


# ---------------------------------------------------------------------------
# อักขระ "ล่องหน" ที่ต้องตัดออกโดยไม่มีเงื่อนไข
# ---------------------------------------------------------------------------
#: Zero-width + word-joiner + invisible operators + BOM + soft hyphen
ZERO_WIDTH_CHARS: Set[str] = {
    "\u200b",  # ZERO WIDTH SPACE
    "\u200c",  # ZERO WIDTH NON-JOINER
    "\u200d",  # ZERO WIDTH JOINER
    "\u2060",  # WORD JOINER
    "\u2061",  # FUNCTION APPLICATION
    "\u2062",  # INVISIBLE TIMES
    "\u2063",  # INVISIBLE SEPARATOR
    "\u2064",  # INVISIBLE PLUS
    "\u2066",  # LEFT-TO-RIGHT ISOLATE
    "\u2067",  # RIGHT-TO-LEFT ISOLATE
    "\u2068",  # FIRST STRONG ISOLATE
    "\u2069",  # POP DIRECTIONAL ISOLATE
    "\ufeff",  # ZERO WIDTH NO-BREAK SPACE / BOM
    "\u00ad",  # SOFT HYPHEN
}

#: Bidi control (RTL/LTR override & embedding)
BIDI_CONTROL_CHARS: Set[str] = {
    "\u200e",  # LEFT-TO-RIGHT MARK
    "\u200f",  # RIGHT-TO-LEFT MARK
    "\u202a",  # LEFT-TO-RIGHT EMBEDDING
    "\u202b",  # RIGHT-TO-LEFT EMBEDDING
    "\u202c",  # POP DIRECTIONAL FORMATTING
    "\u202d",  # LEFT-TO-RIGHT OVERRIDE
    "\u202e",  # RIGHT-TO-LEFT OVERRIDE
}

#: อักขระควบคุม C0/C1 อื่น ๆ ที่ไม่ควรผ่านเข้าระบบ (เหลือ \n \t)
CONTROL_CHARS_REMOVED: Set[str] = (
    {chr(c) for c in range(0x00, 0x09)}
    | {chr(0x0B), chr(0x0C)}
    | {chr(c) for c in range(0x0E, 0x20)}
    | {chr(0x7F)}
)

#: รวมทั้งหมด: อักขระที่ "มองไม่เห็น" ทั้งหมด
INVISIBLE_CHARS: Set[str] = ZERO_WIDTH_CHARS | BIDI_CONTROL_CHARS | CONTROL_CHARS_REMOVED



# ---------------------------------------------------------------------------
# Homoglyph: แผนที่อักขระที่ "ดูเหมือน" อักษรละติน
# ใช้สำหรับ **เทียบเทียบโดเมน** เท่านั้น — ไม่แก้ไขข้อความต้นฉบับ
# ---------------------------------------------------------------------------
#: แผนที่อักขระ Cyrillic / Greek -> ตัวอักษรละตินที่ "หน้าตาเหมือนกัน"
CONFUSABLE_MAP: dict[str, str] = {
    # Cyrillic (U+0400..U+04FF)
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i",
    "\u0457": "j", "\u0458": "k", "\u0433": "r", "\u0434": "d",
    "\u0437": "z", "\u0438": "i", "\u0439": "j", "\u043a": "k",
    "\u043b": "l", "\u043c": "m", "\u043d": "h", "\u0442": "t",
    "\u0444": "f", "\u0446": "u", "\u0448": "w", "\u0449": "q",
    "\u044a": "b", "\u044b": "n", "\u044c": "m", "\u044e": "io",
    "\u044f": "ya", "\u0450": "e", "\u0451": "yo", "\u0453": "g",
    "\u0454": "kh", "\u0455": "ts", "\u0456": "i", "\u0457": "j",
    "\u0458": "k", "\u0459": "kh", "\u045a": "kh", "\u045b": "ch",
    "\u045c": "ch", "\u045d": "sh", "\u045e": "sh", "\u045f": "sch",
    # Greek (lookalikes used in homograph attacks)
    "\u03b1": "a", "\u03b2": "b", "\u03b5": "e", "\u03b9": "i",
    "\u03ba": "k", "\u03bd": "v", "\u03bf": "o", "\u03c1": "p",
    "\u03c4": "t", "\u03c5": "u", "\u03c7": "x", "\u03bc": "u",
    # Full-width Latin -> ASCII (NFKC จัดการเอง แต่เก็บไว้ใช้ standalone)
    "\uff41": "a", "\uff45": "e", "\uff4f": "o", "\uff50": "p",
    "\uff52": "r", "\uff53": "s", "\uff57": "x", "\uff49": "i",
    "\uff4a": "j", "\uff4b": "k", "\uff4c": "l", "\uff4d": "m",
    # Armenian / Cherokee lookalikes
    "\u0570": "h", "\u0575": "o", "\u0578": "n", "\u13a0": "a",
    "\u13a1": "d", "\u13aa": "g", "\u13d3": "o", "\u13d7": "p",
    "\u13d9": "t", "\u13dc": "w", "\u13e0": "z",
}


def _is_combining(char: str) -> bool:
    """True ถ้าอักขระเป็น combining mark (category Mn / Mc / Me)."""
    return unicodedata.category(char) in ("Mn", "Mc", "Me")


def strip_invisible(text: str) -> str:
    """ตัดอักขระล่องหน / ควบคุมทั้งหมดออก (zero-width, bidi, control).

    Args:
        text: ข้อความดิบจากผู้ใช้

    Returns:
        ข้อความที่ตัดอักขระล่องหนออกแล้ว (ยังไม่ normalize)
    """
    if not text:
        return ""
    return "".join(ch for ch in text if ch not in INVISIBLE_CHARS)


def limit_combining_marks(text: str, max_marks: Optional[int] = None) -> str:
    """จำกัดจำนวนชั้นของ combining marks ต่ออักษรฐาน (กัน Zalgo).

    ตัวอักษรไทย/ละตินที่มีสระ/วรรณยุกต์มาตามปกติจะมี combining mark
    1-3 ตัว ซึ่งยังอยู่ในเพดาน เมื่อเกินจึงถือว่าเป็นการซ้อนทับโดยเจตนา

    Args:
        text: ข้อความ (ควรผ่าน :func:`strip_invisible` มาแล้ว)
        max_marks: จำนวนชั้นสูงสุด (default จาก config)

    Returns:
        ข้อความที่จำกัดจำนวน combining marks แล้ว
    """
    if max_marks is None:
        max_marks = MAX_COMBINING_MARKS
    if not text or max_marks < 0:
        return text or ""

    out: List[str] = []
    marks_in_run = 0
    for ch in text:
        if _is_combining(ch):
            if marks_in_run >= max_marks:
                continue  # ตัดชั้นเกินทิ้ง
            marks_in_run += 1
        else:
            marks_in_run = 0
        out.append(ch)
    return "".join(out)


def normalize_text(text: str, max_marks: Optional[int] = None) -> str:
    """ทำความสะอาดข้อความผู้ใช้แบบครบวงจร (ขั้นตอนหลักที่ควรเรียกใช้).

    ลำดับ: strip invisible -> NFKC -> limit combining marks -> strip invisible
    อีกรอบ (NFKC อาจคืนอักขระ format บางตัวกลับมา)

    Args:
        text: ข้อความดิบจากผู้ใช้
        max_marks: จำนวนชั้น combining marks สูงสุด

    Returns:
        ข้อความที่ปลอดภัยแล้ว
    """
    if not text:
        return ""
    cleaned = strip_invisible(text)
    try:
        cleaned = unicodedata.normalize("NFKC", cleaned)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        pass
    cleaned = limit_combining_marks(cleaned, max_marks)
    cleaned = strip_invisible(cleaned)
    return cleaned


def normalize_domain(host: str) -> str:
    """ปรับโดเมนให้เป็นรูปแบบเดียวกันเพื่อเปรียบเทียบ (confusable-folded).

    ใช้สำหรับ **การตรวจ** เท่านั้น (ไม่แก้ไข URL จริงที่ยิง) — เช่น เทียบ
    disсord.gg (Cyrillic c) กับ discord.gg

    Args:
        host: hostname ดิบ

    Returns:
        hostname ที่ fold อักขระ confusable แล้ว (ตัวพิมพ์เล็ก)
    """
    if not host:
        return ""
    folded = strip_invisible(host).lower()
    folded = "".join(CONFUSABLE_MAP.get(ch, ch) for ch in folded)
    try:
        folded = unicodedata.normalize("NFKC", folded)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        pass
    folded = "".join(CONFUSABLE_MAP.get(ch, ch) for ch in folded)
    return folded


def hostname_variants(host: str) -> Set[str]:
    """คืนชุดรูปแบบโดเมนที่เป็นไปได้สำหรับการตรวจเทียบ.

    รวม: ตัวดิบ, ตัวเล็ก, ตัว fold แล้ว, และตัวที่ตัด zero-width ออกแล้ว
    เพื่อให้การจับคู่โดเมนในรายการบล็อกไม่ถูกหลบด้วยอักขระล่องหน/โฮโมกลิฟ

    Args:
        host: hostname ดิบ

    Returns:
        set ของ hostname ที่เป็นไปได้
    """
    if not host:
        return set()
    variants: Set[str] = set()
    raw = host.lower()
    variants.add(raw)
    stripped = strip_invisible(host).lower()
    variants.add(stripped)
    variants.add(normalize_domain(host))
    try:
        variants.add(unicodedata.normalize("NFKC", stripped))
    except (TypeError, ValueError):  # pragma: no cover - defensive
        pass
    variants.discard("")
    return variants


def strip_all_combining_marks(text: str) -> str:
    """ตัด combining marks ออกทั้งหมด (ไม่ใช่แค่จำกัดจำนวนชั้น).

    ใช้เฉพาะกับ **Duplicate Hash** ของ Anti-Flood — เพราะข้อความที่
    ต่างกันแค่ "สระ/วรรณยุกต์" ถือว่าเป็นข้อความเดียวกันเชิงความหมาย
    ผู้ใช้จึงไม่สามารถหลบ FLOOD_MAX_DUPLICATES ด้วยการแก้ทีละอักขระ

    Args:
        text: ข้อความ

    Returns:
        ข้อความที่ไม่มี combining marks
    """
    if not text:
        return ""
    return "".join(ch for ch in text if not _is_combining(ch))


def normalized_hash_key(content: str) -> str:
    """คีย์สำหรับ Anti-Flood Duplicate Hash ที่แข็งแรงต่อการหลบด้วยอักขระล่องหน.

    ข้อความที่แทรก zero-width หรือซ้อนวรรณยุกต์ (Zalgo) ต้องได้คีย์เดียวกับ
    ข้อความปกติ ไม่เช่นนั้นผู้ใช้สามารถส่งข้อความซ้ำโดยแทรกอักขระ
    เพื่อหลบ FLOOD_MAX_DUPLICATES

    ลำดับ: strip invisible -> NFKC -> ตัด combining marks ทั้งหมด ->
    รวม whitespace -> casefold

    Args:
        content: เนื้อหาข้อความ

    Returns:
        คีย์ที่ normalize แล้ว
    """
    normalized = normalize_text(content or "")
    normalized = strip_all_combining_marks(normalized)
    normalized = " ".join(normalized.split())
    return normalized.casefold()


def contains_invisible_or_zalgo(text: str, max_marks: Optional[int] = None) -> bool:
    """ตรวจว่าข้อความมีอักขระล่องหน / Zalgo ปนอยู่หรือไม่.

    ใช้เป็น "สัญญาณต้องระวัง" — เช่น ให้ d1 บังคับ defer

    Args:
        text: ข้อความดิบ
        max_marks: จำนวนชั้น combining marks ที่ถือว่าปกติ

    Returns:
        True ถ้าพบอักขระล่องหน หรือ combining marks ซ้อนเกินเพดาน
    """
    if not text:
        return False
    if any(ch in INVISIBLE_CHARS for ch in text):
        return True
    if max_marks is None:
        max_marks = MAX_COMBINING_MARKS
    run = 0
    for ch in text:
        if _is_combining(ch):
            run += 1
            if run > max_marks:
                return True
        else:
            run = 0
    return False


__all__ = [
    "BIDI_CONTROL_CHARS",
    "CONFUSABLE_MAP",
    "CONTROL_CHARS_REMOVED",
    "INVISIBLE_CHARS",
    "MAX_COMBINING_MARKS",
    "ZERO_WIDTH_CHARS",
    "contains_invisible_or_zalgo",
    "hostname_variants",
    "limit_combining_marks",
    "normalize_domain",
    "normalize_text",
    "normalized_hash_key",
    "strip_all_combining_marks",
    "strip_invisible",
]
