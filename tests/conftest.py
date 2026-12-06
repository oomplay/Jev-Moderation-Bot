"""Pytest configuration for test discovery."""
import sys
from pathlib import Path

import pytest

# Add project root to sys.path so tests can import config, media_utils, moderator, etc.
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def _clear_module_state() -> None:
    """Clear module-level mutable state so tests cannot leak into each other.

    These are process-global caches in `moderator` and `media_utils` that would
    otherwise persist across test cases and cause order-dependent failures
    (e.g. a message ID already present in `_PUNISHED_MESSAGE_LRU` makes a
    later test skip moderation entirely).
    """
    import media_utils
    import moderator

    # --- media_utils caches ---
    media_utils._video_cache.clear()
    media_utils._nsfw_cache.clear()
    media_utils._ocr_cache.clear()

    # --- moderator caches / dedup state ---
    moderator._PUNISHED_MESSAGE_LRU.clear()
    moderator._GUILD_INVITES_TTL_CACHE.clear()
    moderator._FLOOD_ALREADY_CHECKED.clear()
    moderator._FLOOD_USER_TIMESTAMPS.clear()
    moderator._FLOOD_USER_CONTENT.clear()
    moderator._FLOOD_BURST_LAST_OFFENSE.clear()
    moderator._message_locks.clear()

    # --- Phase 8.2: D1 concurrency semaphore + sliding-window RPM deque ---
    # ต้องรีเซ็ตทุกเทสต์ ไม่งั้นสล็อต/โควตา RPM ของเทสต์ก่อนหน้าจะค้าง
    # และทำให้เทสต์ถัดไปชนเพดานโดยไม่ตั้งใจ
    _reset_d1_guard_state()


def _reset_d1_guard_state() -> None:
    """รีเซ็ตสถานะ Semaphore + RPM deque ของ D1 gatekeeper (Phase 8.2)"""
    try:
        import d1_gatekeeper
    except Exception:  # pragma: no cover - module import guard
        return

    # ตัว guard กลางของทั้ง process
    d1_gatekeeper.reset_shared_guard()

    # instance กลางของ get_gatekeeper() (ถ้าถูกสร้างไว้แล้ว)
    shared = getattr(d1_gatekeeper, "_gatekeeper", None)
    if shared is not None:
        try:
            shared.reset_guard()
        except Exception:  # pragma: no cover - defensive
            pass


@pytest.fixture(autouse=True)
def cleanup_all_caches():
    """Clear module-level caches before and after every test.

    Guarantees test isolation regardless of execution order or whether a test
    fails part-way through (the post-yield cleanup still runs).
    """
    _clear_module_state()
    yield
    _clear_module_state()


@pytest.fixture(autouse=True)
def disable_d1_prefilter_in_tests():
    """Disable the Phase 8 System-1 Pre-Gatekeeper during the test suite.

    The D1 gate calls a live Hugging Face Space (d1-Omni-2B). Without this,
    every test that reaches the LLM path would make a real network request —
    making the suite slow, flaky, and dependent on an external service.

    Tests that exercise the D1 gate explicitly (tests/test_d1_gatekeeper.py)
    construct their own D1Gatekeeper with a mock transport, so they are
    unaffected by this default.
    """
    import config

    original = config.D1_PREFILTER_ENABLED
    config.D1_PREFILTER_ENABLED = False
    yield
    config.D1_PREFILTER_ENABLED = original

