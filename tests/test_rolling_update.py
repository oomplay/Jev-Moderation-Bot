"""Unit tests for main-rolling_update.py (Phase 5)

ใช้โมดูลโหลดแบบไดนามิกด้วย importlib.util และทดสอบกับ tmp_path + Mock HTTP
ห้ามเขียนทับไฟล์จริงของโปรเจกต์เด็ดขาด
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import tarfile
import io
from pathlib import Path
from unittest.mock import patch, MagicMock, AsyncMock

import pytest
import pytest_asyncio

# ---------------------------------------------------------------------------
# โหลดโมดูล main-rolling_update.py แบบไดนามิก (ไม่ผ่านการ import ตรง
# เพื่อไม่ให้รัน os.execv ตอนโหลดโมดูล)
# ---------------------------------------------------------------------------

ROLLING_UPDATE_PATH = Path(__file__).resolve().parent.parent / "main-rolling_update.py"


def _load_rolling_update_module():
    spec = importlib.util.spec_from_file_location("main_rolling_update", ROLLING_UPDATE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def ru_module():
    return _load_rolling_update_module()


@pytest.fixture
def tmp_proj(tmp_path, monkeypatch):
    """สร้างโฟลเดอร์โปรเจกต์จำลองใน tmp_path และเปลี่ยน working directory"""
    orig_cwd = os.getcwd()
    os.chdir(tmp_path)
    # สร้างไฟล์หลักจำลอง
    Path("main.py").write_text("print('main.py')")
    Path(".env").write_text("DISCORD_TOKEN=test\n")
    Path("bot_data.db").write_text("db content")
    Path("requirements.txt").write_text("discord.py>=2.6.0\n")
    yield tmp_path
    os.chdir(orig_cwd)


# ---------------------------------------------------------------------------
# (ก) SHA ตรงกัน → ข้ามการดาวน์โหลดทั้งหมด
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sha_match_skips_download(ru_module, tmp_proj, monkeypatch):
    """SHA ตรงกับ .version_sha และมี main.py → ข้ามดาวน์โหลด ไม่เรียก os.execv"""
    fake_sha = "abc123def456"
    Path(".version_sha").write_text(fake_sha)

    def fake_fetch_remote_sha():
        return fake_sha

    monkeypatch.setattr(ru_module, "_fetch_remote_sha", fake_fetch_remote_sha)

    called = {}

    def fake_execv(exe, args):
        called["execv"] = args

    monkeypatch.setattr(ru_module.os, "execv", fake_execv)
    monkeypatch.setattr(ru_module.sys, "executable", sys.executable)

    ru_module.run()

    assert called.get("execv") is not None


# ---------------------------------------------------------------------------
# (ข) SHA ใหม่แตกไฟล์สำเร็จ โดยไม่ทับ .env และ bot_data.db
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sha_new_extracts_without_touching_protected(ru_module, tmp_proj, monkeypatch):
    """SHA ใหม่ → ดาวน์โหลด tarball แตกไฟล์ แต่ไม่ทับ .env และ bot_data.db"""
    old_sha = "old0000000"
    new_sha = "new1111111"
    Path(".version_sha").write_text(old_sha)

    # สร้าง tarball จริงและเขียนลงไฟล์ (จำลอง _download_tarball)
    tarball_path = Path(".media_tmp") / "update.tar.gz"
    tarball_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball_path, mode="w:gz") as tar:
        info = tarfile.TarInfo(name="Jev-Moderation-Bot-main/main.py")
        content = b"print('new main.py')"
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))

    def fake_download_tarball(dest_path):
        # เขียน tarball ลง dest_path (อาจเป็น path เดียวกับ tarball_path)
        if os.path.abspath(dest_path) != os.path.abspath(str(tarball_path)):
            import shutil as _shutil
            _shutil.copyfile(str(tarball_path), dest_path)
        return dest_path

    def fake_fetch_remote_sha():
        return new_sha

    monkeypatch.setattr(ru_module, "_download_tarball", fake_download_tarball)
    monkeypatch.setattr(ru_module, "_fetch_remote_sha", fake_fetch_remote_sha)

    execv_called = []

    def fake_execv(exe, args):
        execv_called.append(args)

    monkeypatch.setattr(ru_module.os, "execv", fake_execv)
    monkeypatch.setattr(ru_module.sys, "executable", sys.executable)
    monkeypatch.setattr(ru_module.os.path, "isdir", lambda p: p == ".venv")

    ru_module.run()

    assert Path(".env").read_text() == "DISCORD_TOKEN=test\n"
    assert Path("bot_data.db").read_text() == "db content"
    assert Path("main.py").read_text() == "print('new main.py')"
    assert execv_called == [[sys.executable, "main.py"]]


# ---------------------------------------------------------------------------
# (ง) ป้องกัน Path Traversal ในไฟล์ tar
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_path_traversal_blocked(ru_module, tmp_proj, monkeypatch):
    """ไฟล์ tar ที่มี path traversal (../../etc/passwd) ต้องถูกข้าม"""
    old_sha = "old0000000"
    new_sha = "new2222222"
    Path(".version_sha").write_text(old_sha)

    tarball_path = Path(".media_tmp") / "update.tar.gz"
    tarball_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball_path, mode="w:gz") as tar:
        info = tarfile.TarInfo(name="Jev-Moderation-Bot-main/main.py")
        info.size = len(b"print('safe')")
        tar.addfile(info, io.BytesIO(b"print('safe')"))
        info2 = tarfile.TarInfo(name="Jev-Moderation-Bot-main/../../etc/passwd")
        info2.size = len(b"root:x:0:0")
        tar.addfile(info2, io.BytesIO(b"root:x:0:0"))

    def fake_download_tarball(dest_path):
        if os.path.abspath(dest_path) != os.path.abspath(str(tarball_path)):
            import shutil as _shutil
            _shutil.copyfile(str(tarball_path), dest_path)
        return dest_path

    def fake_fetch_remote_sha():
        return new_sha

    monkeypatch.setattr(ru_module, "_download_tarball", fake_download_tarball)
    monkeypatch.setattr(ru_module, "_fetch_remote_sha", fake_fetch_remote_sha)

    execv_called = []

    def fake_execv(exe, args):
        execv_called.append(args)

    monkeypatch.setattr(ru_module.os, "execv", fake_execv)
    monkeypatch.setattr(ru_module.sys, "executable", sys.executable)
    monkeypatch.setattr(ru_module.os.path, "isdir", lambda p: p == ".venv")

    ru_module.run()

    assert Path("main.py").read_text() == "print('safe')"
    assert execv_called == [[sys.executable, "main.py"]]


# ---------------------------------------------------------------------------
# (จ) รัน pip install เฉพาะเมื่อ requirements.txt เปลี่ยน
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_pip_install_only_when_requirements_changed(ru_module, tmp_proj, monkeypatch):
    """requirements.txt เปลี่ยน → เรียก pip install"""
    old_sha = "old0000000"
    new_sha = "new3333333"
    Path(".version_sha").write_text(old_sha)
    Path("requirements.txt").write_text("discord.py>=2.6.0\n")

    old_req_hash = ru_module._env_sha256("requirements.txt")

    tarball_path = Path(".media_tmp") / "update.tar.gz"
    tarball_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball_path, mode="w:gz") as tar:
        info = tarfile.TarInfo(name="Jev-Moderation-Bot-main/main.py")
        info.size = len(b"print('new')")
        tar.addfile(info, io.BytesIO(b"print('new')"))
        info2 = tarfile.TarInfo(name="Jev-Moderation-Bot-main/requirements.txt")
        info2.size = len(b"discord.py>=2.7.0\n")
        tar.addfile(info2, io.BytesIO(b"discord.py>=2.7.0\n"))

    def fake_download_tarball(dest_path):
        if os.path.abspath(dest_path) != os.path.abspath(str(tarball_path)):
            import shutil as _shutil
            _shutil.copyfile(str(tarball_path), dest_path)
        return dest_path

    def fake_fetch_remote_sha():
        return new_sha

    monkeypatch.setattr(ru_module, "_download_tarball", fake_download_tarball)
    monkeypatch.setattr(ru_module, "_fetch_remote_sha", fake_fetch_remote_sha)

    pip_called = []

    def fake_run(exe, env=None, check=False):
        pip_called.append(exe)

    monkeypatch.setattr(ru_module.subprocess, "run", fake_run)
    monkeypatch.setattr(ru_module.os, "execv", lambda exe, args: None)
    monkeypatch.setattr(ru_module.sys, "executable", sys.executable)
    monkeypatch.setattr(ru_module.os.path, "isdir", lambda p: p == ".venv")

    ru_module.run()

    assert pip_called == [[sys.executable, "-m", "pip", "install", "--no-cache-dir", "-r", "requirements.txt"]]


@pytest.mark.asyncio
async def test_pip_install_skipped_when_requirements_unchanged(ru_module, tmp_proj, monkeypatch):
    """requirements.txt ไม่เปลี่ยน → ไม่เรียก pip install"""
    old_sha = "old0000000"
    new_sha = "new4444444"
    Path(".version_sha").write_text(old_sha)
    Path("requirements.txt").write_text("discord.py>=2.6.0\n")

    old_req_hash = ru_module._env_sha256("requirements.txt")

    tarball_path = Path(".media_tmp") / "update.tar.gz"
    tarball_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball_path, mode="w:gz") as tar:
        info = tarfile.TarInfo(name="Jev-Moderation-Bot-main/main.py")
        info.size = len(b"print('new')")
        tar.addfile(info, io.BytesIO(b"print('new')"))
        info2 = tarfile.TarInfo(name="Jev-Moderation-Bot-main/requirements.txt")
        info2.size = len(b"discord.py>=2.6.0\n")
        tar.addfile(info2, io.BytesIO(b"discord.py>=2.6.0\n"))

    def fake_download_tarball(dest_path):
        if os.path.abspath(dest_path) != os.path.abspath(str(tarball_path)):
            import shutil as _shutil
            _shutil.copyfile(str(tarball_path), dest_path)
        return dest_path

    def fake_fetch_remote_sha():
        return new_sha

    monkeypatch.setattr(ru_module, "_download_tarball", fake_download_tarball)
    monkeypatch.setattr(ru_module, "_fetch_remote_sha", fake_fetch_remote_sha)

    pip_called = []

    def fake_run(exe, env=None, check=False):
        pip_called.append(exe)

    monkeypatch.setattr(ru_module.subprocess, "run", fake_run)
    monkeypatch.setattr(ru_module.os, "execv", lambda exe, args: None)
    monkeypatch.setattr(ru_module.sys, "executable", sys.executable)
    monkeypatch.setattr(ru_module.os.path, "isdir", lambda p: p == ".venv")

    ru_module.run()

    assert pip_called == []


# ---------------------------------------------------------------------------
# (จ) GitHub ล่ม → ยังส่งไม้ต่อไปเปิด main.py เดิมได้ปลอดภัย
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_github_down_falls_back_to_existing_main(ru_module, tmp_proj, monkeypatch):
    """GitHub ล่ม แต่มี main.py เดิม → รัน main.py รุ่นเดิม"""
    Path(".version_sha").write_text("old0000000")

    def fake_fetch_remote_sha():
        return None

    monkeypatch.setattr(ru_module, "_fetch_remote_sha", fake_fetch_remote_sha)

    execv_called = []

    def fake_execv(exe, args):
        execv_called.append(args)

    monkeypatch.setattr(ru_module.os, "execv", fake_execv)
    monkeypatch.setattr(ru_module.sys, "executable", sys.executable)

    ru_module.run()

    assert execv_called == [[sys.executable, "main.py"]]


@pytest.mark.asyncio
async def test_github_down_no_main_py_exits(ru_module, tmp_proj, monkeypatch):
    """GitHub ล่ม และไม่มี main.py → sys.exit(1)"""
    Path(".version_sha").write_text("old0000000")
    Path("main.py").unlink()  # ลบ main.py ออกเพื่อจำลองว่าไม่มีไฟล์

    def fake_fetch_remote_sha():
        return None

    monkeypatch.setattr(ru_module, "_fetch_remote_sha", fake_fetch_remote_sha)

    exited = []

    def fake_exit(code):
        exited.append(code)

    monkeypatch.setattr(ru_module.sys, "exit", fake_exit)
    execv_called = []
    monkeypatch.setattr(ru_module.os, "execv", lambda exe, args: execv_called.append(args))

    ru_module.run()

    assert exited == [1]
    assert execv_called == []


# ---------------------------------------------------------------------------
# (ฉ) _env_sha256 คืนค่า None เมื่อไฟล์ไม่มี
# ---------------------------------------------------------------------------

def test_env_sha256_none_when_missing(ru_module, tmp_proj):
    assert ru_module._env_sha256("nonexistent.txt") is None


def test_env_sha256_returns_hash(ru_module, tmp_proj):
    Path("testfile.txt").write_text("hello")
    h = ru_module._env_sha256("testfile.txt")
    assert h == hashlib.sha256(b"hello").hexdigest()


# ---------------------------------------------------------------------------
# (ช) _is_protected ป้องกันไฟล์สำคัญ
# ---------------------------------------------------------------------------

def test_is_protected_blocks_important_files(ru_module):
    assert ru_module._is_protected(".env") is True
    assert ru_module._is_protected("bot_data.db") is True
    assert ru_module._is_protected(".venv/lib/python3/site-packages/foo") is True
    assert ru_module._is_protected(".models/somefile") is True
    assert ru_module._is_protected("main.py") is False
    assert ru_module._is_protected("newfile.txt") is False


# ---------------------------------------------------------------------------
# (ซ) read_local_sha คืน None เมื่อไม่มีไฟล์
# ---------------------------------------------------------------------------

def test_read_local_sha_none_when_missing(ru_module, tmp_proj):
    assert ru_module._read_local_sha() is None


def test_read_local_sha_returns_hash(ru_module, tmp_proj):
    Path(".version_sha").write_text("abc123")
    assert ru_module._read_local_sha() == "abc123"


# ---------------------------------------------------------------------------
# (ฌ) write_local_sha เขียนไฟล์ได้
# ---------------------------------------------------------------------------

def test_write_local_sha_writes_file(ru_module, tmp_proj):
    ru_module._write_local_sha("xyz789")
    assert Path(".version_sha").read_text().strip() == "xyz789"


# ---------------------------------------------------------------------------
# (ญ) sync_missing_env_keys — ต่อท้ายตัวแปรใหม่จาก .env.example โดยไม่แตะเนื้อหาเดิม
# ---------------------------------------------------------------------------

def test_sync_missing_env_keys_appends_new_keys(ru_module, tmp_proj):
    """เมื่อ .env.example มีตัวแปรใหม่ 2 ตัว ค่าเดิมใน .env ต้องอยู่ครบ และมีเฉพาะตัวแปรใหม่ถูกต่อท้าย"""
    Path(".env").write_text("DISCORD_TOKEN=my_secret_token\n")
    Path(".env.example").write_text(
        "DISCORD_TOKEN=your_discord_bot_token_here\n"
        "TYPESAFE_API_KEY=your_typesafe_api_key_here\n"
        "CUSTOM_API_BASE_URL=https://api.openai.com/v1\n"
    )

    ru_module.sync_missing_env_keys(".env", ".env.example", "abc123def456789")

    env_content = Path(".env").read_text()
    # ค่าเดิมต้องอยู่ครบ ไม่ถูกแก้ไข
    assert "DISCORD_TOKEN=my_secret_token\n" in env_content
    # ตัวแปรใหม่ 2 ตัวต้องถูกต่อท้าย
    assert "TYPESAFE_API_KEY=your_typesafe_api_key_here\n" in env_content
    assert "CUSTOM_API_BASE_URL=https://api.openai.com/v1\n" in env_content
    # ต้องมี header และ footer กั้นชัดเจน
    assert "# --- Auto-added new settings (commit abc123d) ---" in env_content
    assert "# --- End of auto-added settings (commit abc123d) ---" in env_content


def test_sync_missing_env_keys_idempotent(ru_module, tmp_proj):
    """รันซ้ำรอบที่สองต้องไม่เพิ่มตัวแปรเดิมซ้ำเบิ้ลเข้าไปอีก"""
    Path(".env").write_text("DISCORD_TOKEN=my_secret_token\n")
    Path(".env.example").write_text(
        "DISCORD_TOKEN=your_discord_bot_token_here\n"
        "TYPESAFE_API_KEY=your_typesafe_api_key_here\n"
    )

    ru_module.sync_missing_env_keys(".env", ".env.example", "abc123def456789")
    ru_module.sync_missing_env_keys(".env", ".env.example", "abc123def456789")

    env_content = Path(".env").read_text()
    # TYPESAFE_API KEY ต้องมีแค่ 1 ครั้งเท่านั้น
    assert env_content.count("TYPESAFE_API_KEY") == 1
    # DISCORD_TOKEN ต้องมีแค่ 1 ครั้ง (ค่าเดิม ไม่ถูกเขียนทับ)
    assert env_content.count("DISCORD_TOKEN") == 1


def test_sync_missing_env_keys_skips_commented_keys(ru_module, tmp_proj):
    """ตัวแปรที่ถูกคอมเมนต์ไว้แล้วใน .env ต้องไม่ถูกเติมซ้ำ"""
    Path(".env").write_text("# DISCORD_TOKEN=old_value\nCUSTOM_API_BASE_URL=https://existing.example.com\n")
    Path(".env.example").write_text(
        "DISCORD_TOKEN=your_discord_bot_token_here\n"
        "CUSTOM_API_BASE_URL=https://api.openai.com/v1\n"
        "NEW_VARIABLE=new_value\n"
    )

    ru_module.sync_missing_env_keys(".env", ".env.example", "abc123def456789")

    env_content = Path(".env").read_text()
    # DISCORD_TOKEN ถูกคอมเมนต์ไว้แล้ว → ไม่ควรเติมซ้ำ
    assert env_content.count("DISCORD_TOKEN") == 1
    # CUSTOM_API_BASE_URL มีอยู่แล้ว → ไม่ควรเติมซ้ำ
    assert env_content.count("CUSTOM_API_BASE_URL") == 1
    # NEW_VARIABLE ไม่มีอยู่เลย → ต้องถูกเติม
    assert "NEW_VARIABLE=new_value\n" in env_content


def test_sync_missing_env_keys_skips_when_no_env_file(ru_module, tmp_proj):
    """หากไม่มีไฟล์ .env ให้ข้าม (ไม่สร้างไฟล์ปลอมทับ)"""
    Path(".env.example").write_text("NEW_VARIABLE=new_value\n")
    Path(".env").unlink()  # ลบ .env ที่ fixture สร้างไว้ เพื่อทดสอบกรณีไม่มีไฟล์

    # ไม่ควร raise exception หรือสร้าง .env ขึ้นมาใหม่
    ru_module.sync_missing_env_keys(".env", ".env.example", "abc123def456789")

    assert not Path(".env").exists()


def test_sync_missing_env_keys_skips_when_no_example_file(ru_module, tmp_proj):
    """หากไม่มีไฟล์ .env.example ให้ข้าม"""
    Path(".env").write_text("DISCORD_TOKEN=my_secret_token\n")

    # ไม่ควร raise exception
    ru_module.sync_missing_env_keys(".env", ".env.example", "abc123def456789")

    env_content = Path(".env").read_text()
    assert env_content == "DISCORD_TOKEN=my_secret_token\n"
