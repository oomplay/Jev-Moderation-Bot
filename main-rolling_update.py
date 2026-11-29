#!/usr/bin/env python3
"""
Jev Moderation Bot — Rolling Update Launcher (Phase 5)

ไฟล์เริ่มต้นสำหรับเซิร์ฟเวอร์ Pterodactyl จะดึงอัปเดตล่าสุดจาก GitHub
อัตโนมัติก่อนส่งไม้ต่อไปรัน main.py โดยใช้เฉพาะ Python Standard Library
(100%) เพื่อให้ทำงานได้แม้ในโฟลเดอร์เปล่าที่มีแค่ไฟล์นี้กับ .env

ไม่อิมพอร์ต config.py หรือไลบรารีภายนอกเด็ดขาด
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError


# ---------------------------------------------------------------------------
# ค่าเริ่มต้นจาก os.environ (อ่านจาก .env ผ่าน os.environ เท่านั้น)
# ---------------------------------------------------------------------------
AUTO_UPDATE_REPO = os.environ.get("AUTO_UPDATE_REPO", "oomplay/Jev-Moderation-Bot")
AUTO_UPDATE_BRANCH = os.environ.get("AUTO_UPDATE_BRANCH", "main")
UPDATE_CHECK_TIMEOUT = 5  # วินาทีสำหรับเช็ก SHA ด่วน

# ไดเรกทอรีพักไฟล์ชั่วคราว (ภายในโปรเจกต์ ไม่แตะ /tmp ของ Container)
MEDIA_TMP_DIR = os.environ.get("MEDIA_TMP_DIR", ".media_tmp")
PIP_TMP_DIR = ".pip-tmp"
VERSION_SHA_FILE = ".version_sha"

# ไฟล์/โฟลเดอร์ที่ห้ามแตะหรือเขียนทับเด็ดขาด (ข้อมูลสำคัญของบอท)
PROTECTED_PATHS = {
    ".env",
    ".env.example",
    "bot_data.db",
    "bot_data.db-journal",
    "bot_data.db-wal",
    "bot_data.db-shm",
    ".models/",
    ".media_tmp/",
    ".pip-tmp/",
    ".venv/",
    ".git/",
}


def _is_protected(rel_path: str) -> bool:
    """ตรวจสอบว่า relative path เป็นไฟล์/โฟลเดอร์ที่ได้รับการคุ้มครองหรือไม่."""
    norm = rel_path.replace("\\", "/").lstrip("/")
    if norm in PROTECTED_PATHS:
        return True
    for prefix in (".models/", ".media_tmp/", ".pip-tmp/", ".venv/", ".git/"):
        if norm.startswith(prefix) or norm == prefix.rstrip("/"):
            return True
    return False


def _env_sha256(file_path: str) -> str | None:
    """คำนวณ SHA-256 ของไฟล์สำหรับใช้เปรียบเทียบ requirements.txt"""
    try:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except (OSError, IOError):
        return None


def _read_local_sha() -> str | None:
    """อ่าน SHA ที่บันทึกไว้ในไฟล์ .version_sha"""
    try:
        with open(VERSION_SHA_FILE, "r", encoding="utf-8") as f:
            return f.read().strip()
    except (OSError, IOError):
        return None


def _write_local_sha(sha: str) -> None:
    """บันทึก SHA ล่าสุดลงไฟล์ .version_sha"""
    try:
        with open(VERSION_SHA_FILE, "w", encoding="utf-8") as f:
            f.write(sha + "\n")
    except (OSError, IOError) as exc:
        print(f"[update] warning: cannot write {VERSION_SHA_FILE}: {exc}")


def _fetch_remote_sha() -> str | None:
    """
    ยิงเช็ก SHA ล่าสุดจาก GitHub API (timeout 5 วินาที)
    คืนค่า commit SHA หรือ None หากเครือข่ายล่ม/ติด Rate Limit
    """
    url = f"https://api.github.com/repos/{AUTO_UPDATE_REPO}/commits/{AUTO_UPDATE_BRANCH}"
    req = Request(url, headers={"User-Agent": "jev-moderation-bot-updater"})
    try:
        with urlopen(req, timeout=UPDATE_CHECK_TIMEOUT) as resp:
            import json

            data = json.loads(resp.read().decode("utf-8"))
            return data.get("sha")
    except (URLError, HTTPError, OSError, ImportError, ValueError, KeyError) as exc:
        print(f"[update] warning: cannot fetch remote SHA from GitHub: {exc}")
        return None


def _download_tarball(dest_path: str) -> str | None:
    """
    สตรีมดาวน์โหลด tarball จาก codeload.github.com ทีละ 64 KB
    เขียนลงไฟล์พักในโฟลเดอร์ .media_tmp (ห้ามเก็บทั้งก้อนใน RAM)
    คืนค่า path ของไฟล์ที่ดาวน์โหลดแล้ว (หรือ None ถ้าล้มเหลว)
    """
    url = f"https://codeload.github.com/{AUTO_UPDATE_REPO}/tar.gz/refs/heads/{AUTO_UPDATE_BRANCH}"
    req = Request(url, headers={"User-Agent": "jev-moderation-bot-updater"})
    try:
        os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
        with urlopen(req, timeout=30) as resp, open(dest_path, "wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
        return dest_path
    except (URLError, HTTPError, OSError) as exc:
        print(f"[update] warning: cannot download tarball: {exc}")
        return None


def _safe_extract_tar(tar_path: str, dest_dir: str) -> None:
    """
    แตกไฟล์ tarball จากไฟล์บนดิสก์ลง dest_dir
    พร้อมตรวจสอบ Path Traversal (Zip Slip)
    และข้ามไฟล์ที่อยู่ใน PROTECTED_PATHS ทั้งหมด
    """
    with tarfile.open(tar_path, mode="r:gz") as tar:
        for member in tar.getmembers():
            member_path = member.name
            # ลบ prefix ของโฟลเดอร์ราก (เช่น Jev-Moderation-Bot-main/) ออก
            parts = member_path.split("/", 1)
            if len(parts) > 1:
                member_path = "/".join(parts[1:])
            else:
                member_path = parts[0]

            # ข้ามไฟล์/โฟลเดอร์ที่ได้รับการคุ้มครองทั้งหมด
            if _is_protected(member_path):
                continue

            # ป้องกัน Path Traversal (Zip Slip) — ตรวจสอบ member.name โดยตรงก่อน join
            if member_path.startswith("..") or member_path.startswith("/"):
                print(f"[update] skip unsafe path traversal (absolute/parent ref): {member_path}")
                continue
            target_path = os.path.join(dest_dir, member_path)
            target_abs = os.path.abspath(target_path)
            dest_abs = os.path.abspath(dest_dir)
            # ใช้ os.path.commonpath เพื่อตรวจสอบว่า target อยู่ใน dest_dir จริงๆ
            try:
                common = os.path.commonpath([target_abs, dest_abs])
                if common != dest_abs:
                    print(f"[update] skip unsafe path traversal (outside dest): {member_path}")
                    continue
            except ValueError:
                # different drives on Windows, or other path errors
                print(f"[update] skip unsafe path traversal (path error): {member_path}")
                continue

            # สร้างโฟลเดอร์ถ้าเป็น directory
            if member.isdir():
                os.makedirs(target_path, exist_ok=True)
                continue

            # สกัดไฟล์ — สร้าง parent directory ก่อนเขียนไฟล์
            parent_dir = os.path.dirname(target_path)
            if parent_dir and parent_dir != ".":
                try:
                    os.makedirs(parent_dir, exist_ok=True)
                except FileExistsError:
                    pass
            try:
                f = tar.extractfile(member)
                if f is None:
                    continue
                with open(target_path, "wb") as out:
                    shutil.copyfileobj(f, out)
            except (OSError, IOError, tarfile.TarError) as exc:
                print(f"[update] warning: cannot extract {member_path}: {exc}")


def _run_pip_install() -> None:
    """รัน pip install requirements.txt โดยใช้ TMPDIR ชี้ไปที่ .pip-tmp"""
    env = os.environ.copy()
    env["TMPDIR"] = os.path.abspath(PIP_TMP_DIR)
    env["TEMP"] = os.path.abspath(PIP_TMP_DIR)
    env["TMP"] = os.path.abspath(PIP_TMP_DIR)

    try:
        try:
            os.makedirs(PIP_TMP_DIR, exist_ok=True)
        except FileExistsError:
            pass
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-cache-dir", "-r", "requirements.txt"],
            env=env,
            check=False,
        )
    except Exception as exc:
        print(f"[update] warning: pip install failed: {exc}")
    finally:
        # ล้างไฟล์ใน .pip-tmp
        try:
            if os.path.isdir(PIP_TMP_DIR):
                for entry in os.scandir(PIP_TMP_DIR):
                    if entry.is_file():
                        try:
                            os.unlink(entry.path)
                        except OSError:
                            pass
        except OSError:
            pass


def _cleanup_media_tmp() -> None:
    """ล้างไฟล์ใน .media_tmp (ยกเว้นโฟลเดอร์เอง)"""
    try:
        if os.path.isdir(MEDIA_TMP_DIR):
            for entry in os.scandir(MEDIA_TMP_DIR):
                if entry.is_file():
                    try:
                        os.unlink(entry.path)
                    except OSError:
                        pass
    except OSError:
        pass


def _env_file_exists() -> bool:
    """ตรวจสอบว่าไฟล์ .env มีอยู่จริงหรือไม่"""
    return os.path.isfile(".env")


def _parse_env_keys(content: str) -> set[str]:
    """
    แยก Key ทั้งหมดจากเนื้อหาไฟล์ .env (รวมบรรทัดที่คอมเมนต์ไว้แล้ว เช่น # KEY=value)
    เพื่อใช้ตรวจสอบว่า key ใดมีอยู่แล้ว จะได้ไม่เติมซ้ำกวนใจผู้ใช้
    """
    keys: set[str] = set()
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # ลบ # นำหน้าออกถ้ามี (รองรับบรรทัดคอมเมนต์เช่น # KEY=value)
        if stripped.startswith("#"):
            stripped = stripped[1:].strip()
        if "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key:
                keys.add(key)
    return keys


def sync_missing_env_keys(env_path: str, example_path: str, commit_sha: str) -> None:
    """
    ต่อท้ายไฟล์ .env ด้วยตัวแปรใหม่ที่มีอยู่ใน .env.example แต่ยังไม่มีใน .env
    โดยไม่แก้ไข ลบ หรือเรียงลำดับเนื้อหาเดิมใน .env แม้แต่ตัวอักษรเดียว

    - หากไม่มีไฟล์ .env → ข้าม (ไม่สร้างไฟล์ปลอมทับ)
    - หากไม่มีไฟล์ .env.example → ข้าม
    - นำเฉพาะบรรทัดตัวแปรที่ขาดหายไป ต่อท้ายสุดของไฟล์ .env เท่านั้น
    - คั่นด้วยส่วนหัว/ท้ายที่ระบุ commit sha อย่างชัดเจน
    - พิมพ์แจ้งใน Console ว่าเพิ่มตัวแปรใหม่ชื่ออะไรบ้าง
    """
    # หากไม่มีไฟล์ .env ให้ข้าม (ไม่สร้างไฟล์ปลอมทับ)
    if not os.path.isfile(env_path):
        return

    # หากไม่มีไฟล์ .env.example ให้ข้าม
    if not os.path.isfile(example_path):
        return

    # อ่านเนื้อหา .env เดิม
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            env_content = f.read()
    except (OSError, IOError) as exc:
        print(f"[update] warning: cannot read {env_path}: {exc}")
        return

    # รวบรวม Key ทั้งหมดที่มีอยู่แล้วใน .env (รวมบรรทัดที่คอมเมนต์ไว้)
    existing_keys = _parse_env_keys(env_content)

    # อ่าน .env.example เพื่อหา Key ใหม่
    try:
        with open(example_path, "r", encoding="utf-8") as f:
            example_content = f.read()
    except (OSError, IOError) as exc:
        print(f"[update] warning: cannot read {example_path}: {exc}")
        return

    # หา Key ใหม่ที่ยังไม่มีใน .env (รักษาลำดับจาก .env.example)
    new_keys: list[str] = []
    new_lines: list[str] = []
    for line in example_content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        check_line = stripped
        if check_line.startswith("#"):
            check_line = check_line[1:].strip()
        if "=" not in check_line:
            continue
        key = check_line.split("=", 1)[0].strip()
        if not key:
            continue
        if key not in existing_keys:
            new_keys.append(key)
            new_lines.append(line)

    if not new_keys:
        return

    # ต่อท้ายไฟล์ .env ด้วยตัวแปรใหม่เท่านั้น
    sha_short = commit_sha[:7] if commit_sha else "unknown"
    header = f"\n# --- Auto-added new settings (commit {sha_short}) ---\n"
    footer = f"# --- End of auto-added settings (commit {sha_short}) ---\n"

    try:
        with open(env_path, "a", encoding="utf-8") as f:
            f.write(header)
            for line in new_lines:
                f.write(line + "\n")
            f.write(footer)
    except (OSError, IOError) as exc:
        print(f"[update] warning: cannot append to {env_path}: {exc}")
        return

    print(f"[update] auto-added {len(new_keys)} new env key(s): {', '.join(new_keys)}")


def _main_py_exists() -> bool:
    """ตรวจสอบว่าไฟล์ main.py มีอยู่จริงหรือไม่"""
    return os.path.isfile("main.py")


def run() -> None:
    """จุดเริ่มต้นของ rolling update launcher"""

    tarball_path = os.path.join(MEDIA_TMP_DIR, "update.tar.gz")

    # ---- ขั้นตอนที่ 1: เช็ก SHA ด่วนจาก GitHub ----
    remote_sha = _fetch_remote_sha()
    local_sha = _read_local_sha()
    has_main_py = _main_py_exists()

    if remote_sha is not None and remote_sha == local_sha and has_main_py:
        print(f"[update] already up to date ({remote_sha[:7]}), launching main.py")
        os.execv(sys.executable, [sys.executable, "main.py"])
        return  # ไม่เคยถึงตรงนี้ (os.execv จะแทนที่โปรเซส)

    # ---- ขั้นตอนที่ 2: เกิด Network Error / GitHub ล่ม / ติด Rate Limit ----
    if remote_sha is None:
        if has_main_py:
            print(
                "[update] warning: cannot reach GitHub, falling back to existing main.py"
            )
            os.execv(sys.executable, [sys.executable, "main.py"])
            return
        else:
            print("[update] error: no main.py and cannot reach GitHub to download")
            sys.exit(1)
            return  # ป้องกันการรันต่อถ้า sys.exit ถูก mock ในทดสอบ

    # ---- ขั้นตอนที่ 3: มีเวอร์ชันใหม่ → สตรีมดาวน์โหลด tarball ลงไฟล์ ----
    print(f"[update] new version detected ({remote_sha[:7]}), streaming tarball to disk...")
    downloaded = _download_tarball(tarball_path)
    if downloaded is None:
        if has_main_py:
            print(
                "[update] warning: download failed, falling back to existing main.py"
            )
            os.execv(sys.executable, [sys.executable, "main.py"])
            return
        else:
            print("[update] error: no main.py and download failed")
            sys.exit(1)

    # ---- ขั้นตอนที่ 4: ตรวจสอบ requirements.txt ก่อนแตกไฟล์ ----
    old_req_hash = _env_sha256("requirements.txt")

    # ---- ขั้นตอนที่ 5: แตกไฟล์ลงดิสก์ (ปกป้องไฟล์สำคัญ) ----
    print("[update] extracting tarball to disk...")
    try:
        os.makedirs(MEDIA_TMP_DIR, exist_ok=True)
    except FileExistsError:
        pass
    _safe_extract_tar(tarball_path, ".")

    # ---- ขั้นตอนที่ 5.5: ซิงก์ตัวแปร .env ใหม่ที่ขาดหายไปจาก .env.example ----
    sync_missing_env_keys(".env", ".env.example", remote_sha)

    # ---- ขั้นตอนที่ 6: ตรวจสอบ requirements.txt เปลี่ยนหรือไม่ ----
    new_req_hash = _env_sha256("requirements.txt")
    if old_req_hash != new_req_hash or not os.path.isdir(".venv"):
        print("[update] requirements.txt changed or first install, running pip install...")
        try:
            os.makedirs(PIP_TMP_DIR, exist_ok=True)
        except FileExistsError:
            pass
        _run_pip_install()

    # ---- ขั้นตอนที่ 7: บันทึก SHA ลง .version_sha ----
    _write_local_sha(remote_sha)

    # ---- ขั้นตอนที่ 8: ทำความสะอาดไฟล์ชั่วคราว ----
    _cleanup_media_tmp()
    try:
        if os.path.isfile(tarball_path):
            os.unlink(tarball_path)
    except OSError:
        pass
    try:
        if os.path.isdir(PIP_TMP_DIR):
            shutil.rmtree(PIP_TMP_DIR, ignore_errors=True)
    except OSError:
        pass

    print(f"[update] update complete ({remote_sha[:7]}), launching main.py")
    os.execv(sys.executable, [sys.executable, "main.py"])


if __name__ == "__main__":
    run()
