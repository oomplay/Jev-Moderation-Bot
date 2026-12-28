# Jev Moderation Bot

A production-ready Discord moderation bot built with Python and TypeSafe AI (Jev System One). It filters spam, scam links, and toxic speech in real time using **OpenAI-compatible Multi-Provider Fallback (3 providers)**, escalates offenses progressively, and includes **Local OpenThai 2.2 LineEngine** for image/GIF content moderation with 4K downscaling, SHA-256 caching, per-user rate limiting, and global concurrency control.

---

## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| **Multi-Provider AI Fallback** | Up to 3 OpenAI-compatible API providers with automatic failover on 500/429/timeout errors |
| **Progressive Discipline** | 4-stage escalation: Warning → Final Warning → 10m Timeout → 60m Timeout |
| **Thai DM Notices** | Warning messages sent to users in Thai across all 4 offense levels |
| **Local OpenThai 2.2 LineEngine (Thai)** | OCR on image/GIF attachments, stickers, and embeds — no Vision API quota wasted on image-only messages |
| **4K Downscaling** | Images larger than `OCR_MAX_DIMENSION` (1280px) are downscaled before OCR to protect RAM/CPU |
| **SHA-256 LRU Cache** | Repeated images return cached OCR text instantly (max 256 entries) without re-running OCR |
| **Per-User Rate Limit** | Sliding window rate limit per `user_id` (default: 3 OCR calls per 30s) |
| **Global Concurrency Semaphore** | Limits concurrent OCR workers (default: 2) with queue timeout to prevent CPU overload |
| **Fail-Open Architecture** | Messages are allowed through if AI evaluation fails (prevents mass deletions during outages) |
| **Outage Monitoring** | Automatic outage warnings and recovery notices to `#mod-log` channel |
| **Dynamic False-Flag Learning** | Pardoned messages become server-specific safe precedents for future AI checks |
| **User Profiling (`/profile`)** | Scores members on scam risk, spamminess, toxicity, helpfulness, and noobness |
| **Mod Log Actions** | 1-click Pardon/Ban buttons in `#mod-log` with two-step admin confirmation |
| **Local Anti-Flood & Mention Guard** | Zero-API flood/duplicate/mass-mention detection with burst cooldown (delete-only on repeat spam) |
| **Video Moderation (Phase 2)** | Disk-streaming video analysis — downloads in 64 KB chunks, sequential single-frame NSFW+OCR with Semaphore(1), zero large-file RAM usage |
| **Sticker Moderation (Phase 2)** | Sticker image scanning via normal image pipeline, Lottie (.json) stickers safely skipped, sticker names injected into AI context |
| **Offense Decay & Appeal (Phase 3)** | Automatic offense expiration after N days of good behavior; persistent DM appeal system with DynamicItem buttons (RAM = 0 KB) that works across bot restarts |
| **Admin Slash Commands (Phase 4)** | `/warnings`, `/clear-warnings`, `/ignore-channel`, `/block-domain` for live server configuration without restart |
| **Nickname Guard (Phase 4)** | Checks nicknames on join/update using Local URL Guard + LRU cache + LLM politeness check; auto-resets to fallback name |
| **NSFL/Gross Moderation (Phase 6)** | NSFL score thresholds trigger tier actions (0.30 → Tier 2 IMPOLITE, 0.50 → Tier 1 SEVERE_TOXIC); enforced in ALL channels including 18+ |
| **18+ Channel Rule (Phase 6)** | NSFW detection skipped in age-restricted channels; NSFL still enforced; text moderation unchanged |
| **Vision Fallback (Phase 6)** | Graceful handling of Vision API errors (400/415/422/timeout); falls back to text-only moderation |
| **Red-Team Hardening (Phase 9)** | Forwarded messages & polls are scanned; delayed text edits are always re-moderated; pixel bombs are rejected before decode; transparent images are composited on Discord's `#313338`; extension spoofing is caught via magic bytes; zero-width/homoglyph/Zalgo text is normalized; SSRF blocks IPv4-mapped IPv6 & CGNAT; the D1 pre-gatekeeper can no longer close an adversarial case on its own |

---

## 📋 Commands

| Command | Arguments | Permission | Description |
| :--- | :--- | :--- | :--- |
| `/profile` | `user`, `[message_count]`, `[channel]` | Moderate Members | Builds an AI profile for a member scoring scam risk, spam, noobness, toxicity, helpfulness |
| `/user-offenses` | `user` | Moderate Members | Lists a member's past moderation infractions and resolution status |
| `/set-mod-log` | `channel` | Administrator | Sets the moderation alert channel |
| `/unset-mod-log` | None | Administrator | Unsets the alert channel |
| `/set-timeouts` | `first_offense_mins`, `subsequent_offense_mins` | Administrator | Configures timeout durations for 3rd and 4th+ offenses |
| `/set-thresholds` | `tier1`, `tier2` | Administrator | Configures AI confidence sensitivity thresholds |
| `/pardon` | `user` | Administrator | Lifts timeout, pardons offense, saves as safe memory |
| `/export-feedback` | `file_format` (json/csv) | Administrator | Exports flagged messages and pardon history |
| `/mod-config` | None | Administrator | Shows current server settings and false-flag precedent count |
| `/htop` | None | Administrator | Shows bot resource usage (RAM, Disk, DB, Temp, Uptime, Ping). |
| `/update` | None | Administrator | ตรวจสอบอัปเดตจาก GitHub และรีสตาร์ทบอทผ่าน main-rolling_update.py |
| `/help` | None | Moderate Members | Displays ephemeral reference guide of all commands |

Right-click any user in Discord → **Apps** → **Generate AI Profile** to profile them directly.

---

## 🚀 Setup

### 1. Requirements
- Python 3.10 or newer
- Discord bot token ([Discord Developer Portal](https://discord.com/developers/applications))
- TypeSafe AI or OpenAI-compatible API key

### 2. Install Dependencies
```bash
git clone https://github.com/oomplay/Jev-Moderation-Bot.git
cd Jev-Moderation-Bot

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

> **Note:** `requirements.txt` uses CPU-only packages (`onnxruntime`, `opencv-python-headless`) with no CUDA dependencies, suitable for fresh Linux servers.

### 3. Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

Edit `.env` with your values:

```env
# Discord Bot Token (from Discord Developer Portal)
DISCORD_TOKEN=your_discord_bot_token_here

# --- Phase 9: Red-Team Adversarial Hardening (optional, sensible defaults) ---
# MAX_IMAGE_PIXELS=25000000        # Pixel-bomb guard (reject before .convert())
# MAX_COMBINING_MARKS=3             # Zalgo depth cap
# D1_MAX_SAFE_INPUT_CHARS=500       # Above this, D1 may not return SAFE on its own

# TypeSafe AI API Key (fallback if CUSTOM_API_KEY is not set)
TYPESAFE_API_KEY=your_typesafe_api_key_here

# Custom OpenAI-compatible API Configuration (Primary Provider)
CUSTOM_API_BASE_URL=https://api.openai.com/v1
CUSTOM_API_KEY=your_custom_api_key_here
CUSTOM_API_MODEL=gpt-4o-mini

# Multi-Provider Fallback: Provider 2 (leave empty to disable)
CUSTOM_API_2_BASE_URL=
CUSTOM_API_2_KEY=
CUSTOM_API_2_MODEL=

# Multi-Provider Fallback: Provider 3 (leave empty to disable)
CUSTOM_API_3_BASE_URL=
CUSTOM_API_3_KEY=
CUSTOM_API_3_MODEL=

# Global timeout for all provider requests in seconds (default: 5.0)
CUSTOM_API_TIMEOUT=5.0

# Max tokens for AI responses (default: 4096 — Reasoning/Thinking models need
# enough budget to complete internal thinking before emitting JSON; too low
# causes finish_reason="length" → empty/truncated content → silent POLITE 0.00)
CUSTOM_API_MAX_TOKENS=4096

# Image moderation settings
ENABLE_IMAGE_MODERATION=true
MAX_IMAGES_PER_MESSAGE=2
MAX_IMAGE_FILE_SIZE=8388608
IMAGE_MAX_DIMENSION=768
IMAGE_JPEG_QUALITY=85

# Dedicated timeout for image/Vision API calls in seconds (default: 20.0)
CUSTOM_API_VISION_TIMEOUT=20.0

# OCR production hardening settings
OCR_MAX_DIMENSION=1280
OCR_MAX_CONCURRENCY=2
OCR_WORKERS=1
OCR_QUEUE_TIMEOUT=5.0
OCR_USER_RATE_LIMIT=3
OCR_USER_RATE_WINDOW=30.0

# NSFW / Suggestive Image Detection (Lightweight INT8 ONNX on CPU)
ENABLE_NSFW_DETECTION=true
NSFW_THRESHOLD=0.60
NSFW_SEVERE_THRESHOLD=0.85
NSFW_GRAY_ZONE_LOW=0.35

# Optional Database Path (defaults to bot_data.db)
DATABASE_PATH=bot_data.db

# Optional Command Prefix
COMMAND_PREFIX=!
```

### 4. Discord Bot Permissions
In the Discord Developer Portal, enable these **Privileged Gateway Intents** under the **Bot** tab:
- **Message Content Intent**
- **Server Members Intent**

When inviting the bot, grant:
- Manage Messages
- Moderate Members (Timeout)
- Ban Members
- View Channels
- Send Messages
- Embed Links
- Read Message History

### 5. Start the Bot
```bash
python3 main.py
```

The bot will automatically initialize SQLite database tables on startup.

### 6. Syncing Commands (Owner Only)
Application commands are **not** synced automatically on startup. Run the owner prefix command by DMing the bot or in a server channel:

```text
!sync
```

#### Sync Options
- `!sync` — Syncs all slash commands globally
- `!sync ~` — Syncs to current server only (instant)
- `!sync *` — Copies global commands to current server and syncs
- `!sync ^` — Clears all commands from current server
- `!sync <guild_id_1> <guild_id_2>` — Syncs specific server IDs

---

## 🖼️ Local OpenThai 2.2 LineEngine — Image/GIF Moderation

When image moderation is enabled (`ENABLE_IMAGE_MODERATION=true`), the bot processes attachments, stickers, and embed images through the following pipeline:

```
User sends image/GIF
    │
    ▼
extract_media_from_message() downloads media from attachments/stickers/embeds
    │
    ▼
SHA-256 Cache lookup → โหมดแคช (ถ้าภาพซ้ำคืนค่าทันที ไม่รัน OCR)
    │
    ▼
Per-user Sliding Window Rate Limit (3 calls / 30s per user)
    │
    ▼
Global Concurrency Semaphore (max 2 concurrent OCR, 5s queue timeout)
    │
    ▼
4K Downscaling (ถ้า > 1280px → ย่อเหลือ 1280px รักษาสัดส่วน)
    │
    ▼
OpenThai 2.2 LineEngine (CPU-only, Thai + English, confidence > 0.25)
    │
    ▼
OCR text sent to TypeSafe AI Text Moderation API
    │
    ▼
POLITE / IMPOLITE / SEVERE_TOXIC → Tier 決定 → ลบข้อความ, ส่ง DM, โพสต์ mod-log
```

### OCR Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OCR_MAX_DIMENSION` | `1280` | Max width/height (px) before downscaling (applies to static images and GIF canvas frames) |
| `OCR_MAX_CONCURRENCY` | `2` | Maximum concurrent OCR workers across the entire bot |
| `OCR_WORKERS` | `1` | LineEngine spawn workers (1 to save ~90 MB RAM) |
| `OCR_QUEUE_TIMEOUT` | `5.0` | Max seconds to wait for semaphore before skipping OCR safely |
| `OCR_USER_RATE_LIMIT` | `3` | Max OCR calls per user within the rate window |
| `OCR_USER_RATE_WINDOW` | `30.0` | Rate window in seconds for per-user sliding window |
| `ENABLE_NSFW_DETECTION` | `true` | Enable NSFW/suggestive image detection via ONNX INT8 |
| `NSFW_THRESHOLD` | `0.60` | Unsafe score threshold for automatic moderation action |
| `NSFW_SEVERE_THRESHOLD` | `0.85` | Score threshold for Tier 1 SEVERE_TOXIC (skip LLM API) |
| `NSFW_GRAY_ZONE_LOW` | `0.35` | Below this score + no text → skip API call entirely |

### Local URL Guard — Blocked Domains & Discord Invites (No LLM API Cost)

When enabled, the bot checks every message for blocked URLs **before** calling any AI API. Matching messages are deleted immediately with a polite Thai warning DM and mod-log entry.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `BLOCK_DISCORD_INVITES` | `false` | Block Discord invite links (`discord.gg`, `discord.com/invite`, `discordapp.com/invite`) |
| `BLOCKED_DOMAINS` | `""` | Comma-separated list of blocked domains (e.g. `banned-18plus.com, scam-site.com`) |
| `IGNORED_CHANNEL_IDS` | `""` | Comma-separated channel IDs to skip from ALL moderation (bot/music/game channels) |
| `ALLOW_NSFW_IN_AGE_RESTRICTED` | `true` | Skip NSFW image detection in Discord age-restricted (18+) channels (URL guard + text still apply) |
| `INVITE_ALLOWED_CHANNEL_IDS` | `""` | Comma-separated channel IDs where Discord invites are allowed (partner/promotion) |
| `DB_MESSAGE_RETENTION_DAYS` | `30` | Auto-delete chat history older than N days (0 = disable) |

**Example `.env`:**
```env
BLOCK_DISCORD_INVITES=true
BLOCKED_DOMAINS=banned-18plus.com, scam-site.com, phishing-example.net
IGNORED_CHANNEL_IDS="111111111111111111, 222222222222222222"
ALLOW_NSFW_IN_AGE_RESTRICTED=true
INVITE_ALLOWED_CHANNEL_IDS="333333333333333333"
DB_MESSAGE_RETENTION_DAYS=30
```

When a blocked URL is detected:
- Message is **deleted immediately**
- User receives a Thai warning DM explaining the block
- Mod-log channel receives an alert with the blocked URL
- **Zero LLM API calls** are made

---

### Channel Ignore & Age-Restricted NSFW Bypass

Channels listed in `IGNORED_CHANNEL_IDS` are completely skipped from moderation (useful for bot-command, music, or game channels). Threads whose parent channel is in the ignore list are also skipped.

When `ALLOW_NSFW_IN_AGE_RESTRICTED=true` and a Discord channel is marked Age-Restricted (18+), NSFW image detection is bypassed for that channel. URL Guard and text moderation still apply normally.

### Invite Allowed Channels

Channels listed in `INVITE_ALLOWED_CHANNEL_IDS` allow Discord invite links (`discord.gg`, etc.) even when `BLOCK_DISCORD_INVITES=true`. Additionally, administrators and invites from the same server (checked via `guild.invites()`) are never blocked.

### Local Anti-Flood & Mention Guard (Phase 1)

Zero-API-cost local protection against chat flooding, duplicate messages, and mass mentions. Checked **before** Local URL Guard and Local Pre-filter — no LLM API calls are made.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ANTI_FLOOD_ENABLED` | `true` | Enable/disable anti-flood protection |
| `FLOOD_MAX_MESSAGES` | `6` | Max messages per `FLOOD_WINDOW_SECONDS` before flagged as flood |
| `FLOOD_WINDOW_SECONDS` | `5` | Time window (seconds) for message count flood check |
| `FLOOD_MAX_DUPLICATES` | `4` | Max identical messages within 15s before flagged as duplicate spam |
| `MAX_MENTIONS_PER_MESSAGE` | `6` | Max unique user+role mentions in a single message |
| `FLOOD_BURST_COOLDOWN_SECONDS` | `10` | Cooldown period — `add_offense` recorded only once per burst |

**Behavior:**
- **Flood**: User sends more than `FLOOD_MAX_MESSAGES` within `FLOOD_WINDOW_SECONDS` → message deleted, Thai warning DM sent, mod-log alert posted.
- **Duplicate**: Same content repeated `FLOOD_MAX_DUPLICATES`+ times within 15s → message deleted.
- **Mass Mention**: More than `MAX_MENTIONS_PER_MESSAGE` unique mentions in one message → message deleted.
- **Administrators** are exempt from all anti-flood checks.
- **Burst cooldown**: After the first flood block, subsequent spam messages within `FLOOD_BURST_COOLDOWN_SECONDS` are deleted silently (no additional `add_offense`, no duplicate offense records) to prevent stacking punishments.
- **Delayed embed preview**: When `on_message_edit` re-invokes `handle_message` for the same message ID (e.g., Discord populates embeds after `on_message`), the flood check is skipped to avoid double-counting the same message as spam.

**Example `.env`:**
```env
ANTI_FLOOD_ENABLED=true
FLOOD_MAX_MESSAGES=6
FLOOD_WINDOW_SECONDS=5
FLOOD_MAX_DUPLICATES=4
MAX_MENTIONS_PER_MESSAGE=6
FLOOD_BURST_COOLDOWN_SECONDS=10
OFFENSE_DECAY_DAYS=14
APPEAL_ENABLED=true
APPEAL_COOLDOWN_SECONDS=300
NICKNAME_GUARD_ENABLED=true
NICKNAME_FALLBACK=สมาชิก
NICKNAME_CHECK_COOLDOWN=60
```

### Video Moderation (Phase 2) — Ultra-Low-RAM Disk-Streaming

Video attachments are processed using a **disk-streaming architecture** that never loads the full video bytes into RAM:

```text
User sends video (.mp4, .webm, .mov)
    │
    ▼
extract_video_from_message() — validates extension + content-type (video/*)
    │
    ▼
download_video_to_disk() — httpx stream, 64 KB chunks, writes to .media_tmp/
    │         Updates SHA-256 hash chunk-by-chunk
    │         Aborts + deletes file if size > MAX_VIDEO_SIZE_MB
    │
    ▼
SHA-256 cache lookup → คืนผลจากแคชถ้าวิดีโอซ้ำ (ไม่ต้องแกะเฟรมซ้ำ)
    │
    ▼
asyncio.Semaphore(1) — บังคับแกะวิดีโอทีละ 1 คลิป
    │
    ▼
process_video_on_disk() — cv2.VideoCapture, อ่านเฟรมละ 1 ตำแหน่ง (15%, 50%, 85%)
    │         ย่อเฟรมให้ด้านยาวสุด ≤ 960px
    │         ตรวจ NSFW ทันที — short-circuit ถ้า ≥ threshold
    │         รัน OCR บนเฟรมที่ผ่าน เก็บเฉพาะข้อความ แล้วปล่อยภาพทิ้ง
    │
    ▼
finally: cap.release() + os.unlink(ไฟล์ชั่วคราว) — ลบ 100% ทุกกรณี
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VIDEO_MODERATION_ENABLED` | `true` | เปิด/ปิดการตรวจสอบวิดีโอแนบ |
| `MAX_VIDEO_SIZE_MB` | `12` | ขนาดไฟล์วิดีโอสูงสุด (MB) — เกินกว่านี้ตัดทิ้งทันที |
| `VIDEO_SAMPLE_FRAMES` | `3` | จำนวนเฟรมตัวอย่าง (15%, 50%, 85% ของเฟรมทั้งหมด) |
| `MEDIA_TEMP_DIR` | `.media_tmp` | โฟลเดอร์พักไฟล์สื่อชั่วคราวบน Data Disk (ไม่แตะ /tmp) |

**Security:**
- Video downloads are restricted to **Discord CDN/Proxy domains only** (Anti-SSRF)
- Temporary files are stored in `.media_tmp/` within the project directory (not `/tmp`)
- All temp files are deleted in `finally` blocks — 100% cleanup guarantee even on exceptions

### Sticker Moderation (Phase 2)

Stickers attached to messages are processed as follows:

- **Sticker names** are extracted and included in the AI evaluation context under `[สติกเกอร์ที่แนบ]`
- **Sticker images** (PNG, APNG, GIF) are scanned through the normal image OCR+NSFW pipeline
- **Lottie stickers** (`.json` format) are safely skipped — no error is thrown

| Variable | Default | Description |
| :--- | :--- | :--- |
| `STICKER_MODERATION_ENABLED` | `true` | เปิด/ปิดการตรวจสอบสติกเกอร์ |

### Offense Decay & Persistent DM Appeal (Phase 3)

#### Offense Decay — ระบบลดแต้มความผิดสะสมอัตโนมัติ

หากผู้ใช้ไม่ทำผิดซ้ำเกิน `OFFENSE_DECAY_DAYS` วัน แต้มความผิดสะสมทั้งหมดจะถูกรีเซ็ตกลับเป็น 0 อัตโนมัติ ทำให้ผู้ใช้ที่ทำตัวดีมานานเริ่มต้นที่การตักเตือนขั้นที่ 1 ใหม่ ไม่กระโดดไปโดน Timeout ทันที

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OFFENSE_DECAY_DAYS` | `14` | รีเซ็ตแต้มความผิดถ้าไม่ทำผิดซ้ำเกิน N วัน (ตั้งเป็น 0 เพื่อปิด) |

ระบบจะตรวจสอบก่อนบันทึกความผิดครั้งใหม่ และในรอบล้างข้อมูลรายวัน (`_db_cleanup_loop`) จะเปลี่ยนสถานะความผิดที่เก่ากว่า `OFFENSE_DECAY_DAYS` วันจาก `ACTIVE` เป็น `EXPIRED`

#### Persistent DM Appeal System — ระบบยื่นอุทธรณ์ผ่าน DM (ใช้ RAM = 0 KB)

เมื่อ `APPEAL_ENABLED = true` บอทจะแนบปุ่ม **"📝 ยื่นอุทธรณ์ (ขอแอดมินตรวจสอบ)"** ไปกับข้อความ DM แจ้งเตือนการลงโทษ ปุ่มนี้ใช้ `discord.ui.DynamicItem` (custom_id-based) ทำให้ใช้ RAM = 0 KB และกดทำงานได้แม้บอทถูกรีสตาร์ท

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APPEAL_ENABLED` | `true` | เปิด/ปิดระบบยื่นอุทธรณ์ |
| `APPEAL_COOLDOWN_SECONDS` | `300` | ระยะเวลารอระหว่างการยื่นอุทธรณ์ของผู้ใช้คนเดียวกัน (วินาที) |

**ขั้นตอนการยื่นอุทธรณ์:**
1. สมาชิกกดปุ่มยื่นอุทธรณ์ใน DM → แสดง Modal ให้กรอกเหตุผล (ไม่เกิน 300 ตัวอักษร)
2. ส่งคำร้อง → สร้างเคสอุทธรณ์สถานะ `pending` และโพสต์ Embed ไปยังห้อง mod-log
3. แอดมินกด **✅ อนุมัติ** หรือ **❌ ปฏิเสธ** ในห้อง mod-log (ตรวจสอบสิทธิ์แอดมินก่อนทุกครั้ง)
4. หากอนุมัติ → ลดแต้มความผิด, ปลด timeout (ถ้ามี), บันทึกเป็น false flag, ส่ง DM แจ้งสมาชิก
5. หากปฏิเสธ → เปลี่ยนสถานะเป็น `rejected`, ส่ง DM แจ้งผลให้สมาชิก

ทุกปุ่มลงทะเบียนผ่าน `bot.add_dynamic_item()` ใน `setup_hook()` ทำกันทำงานข้ามการรีสตาร์ทบอทบน Pterodactyl

### Nickname Guard (Phase 4) — ตรวจชื่อเล่นสมาชิก

เมื่อ `NICKNAME_GUARD_ENABLED = true` บอทจะตรวจสอบชื่อเล่นของสมาชิกเมื่อเข้าร่วมเซิร์ฟเวอร์ (`on_member_join`) หรือเมื่อมีการเปลี่ยนชื่อเล่น (`on_member_update`) โดยมีหลักการทำงานดังนี้:

**ขั้นตอนการตรวจสอบ:**
1. **ข้ามทันที** หากเป็นบอท, แอดมิน, ชื่อเท่ากับ `NICKNAME_FALLBACK`, หรือเพิ่งถูกบอทเปลี่ยนชื่อไปเมื่อสักครู่ (กันลูปไม่รู้จบ)
2. **ด่านแรก (0 API)**: ตรวจชื่อเล่นกับ Local URL Guard (บล็อกโดเมนต้องห้ามและลิงก์เชิญดิสคอร์ดในชื่อ) หากเจอให้รีเซ็ตชื่อทันทีโดยไม่ต้องเรียก LLM
3. **ด่านสอง**: เช็ก LRU Cache ของชื่อที่ตรวจผ่านแล้ว (สูงสุด 256 รายการ) หากยังไม่เคยตรวจและไม่ติด Cooldown (`NICKNAME_CHECK_COOLDOWN` วินาทีต่อผู้ใช้) จึงส่งประเมินความสุภาพด้วย LLM
4. **เมื่อพบว่าชื่อไม่สุภาพหรือมีลิงก์ต้องห้าม**: สั่ง `member.edit(nick=NICKNAME_FALLBACK, reason="Nickname Guard")` อย่างปลอดภัย (ดักจับ `discord.Forbidden` / `discord.HTTPException` เสมอ) พร้อมส่ง DM แจ้งสมาชิกและแจ้งรายงานในห้อง mod-log (ไม่บวกแต้มใบเหลืองข้อความแชท)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `NICKNAME_GUARD_ENABLED` | `true` | เปิด/ปิดระบบตรวจสอบชื่อเล่น |
| `NICKNAME_FALLBACK` | `สมาชิก` | ชื่อเล่นทดแทนเมื่อชื่อเดิมผิดกฎ |
| `NICKNAME_CHECK_COOLDOWN` | `60` | ระยะเวลารอระหว่างการตรวจชื่อด้วย LLM (วินาที) |

### Retroactive Scan (Phase 10) — ตรวจข้อความย้อนหลังแบบปลอดภัยครบ 2 โหมด

ระบบตรวจข้อความย้อนหลังโดยใช้ท่อตรวจจับเดิมทั้งหมด (Local Safe Pre-filter, Local ONNX/OCR, URL Guard, D1 Gatekeeper, Big LLM, Forwarded Snapshots และ Polls) แต่ใช้ **กฎเหล็กของโหมดย้อนหลัง**: ข้าม Anti-Flood Guard 100% (กันตัวจับเวลา `time.monotonic()` เข้าใจผิดว่าเป็นสแปมรัว) ห้ามสั่ง `member.timeout()` ห้ามตอบเตือนในห้องแชท ห้ามส่ง DM และห้ามบวกแต้มโทษสะสมย้อนหลังเด็ดขาด — ทำได้แค่ **ลบข้อความ + แจ้ง mod-log เท่านั้น** (ข้อความย้อนหลังอายุเกิน `RETROACTIVE_NO_TIMEOUT_MINUTES` ห้าม Timeout เด็ดขาด)

**โหมดที่ 1 — Startup Catch-up อัตโนมัติ**: ตอนบอทสตาร์ท (รันครั้งเดียวกัน reconnect ซ้ำ) บอทจะดู **Watermark รายห้อง** ในตาราง `channel_watermarks` (SQLite, บันทึกแบบ monotonic ทุกครั้งที่มีข้อความใหม่) แล้วตามเก็บข้อความที่หลุดช่วงบอทออฟไลน์: เฉพาะห้องที่บอทมีสิทธิ์ `view_channel` + `read_message_history`, ไม่ใช่ห้อง ignored/`#mod-log`, ข้ามข้อความบอทและข้อความเก่าเกิน `CATCHUP_MAX_AGE_MINUTES`, จำกัดไม่เกิน `CATCHUP_MAX_MESSAGES_PER_CHANNEL` ข้อความต่อห้อง และหน่วงเวลา `RETROACTIVE_PACE_SECONDS` ต่อข้อความที่ต้องเรียก AI/D1 (ข้อความที่ถูก Safe Pre-filter ข้ามไม่ถูกหน่วง) เพื่อไม่ชนเพดาน 28 RPM ของ D1

**โหมดที่ 2 — คำสั่งแอดมิน `/scan-history`** (สิทธิ์ `manage_messages` หรือ `administrator`): ตรวจข้อความล่าสุดของห้อง (10-100 ข้อความ) พร้อม 2 โหมดย่อย — `dry_run` (ค่าเริ่มต้น: **รายงานอย่างเดียว ไม่ลบ ไม่บวกแต้ม**) และ `delete` (ลบข้อความผิดกฎ + แจ้ง mod-log) รายงานสรุปส่งกลับแบบ Ephemeral พร้อมลิงก์ข้อความที่ถูกปักธงสูงสุด 10 รายการ และมี **Per-Channel Lock** กันสแกนห้องเดียวกันซ้อนกัน

| Variable | Default | Description |
| :--- | :--- | :--- |
| `STARTUP_CATCHUP_ENABLED` | `true` | เปิด/ปิดงานตามเก็บอัตโนมัติตอนบอทสตาร์ท |
| `CATCHUP_MAX_AGE_MINUTES` | `15` | ตามเก็บย้อนหลังได้ไม่เกินข้อความที่ส่งภายใน N นาที |
| `CATCHUP_MAX_MESSAGES_PER_CHANNEL` | `25` | จำกัดข้อความสูงสุดต่อห้องในการตามเก็บแต่ละครั้ง |
| `RETROACTIVE_PACE_SECONDS` | `1.5` | หน่วงเวลาต่อข้อความที่เรียก AI/D1 (กันชน 28 RPM ของ D1) |
| `RETROACTIVE_NO_TIMEOUT_MINUTES` | `10` | ข้อความย้อนหลังที่เก่ากว่า N นาที ห้ามสั่ง Timeout เด็ดขาด |

### Admin Slash Commands (Phase 4)

คำสั่งสำหรับแอดมินเพื่อตั้งค่าระบบได้แบบเรียลไทม์โดยไม่ต้องรีสตาร์ทบอท ทุกคำสั่งล็อกสิทธิ์เฉพาะแอดมิน (`administrator=True`) และตอบแบบ ephemeral

| คำสั่ง | คำอธิบาย |
| :--- | :--- |
| `/warnings member` | แสดงจำนวนความผิดที่มีผลอยู่ (ACTIVE) พร้อมประวัติเหตุผลล่าสุดของสมาชิก |
| `/clear-warnings member` | ล้างความผิด ACTIVE ทั้งหมดของสมาชิกให้เป็น CLEARED พร้อมปลด timeout |
| `/ignore-channel action:channel:` | เพิ่ม/ลบ/ดูรายการห้องยกเว้นการตรวจสอบ (มีผลทันที) |
| `/block-domain action:domain:` | เพิ่ม/ลบ/ดูรายการโดเมนต้องห้าม (มีผลทันที) |

การตั้งค่าจะถูกเก็บในฐานข้อมูล (แยกตาม `guild_id`) และผสานรวม (Union) กับค่าจาก `.env` (ห้ามลบหรือทับค่าจาก `.env`)

### Auto DB Retention Cleanup

A background task runs every 24 hours to delete chat messages older than `DB_MESSAGE_RETENTION_DAYS` from the SQLite `user_messages` table. Pardon examples (`moderation_feedback`) and offense records (`user_offenses`) are **never** deleted. `PRAGMA optimize` is run after cleanup to maintain SQLite performance. Set to `0` to disable.

---

### Delayed Link Previews (`on_message_edit`)

Discord often populates `message.embeds` **after** `on_message` fires (0.5–2 seconds later) when users send links from Tenor, X/Twitter, Reddit, YouTube, Imgur, etc. The bot now handles this:

- **`on_message_edit(before, after)`** detects when new embeds appear on a recent message (< 30 seconds old)
- Re-sends the updated message through `moderator.handle_message()` for NSFW + OCR scanning
- A dedup set prevents double punishment for the same message
- Embed `title`/`description` (max 400 chars) are extracted and included in AI evaluation under `[ข้อความตัวอย่างจากลิงก์ที่แนบ]`

### Anti-SSRF Protection

All image downloading (attachments, stickers, embed previews) is restricted to **Discord CDN/Proxy domains only**:
- `cdn.discordapp.com`
- `media.discordapp.net`
- `images-ext-*.discordapp.net`

Any other URL (including user-supplied links, IP grabbers, or external hosts) is **rejected immediately without making an HTTP request**, preventing SSRF and IP-grabber attacks.

### Delayed Link Previews & Edit Moderation (`on_message_edit`)

Discord populates `message.embeds` **after** `on_message` fires (0.5–2 seconds later) for links from Tenor, X/Twitter, Reddit, YouTube, Imgur, etc. The bot handles this with:

| Case | Condition | Action |
|------|-----------|--------|
| (ก) | Content unchanged AND no new embeds | Skip immediately — no API call |
| (ข) | Content unchanged but new embeds appeared | Re-moderate if message age < 30 seconds |
| (ค) | Content changed (regardless of age) | Always re-moderate (politeness + URL Guard) |

**Edit Debounce**: 1.0 second per message.id — rapid re-edits collapse to a single check.
**Edit Rate Limit**: Max 3 edit-checks per 30 seconds per user_id.
**Mid-Air Deduplication**: Per-message `asyncio.Lock` + LRU of punished message IDs (max 512) prevents `on_message` and `on_message_edit` from punishing the same message twice.

### Clean Shutdown

Press `Ctrl+C` to initiate a clean shutdown:
- `httpx.AsyncClient` connection pool is closed
- OCR engine reference is released
- `bot.close()` is called via `super().close()`

---

## 🔄 Rolling Update (Phase 5) — สำหรับ Pterodactyl

ไฟล์ `main-rolling_update.py` คือตัวเริ่มต้นสำหรับเซิร์ฟเวอร์ Pterodactyl ที่จะดึงอัปเดตล่าสุดจาก GitHub อัตโนมัติก่อนส่งไม้ต่อไปรัน `main.py` โดยใช้เฉพาะ Python Standard Library (100%) ไม่ต้องอิมพอร์ต `config.py` หรือไลบรารีภายนอก

### การตั้งค่าบน Pterodactyl

ในไฟล์ `start.sh` หรือการตั้งค่า startup ของ Pterodactyl ให้ชี้ไปที่ `main-rolling_update.py` แทน `main.py`:

```bash
# .env ต้องมีอยู่ในโฟลเดอร์เดียวกันกับ main-rolling_update.py
AUTO_UPDATE_REPO=oomplay/Jev-Moderation-Bot
AUTO_UPDATE_BRANCH=main
python3 main-rolling_update.py
```

หรือตั้งค่าผ่าน Environment Variables ของ Pterodactyl:

| ตัวแปร | ค่าเริ่มต้น | คำอธิบาย |
|--------|-----------|----------|
| `AUTO_UPDATE_REPO` | `oomplay/Jev-Moderation-Bot` | GitHub repository ในรูปแบบ `owner/repo` |
| `AUTO_UPDATE_BRANCH` | `main` | Branch ที่ต้องการดึงอัปเดต |
| `MEDIA_TMP_DIR` | `.media_tmp` | โฟลเดอร์พักไฟล์ tarball ชั่วคราว |

### วิธีการทำงาน

1. **เช็ก SHA ด่วน** (timeout 5 วินาที): ดึง commit SHA ล่าสุดจาก GitHub API เทียบกับ `.version_sha`
2. **ถ้าเวอร์ชันตรงกัน** และมี `main.py` อยู่แล้ว → ข้ามการดาวน์โหลด ส่งไม้ต่อรัน `main.py` ทันที
3. **ถ้า GitHub ล่ม / ติด Rate Limit** แต่มี `main.py` เดิม → แสดง warning แล้วรัน `main.py` รุ่นเดิม (Fail-Safe ไม่ทำบอทดับ)
4. **ถ้ามีเวอร์ชันใหม่** → สตรีม tarball ทีละ 64 KB ลงไฟล์ใน `.media_tmp/` (ไม่โหลดทั้งก้อนใน RAM)
5. **ตรวจสอบ Path Traversal (Zip Slip)** ทุกไฟล์ก่อนแตก ข้ามไฟล์ที่ได้รับการคุ้มครอง: `.env`, `*.db`, `*.db-journal`, `*.db-wal`, `.models/`, `.media_tmp/`, `.pip-tmp/`, `.venv/`, `.git/`
6. **ตรวจสอบ `requirements.txt`**: หากเปลี่ยนแปลง หรือเป็นการติดตั้งครั้งแรก → รัน `pip install` โดยใช้ `.pip-tmp/` เป็นโฟลเดอร์ temp
7. **บันทึก SHA** ลง `.version_sha` แล้วทำความสะอาดไฟล์ชั่วคราว
8. **ส่งไม้ต่อ** ด้วย `os.execv(sys.executable, [sys.executable, "main.py"])` เพื่อแทนที่โปรเซสด้วย `main.py` เวอร์ชันใหม่

### คำสั่ง `/update` สำหรับแอดมิน

แอดมินสามารถใช้คำสั่ง `/update` ใน Discord เพื่อตรวจสอบอัปเดตและรีสตาร์ทบอทได้ทันที:
- ล็อกสิทธิ์ `administrator=True` ตอบแบบ `ephemeral=True`
- หากเป็นเวอร์ชันล่าสุดอยู่แล้ว → แจ้ง SHA ปัจจุบัน (7 ตัวแรก)
- หากมีอัปเดตใหม่ → เรียก `await bot.close()` อย่างสะอาดแล้วส่งไม้ต่อไปรัน `main-rolling_update.py`

### Smart .env Auto-Merge (Append-Only Missing Keys)

เมื่ออัปดเดตจาก GitHub แล้วมีตัวแปรใหม่เพิ่มใน `.env.example` ระบบจะ **ต่อท้ายเฉพาะตัวแปรที่ขาดหายไป** ไปที่ท้ายไฟล์ `.env` โดยอัตโนมัติ:

- **อ่าน `.env` เดิม** เพื่อรวบรวมรายชื่อ Key ที่มีอยู่แล้ว (รวมบรรทัดที่คอมเมนต์ปิดไว้ เช่น `# KEY=value` เพื่อไม่ให้เติมซ้ำ)
- **เทียบกับ `.env.example`** เพื่อหา Key ใหม่ที่ยังไม่มีใน `.env`
- **กฎเหล็ก**: ห้ามแก้ไข ลบ หรือเรียงลำดับเนื้อหาเดิมใน `.env` แม้แต่ตัวอักษรเดียว นำเฉพาะบรรทัดตัวแปรที่ขาดหายไปต่อท้ายสุดเท่านั้น
- **คั่นชัดเจน** ด้วยส่วนหัว/ท้าย เช่น `# --- Auto-added new settings (commit abc123d) ---`
- **พิมพ์แจ้ง** ใน Console ว่าเพิ่มตัวแปรใหม่ชื่ออะไรบ้าง
- **รันซ้ำได้อย่างปลอดภัย (Idempotent)** — ตัวแปรเดิมจะไม่ถูกเติมซ้ำ

### DM & Mod-Log When Profanity Detected in Image

**DM (Thai):**
```
## 🛡️ ข้อความของคุณถูกลบใน {guild.name}
...
**ข้อความในภาพ**: `คำด่าที่พบในภาพ`
```

**Mod-log:**
```
**Message Content**: `[รูปภาพ/GIF] ข้อความในภาพ: {ocr_text}`
```

---

## 🔒 Security (.gitignore)

This is a **public repository**. The following are **never committed**:

- `.env` — contains Discord token and API keys
- `*.db`, `*.db-journal`, `*.db-wal`, `*.db-shm` — SQLite databases
- `.venv/`, `venv/` — virtual environments
- `__pycache__/`, `*.pyc` — Python bytecode
- `.pytest_cache/` — pytest cache

If you accidentally tracked `.env` or database files, remove them from Git (but keep locally):
```bash
git rm --cached .env
git rm --cached "*.db"
git commit -m "chore: remove secrets and database from tracking"
```

---

## 🧪 Running Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

Tests cover:
- SQLite migrations, message caching, channel scraping
- Escalation ladders, admin view permissions, slash commands
- OpenThai 2.2 LineEngine 4K downscaling, SHA-256 cache hits, per-user rate limit, semaphore queue timeout
- Multi-provider fallback logic
- Anti-SSRF: Discord CDN/Proxy URL whitelist, rejection of external URLs
- Local URL Guard: blocked domains, Discord invites, zero-LLM blocking
- Delayed Link Previews: `on_message_edit` triggers NSFW re-moderation
- Embed title/description extraction in `build_state_summary`
- **Channel Ignore**: IGNORED_CHANNEL_IDS skips messages (incl. thread parent_id)
- **Age-Restricted NSFW Bypass**: NSFW skipped in 18+ channels when enabled
- **Invite Allowed Channels**: discord.gg allowed in designated channels
- **DB Retention Cleanup**: deletes old messages, preserves Pardon feedback & offenses
- **Think-tag parsing**: model responses with `<think>` blocks parsed correctly
- **Empty content fallback**: empty/unparseable JSON falls to provider 2 (no silent POLITE 0.00)
- **Phase 6 NSFL Tier Decisions**: NSFL score thresholds trigger correct tier actions (0.30 → Tier 2 IMPOLITE, 0.50 → Tier 1 SEVERE_TOXIC)
- **Phase 6 18+ Channel Rule**: NSFW detection skipped in age-restricted channels, NSFL still enforced
- **Phase 6 Vision Fallback**: Graceful handling of Vision API errors (400/415/422/timeout) with text-only retry
- **Phase 8.2 D1 Concurrency + RPM Guard**: Semaphore(2) + sliding-window RPM cap keep the Space from returning HTTP 429
- **Phase 9 Adversarial Edge Cases**: forwarded messages, polls, delayed text edits, pixel bombs, alpha camouflage, extension spoofing, zero-width/homoglyph/Zalgo text, IPv4-mapped IPv6 SSRF, and D1 prompt injection

### Phase 6: NSFL/Gross Moderation + Vision Fallback

Phase 6 introduces NSFL (Gore & Disgusting) image detection, 18+ channel rules, and Vision API fallback:

| Feature | Description |
| :--- | :--- |
| **NSFL Tier Decisions** | NSFL score >= 0.30 → Tier 2 IMPOLITE (blood/gore visible); >= 0.50 → Tier 1 SEVERE_TOXIC (severe gore/corpse) |
| **18+ Channel Rule** | NSFW detection skipped in age-restricted channels when `ALLOW_NSFW_IN_AGE_RESTRICTED=true`; NSFL still enforced |
| **Vision Fallback** | Vision API errors (400/415/422/timeout) caught gracefully; system falls back to text-only moderation |
| **NSFL Enforced Everywhere** | NSFL images must be deleted in ALL channels, including 18+ channels (zero exceptions) |

**NSFL Thresholds:**
```env
NSFL_SUGGESTIVE_THRESHOLD=0.30  # Blood/gore visible -> Tier 2 IMPOLITE
NSFL_SEVERE_THRESHOLD=0.50      # Severe gore/corpse -> Tier 1 SEVERE_TOXIC
```

**Vision Settings:**
```env
VISION_GROSS_CHECK_ENABLED=true   # Enable Vision API gross check
VISION_API_MODEL=                  # Use provider's default Vision model (or specify)
VISION_MAX_IMAGE_DIM=384          # Downscale images to 384px before Vision API call
CUSTOM_API_VISION_TIMEOUT=20.0    # Vision API request timeout (seconds)
```

---

### Phase 8: System-1 Pre-Gatekeeper (`d1-Omni-2B`)

A lightweight **first-pass filter** sits *in front of* the big LLM
(`ai-gateway.kiwicraft.in`). The `d1-Omni-2B` model runs on CPU via
llama.cpp (GGUF Q8_0) and answers two questions quickly:

| Zone | Condition | Action |
| :--- | :--- | :--- |
| **Clear safe** | `choice == POLITE` **and** `noul <= 0.20` **and** `confidence >= 0.70` | Pass through immediately — **skipping Big LLM** (zero cost) |
| **Clear violation** | `noul >= 0.92` **and** `confidence >= 0.85` | Punish + delete immediately — **skipping Big LLM** |
| **Ambiguous / error** | Everything else, or Space asleep / timeout / 5xx | Forward to the Big LLM unchanged (circuit breaker pauses requests for 60s) |

**Verified endpoint schema** (read from the live Space, not guessed):

| Aspect | Reality |
| :--- | :--- |
| Method + path | `POST {D1_API_BASE_URL}{D1_API_ENDPOINT}` → `POST /v1/decide` |
| JSON body | `{"state": <str\|dict>, "questions": {name: {type, instructions, criteria?}}}` |
| Question types | `noul`, `choice`, `score` (`read` / `box` / `boxes` are rejected) |
| Response | `{"answers": {qid: {...}}, "usage": {...}, "latency_ms", "device", "quantization"}` |
| Auth | None required (public Space, 30 req/min/IP, max 2 concurrent, 15 MB/request) |
| Health check | `GET {D1_API_BASE_URL}/v1/health` |

> ⚠️ **Iron rule — never send Base64 to `d1-Omni-2B`.**
> The endpoint does **not** accept Base64. Its JSON `images[]` field expects
> Base64 data URLs (the server calls `base64.b64decode`), and `state.image_url`
> is **not** fetched at all (a fake URL and a real URL produce identical token
> counts — the URL is only tokenized as plain text).
>
> The **only** safe way to send an image is `multipart/form-data` with a
> `payload` JSON field plus a binary `image` file part — no Base64 ever
> travels over the wire. The implementation enforces this with a
> `contains_base64()` guard that aborts the request and defers to the Big LLM
> if any Base64 marker is detected.
>
> Messages whose images cannot be sent safely (in-memory video **storyboards**,
> or hotlink-protected hosts such as `pximg.net` that need a special `Referer`)
> **skip this gate entirely** and go straight to the Big LLM.

**Environment variables:**
```env
D1_PREFILTER_ENABLED=true       # Enable the System-1 pre-gatekeeper
D1_API_BASE_URL=https://oomplay-rest-api-d1-omni-2b.hf.space
D1_API_ENDPOINT=/v1/decide      # Verified path from the Space's own OpenAPI schema
D1_API_KEY=                     # Bearer token (optional — the Space is public)
D1_API_TIMEOUT=4.0              # Request timeout (seconds)

D1_SAFE_NOUL_MAX=0.42           # Safe zone: noul must be <= this
D1_SAFE_CONFIDENCE_MIN=0.75     # Safe zone: confidence must be >= this
D1_AUTO_PUNISH_NOUL_MIN=0.90    # Violation zone: noul must be >= this
D1_AUTO_PUNISH_CONFIDENCE_MIN=0.80  # Violation zone: confidence must be >= this
D1_AUTO_PUNISH_TOXIC_PROB_MIN=0.88   # ...or toxic_prob must be >= this
D1_EMERGENCY_FALLBACK_NOUL_MIN=0.75  # Emergency fallback noul threshold

D1_CIRCUIT_BREAKER_SECONDS=60.0 # Pause D1 calls after repeated failures
D1_CIRCUIT_BREAKER_THRESHOLD=2  # Consecutive failures before the breaker opens

# Phase 8.2 — Local Concurrency + RPM Guard (กัน HTTP 429 จาก Space)
D1_MAX_CONCURRENCY=2            # Max concurrent requests sent to D1 (asyncio.Semaphore)
D1_QUEUE_TIMEOUT=1.5            # Max seconds to wait in the D1 queue before deferring
D1_MAX_RPM=28                   # Max requests per 60s from the bot (upstream allows 30/min/IP)
```

> **Phase 8.2 — Local concurrency + rate-limit guard.** The Space accepts at
> most **2 concurrent requests** and **30 req/min per IP**. The bot therefore
> enforces stricter local limits before touching the network:
>
> | Guard | Behaviour when the limit is hit |
> | :--- | :--- |
> | `D1_MAX_CONCURRENCY` (2) | `asyncio.Semaphore` caps how many requests reach D1 at once. A request that waits longer than `D1_QUEUE_TIMEOUT` in the queue is **deferred immediately** (`reason="d1 concurrency queue full"`) — the user is not blocked. |
> | `D1_MAX_RPM` (28) | A 60-second sliding window (`collections.deque` of `time.monotonic()` timestamps). Once the quota is used up, the next request is **deferred without any HTTP call** (`reason="d1 local rpm cap reached"`). |
>
> Neither local guard opens the **Circuit Breaker cooldown**. The 60-second
> cooldown is reserved strictly for *real* upstream failures — network
> timeouts, HTTP 5xx, and HTTP 429 coming back from the Space itself. Both
> guards simply hand the message to the Big LLM, exactly as before.
>
> The semaphore is bound to the running event loop and is transparently
> recreated if the loop changes (e.g. between pytest tests), so it can never
> raise `RuntimeError: ... bound to a different event loop`. The slot is
> always returned in a `finally:` block, so the semaphore cannot leak.

> **Why `toxic_prob`?** The model splits its probability mass between `IMPOLITE`
> and `SEVERE_TOXIC` roughly 50/50 for genuinely rude text, so `confidence` alone
> lands around **0.48–0.63** even though the *combined* violation probability is
> **> 0.99**. Using `confidence` alone let real violations fall through to DEFER
> (an expensive Big LLM call). The violation zone therefore accepts
> `confidence >= 0.80` **or** `toxic_prob = P(IMPOLITE) + P(SEVERE_TOXIC) >= 0.88`.

---

### Phase 9: Red-Team Adversarial Hardening

A dedicated red-team pass audited the whole project for unusual-but-real
attack surfaces and closed every gap that was found. The full regression
suite lives in `tests/test_adversarial_edge_cases.py`.

**Discord special features.** Forwarded messages and polls are *user-authored
text* that previously escaped moderation entirely:

| Feature | Before | Now |
| :--- | :--- | :--- |
| Forwarded messages (`message.message_snapshots`) | The outer message is empty — the real text, attachments, embeds and stickers live inside the snapshot and were **never scanned**. | Snapshot content, media, embeds and sticker names are extracted, scanned, and included in the LLM prompt. |
| Discord polls (`message.poll`) | The poll question and every answer option were **never read**. | Question + all answers are scanned for politeness, URL-guard violations, and injected into the prompt. |
| Safe pre-filter | Could skip a message whose real payload hid in a snapshot or poll. | The pre-filter **never** skips a message that carries a snapshot or a poll. |

**Delayed text edits.** `on_message_edit` previously de-duplicated on
`message.id` alone, so a message that had already been seen by `on_message`
was skipped **forever** — meaning a polite message edited into something
abusive ten minutes later was never re-checked. The de-duplication now keys
on a fingerprint of the *scanned state* (content + embeds), so a genuine
content change is always re-moderated, while a true duplicate is still
skipped.

**Resource exhaustion & image stealth.**

| Attack | Mitigation |
| :--- | :--- |
| Pixel bomb (decompression bomb) | Images above `MAX_IMAGE_PIXELS` (default 25,000,000) are rejected **before** `.convert()` — Pillow's own limits (89M/178M pixels) are far too permissive for a 1–2 GB container. `Image.DecompressionBombError` is caught safely. |
| Alpha-channel camouflage | Transparent images are composited onto Discord's real dark-theme background `#313338` = `(49, 51, 56)` instead of pure black, so black text and line art that a human can read are still legible to OCR/Vision. |
| Extension spoofing | Attachments are validated by **magic bytes** (PNG, JPEG, GIF, RIFF/WEBP, MP4 `ftyp`, EBML/WEBM) *and* cross-checked against `content_type`, so a PNG renamed to `.txt`/`.bin` cannot slip past media scanning. |

**Unicode evasion.** A shared sanitizer (`unicode_sanitizer.py`) strips
zero-width characters (`U+200B`–`U+200D`, `U+2060`, `U+FEFF`, `U+00AD`),
bidi/RTL overrides (`U+202A`–`U+202E`), applies `NFKC` normalization, and
caps stacked combining marks (Zalgo) at `MAX_COMBINING_MARKS` (default 3).
Hostnames are additionally compared in a *confusable-folded* form, so
`disсord.gg` (Cyrillic `с`) matches `discord.gg`. It runs before the URL
Guard, the Safe Pre-filter, the Anti-Flood duplicate hash, the Nickname
Guard, and the D1 pre-gatekeeper.

**SSRF.** The IP check now uses `ipaddress.ip_address()` with `not
ip.is_global`, plus an explicit `ip.ipv4_mapped` check. Previously the
hand-maintained range list let through `::ffff:127.0.0.1`,
`::ffff:169.254.169.254` (cloud metadata), `100.64.0.0/10` (CGNAT),
`0.0.0.0`, and documentation ranges.

**D1 dilution & prompt injection.** The 2B System-1 model must never be
allowed to close a case by itself on adversarial input. Messages longer than
`D1_MAX_SAFE_INPUT_CHARS` (default 500), or containing prompt-injection
patterns (`<system>`, `ignore previous instructions`, ChatML tokens,
`{"choice": "POLITE"}`, …), or containing invisible characters, are forced
to `defer` and handed to the Big LLM — without any HTTP call to the Space.

**New environment variables:**

```env
MAX_IMAGE_PIXELS=25000000         # Pixel-bomb guard (reject before .convert())
MAX_COMBINING_MARKS=3              # Zalgo depth cap
D1_MAX_SAFE_INPUT_CHARS=500        # Above this, D1 may not return SAFE on its own
```

---

## 🔁 Multi-Provider Failover & Hard Timeout

The Big LLM (`ai-gateway.kiwicraft.in`) is reached through up to **three**
providers: `primary` → `provider_2` → `provider_3` (openrouter.ai).

**Failover is exhaustive within a single request.** If provider 1 returns
`503` and provider 2 returns a Cloudflare `502` HTML page, provider 3 is still
tried before the error is raised — the attempt ceiling is never lower than the
number of configured providers. Providers that fail are placed on a **60-second
cooldown**, so the *next* message skips them instead of hammering them again.

**Hard wall-clock deadline** (`CUSTOM_API_HARD_TIMEOUT`, default 22s):
OpenRouter often replies `HTTP 200` and then trickles whitespace keep-alive
while it waits in the queue or builds `<think>`. httpx's per-chunk read timeout
never fires in that case, so the socket could hang for **84 seconds**. Every
provider request is therefore wrapped in `asyncio.wait_for(...)`; on expiry the
socket is cut, the provider is cooled down, and the next provider is used
immediately.

```env
CUSTOM_API_HARD_TIMEOUT=22.0       # Hard wall-clock deadline per provider (seconds)
CUSTOM_API_HARD_TIMEOUT_GRACE=5.0  # Grace added on top of the provider's own timeout
```

**Clean error messages.** Cloudflare error pages are large HTML documents that
embed the origin server IP in `#cf-footer-ip`. They are collapsed into a
single short line before reaching a log, an exception, or a Discord alert:

```
HTTP 502 Bad Gateway (HTML error page from ai-gateway.kiwicraft.in)
```

No HTML tags, no IPs, never more than 200 characters.

**Emergency fallback.** If the Big LLM fails on *every* provider, the bot does
not silently let abusive messages through. It reuses the `d1-Omni-2B` verdict:
when D1 reported `IMPOLITE`/`SEVERE_TOXIC` with `noul >= 0.75`, the message is
punished at **Tier 2** instead of passing unmoderated.

---

## 🛡️ Fail-Open Architecture & Outage Monitoring

To protect communities from accidental mass deletions during upstream API outages, the moderation engine **fails open**:
- If TypeSafe AI evaluation fails (connection error, invalid key, rate limit, exception), the message is **allowed through** unmoderated rather than deleted.
- **Outage Warning**: After 3 consecutive failures in a server, a one-time warning is posted to `#mod-log`.
- **Deduplication**: Additional failures during outage log internally without spamming `#mod-log`.
- **Recovery Notice**: Once evaluation succeeds again, a recovery notice is posted to `#mod-log`.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
