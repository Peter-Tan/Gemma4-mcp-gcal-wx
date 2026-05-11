# Implementation Spec: Nightly Outfit Recommender

**Stack:** Local Gemma 4 E4B + Google Calendar MCP (community) + custom AccuWeather MCP + Windows Task Scheduler + Windows toast
**Target hardware:** RTX 5070 laptop (12 GB), Windows 10/11
**Trigger:** Daily 22:00 local (Asia/Taipei)
**Output:** Windows toast notification, body in zh-TW (Traditional), ≤ 200 characters

---

## 1. What this does

At 22:00 every night, a Windows scheduled task wakes a Python process that:

1. Spawns two MCP subprocesses over stdio: the community Google Calendar MCP and a custom AccuWeather MCP.
2. Cold-loads Gemma 4 E4B from HuggingFace Transformers onto the RTX 5070 (~20 s).
3. Hands Gemma the combined tool list and lets it drive an agentic loop (`MAX_TOOL_ROUNDS = 6`, same pattern as the existing FHL Bible RAG pipeline).
4. Gemma fetches tomorrow's calendar events, resolves their locations to AccuWeather location keys, fetches forecasts, and synthesizes a zh-TW outfit recommendation (≤ 200 chars after OpenCC `s2twp` post-processing).
5. Sends a Windows toast with the recommendation.
6. Logs the run to SQLite, exits, releases VRAM.

If anything fails along the way, the run retries up to 5 times with exponential backoff (30 / 60 / 120 / 240 / 480 s). After the fifth failure, the run logs the error and exits silently — no toast, no fanfare. If the laptop is asleep at 22:00, Task Scheduler skips the run; we don't wake the machine.

---

## 2. Architecture

```
┌───────────────────────────┐
│ Windows Task Scheduler    │  daily 22:00, only when awake + logged in
│ pythonw.exe run_outfit.py │
└────────────┬──────────────┘
             │
             ▼
┌───────────────────────────────────────────────────────────────┐
│ run_outfit.py (orchestrator)                                  │
│                                                               │
│   ┌────────────────────┐    ┌─────────────────────────────┐   │
│   │ GemmaClient        │    │ MCP Sessions (asyncio)      │   │
│   │ HF Transformers    │    │ ┌─────────────────────────┐ │   │
│   │ google/gemma-4-E4B │◄──►│ │ stdio: npx @cocal/      │ │   │
│   │ on cuda:0, bf16    │    │ │ google-calendar-mcp     │ │   │
│   └────────────────────┘    │ └─────────────────────────┘ │   │
│           ▲                 │ ┌─────────────────────────┐ │   │
│           │                 │ │ stdio: python -m        │ │   │
│           │ tool calls      │ │ mcp_servers.accuweather │ │   │
│           │                 │ └─────────────────────────┘ │   │
│           │                 └─────────────────────────────┘   │
│           ▼                                                   │
│   agentic loop (MAX_TOOL_ROUNDS=6) ──► zh-TW text             │
│           │                                                   │
│           ▼                                                   │
│   OpenCC s2twp ──► Windows toast ──► SQLite log               │
└───────────────────────────────────────────────────────────────┘
                                                │
                          ┌─────────────────────┴──────────────────────┐
                          ▼                                            ▼
                ┌───────────────────┐                       ┌─────────────────────┐
                │ Google Calendar   │                       │ AccuWeather REST    │
                │ API (OAuth)       │                       │ API (free tier 50/d)│
                └───────────────────┘                       └─────────────────────┘
```

Process lifetime: the Python process exists only during the run (~30–60 s start to finish). Gemma's VRAM is released when the process exits. The two MCP subprocesses are children of the Python process and die with it.

---

## 3. Repository layout

```
gemma_outfit/
├── implementation.md                    # this file
├── pyproject.toml                       # Python deps for the agent
├── .env.example                         # template
│
├── mcp_servers/
│   └── accuweather/                     # OUR custom MCP, reusable
│       ├── pyproject.toml
│       ├── server.py                    # FastMCP server, ~80 lines
│       ├── client.py                    # thin httpx wrapper around AccuWeather REST
│       └── README.md
│
├── outfit_agent/
│   ├── __init__.py
│   ├── run_outfit.py                    # Task Scheduler entry point
│   ├── orchestrator.py                  # agentic loop, MAX_TOOL_ROUNDS=6
│   ├── gemma_client.py                  # HF Transformers load + chat + tool-call extraction
│   ├── mcp_clients.py                   # stdio sessions for gcal + accuweather
│   ├── notifier.py                      # windows-toasts wrapper
│   ├── locations.py                     # Beitou/Chungli defaults, geocoding cache
│   ├── prompts.py                       # zh-TW system prompt
│   ├── retry.py                         # exponential backoff decorator
│   ├── postprocess.py                   # OpenCC s2twp + length clamp
│   ├── db.py                            # SQLite schema and helpers
│   └── config.py                        # paths, env var names, defaults
│
├── credentials/
│   ├── gcp_oauth.json                   # YOU place this here after GCP setup
│   └── .gcp-saved-tokens.json           # auto-created by @cocal on first auth
│
├── data/
│   └── outfit_log.sqlite
│
├── logs/
│   └── outfit_YYYY-MM-DD.log
│
└── scripts/
    ├── one_time_auth.ps1                # runs @cocal auth interactively
    ├── register_task.ps1                # creates the Windows scheduled task
    └── dry_run.ps1                      # invokes run_outfit.py --dry-run
```

---

## 4. Components

### 4.1 AccuWeather MCP server (custom, ours)

Lives at `mcp_servers/accuweather/server.py`. Wraps two AccuWeather REST endpoints. Returns already-condensed dicts so we don't bloat Gemma's context with unused fields.

**Tools exposed:**

| Tool name          | Args                              | Returns                                                                                                               |
|--------------------|-----------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| `search_location`  | `query: str` (any language)       | `{"key": "315078", "name": "Beitou", "country": "TW", "lat": 25.13, "lon": 121.50}`                                   |
| `daily_forecast`   | `location_key: str, day: int = 1` | `{"date": "2026-05-09", "temp_min_c": 18, "temp_max_c": 26, "condition": "Partly cloudy", "rain_chance": 30, "wind_kmh": 15, "humidity": 70}` |

`day` is offset from today: `0` = today, `1` = tomorrow. We always call with `1`.

**Skeleton** (`server.py`):

```python
import os
from typing import Annotated
import httpx
from mcp.server.fastmcp import FastMCP

API_KEY = os.environ["ACCUWEATHER_API_KEY"]
BASE = "https://dataservice.accuweather.com"

mcp = FastMCP("accuweather")
_client = httpx.AsyncClient(timeout=15.0)


@mcp.tool()
async def search_location(query: Annotated[str, "City or area name in any language"]) -> dict:
    """Search AccuWeather location key by name. Returns the first match."""
    r = await _client.get(
        f"{BASE}/locations/v1/cities/search",
        params={"apikey": API_KEY, "q": query, "language": "zh-tw"},
    )
    r.raise_for_status()
    hits = r.json()
    if not hits:
        return {"error": f"No location found for '{query}'"}
    h = hits[0]
    return {
        "key": h["Key"],
        "name": h["LocalizedName"],
        "country": h["Country"]["ID"],
        "lat": h["GeoPosition"]["Latitude"],
        "lon": h["GeoPosition"]["Longitude"],
    }


@mcp.tool()
async def daily_forecast(
    location_key: Annotated[str, "AccuWeather location key from search_location"],
    day: Annotated[int, "Day offset: 0=today, 1=tomorrow"] = 1,
) -> dict:
    """Get the daily forecast for a location, condensed to the fields we need."""
    r = await _client.get(
        f"{BASE}/forecasts/v1/daily/5day/{location_key}",
        params={"apikey": API_KEY, "metric": "true", "details": "true", "language": "zh-tw"},
    )
    r.raise_for_status()
    fc = r.json()["DailyForecasts"][day]
    day_part = fc["Day"]
    return {
        "date": fc["Date"][:10],
        "temp_min_c": fc["Temperature"]["Minimum"]["Value"],
        "temp_max_c": fc["Temperature"]["Maximum"]["Value"],
        "condition": day_part["IconPhrase"],
        "rain_chance": day_part.get("RainProbability", 0),
        "wind_kmh": day_part["Wind"]["Speed"]["Value"],
        "humidity": day_part.get("RelativeHumidity", {}).get("Average"),
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

**Free-tier budget:** 50 calls/day. One nightly run uses 3–5 calls (1–3 location searches + 1–2 forecasts depending on whether tomorrow has events). Safe margin. Cache `search_location` results in SQLite so recurring places (Beitou, Chungli, 中原大學) only cost one call each ever.

### 4.2 Google Calendar MCP (community, `@cocal/google-calendar-mcp`)

We do **not** vendor this. We launch it via `npx` in our MCP client setup. It runs as a Node subprocess over stdio.

**Tools we use (only one):** `list-events`. The MCP exposes a dozen others — we don't need them. We won't restrict via `ENABLED_TOOLS` because Gemma should still see the full tool list to prove agentic behavior; the system prompt directs it to use only `list-events`.

**Args we pass to `list-events`:**

```python
{
    "timeMin": "2026-05-09T00:00:00+08:00",   # tomorrow 00:00 Asia/Taipei
    "timeMax": "2026-05-09T23:59:59+08:00",   # tomorrow 23:59 Asia/Taipei
    "calendarId": "primary",
}
```

The "tomorrow" date is computed in `Asia/Taipei` regardless of system locale. We use `zoneinfo.ZoneInfo("Asia/Taipei")`.

**OAuth setup is one-time and interactive.** See section 5.3.

### 4.3 GemmaClient (`gemma_client.py`)

Cold-loads on every run. No persistent daemon. Approximate VRAM at bf16: weights ~8 GB + KV cache ~1 GB + activations ~0.5 GB ≈ **9.5 GB peak** on 12 GB. Comfortable margin. If it ever pinches, drop to int4 via bitsandbytes (you've already used this on the PTT pipeline).

**Tool-call format:** match your existing FHL implementation. Don't redesign it here — copy the prompt template, tool-injection style, and tool-call parser from the FHL pipeline. The MCP plumbing in section 4.4 is independent of that format.

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Iterable

MODEL_ID = "google/gemma-4-E4B-it"

class GemmaClient:
    def __init__(self):
        self.tok = None
        self.model = None

    def load(self):
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
        )
        self.model.eval()  # disables dropout — required for inference, not just metrics

    @torch.inference_mode()
    def chat(self, messages: list[dict], tools: list[dict], max_new_tokens: int = 512) -> str:
        # Apply chat template with tools (Gemma 4 supports tools in template).
        # If your FHL pipeline uses a custom template, paste it here.
        prompt = self.tok.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=False
        )
        inputs = self.tok(prompt, return_tensors="pt").to("cuda:0")
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,                  # greedy → deterministic; temperature/top_p ignored
        )
        return self.tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
```

`do_sample=False` alone gives greedy decoding; temperature and top_p are no-ops here. We deliberately don't seed CUDA-deterministic ops because absolute reproducibility isn't required for outfit advice — the speed cost isn't worth it.

### 4.4 MCP clients (`mcp_clients.py`)

Two parallel stdio sessions. The MCP Python SDK supports this cleanly with `AsyncExitStack`.

```python
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def open_sessions(stack: AsyncExitStack, gcp_creds_path: str):
    gcal_params = StdioServerParameters(
        command="npx",
        args=["-y", "@cocal/google-calendar-mcp"],
        env={"GOOGLE_OAUTH_CREDENTIALS": gcp_creds_path,
             "ENABLED_TOOLS": "list-events,get-current-time"},  # trim to reduce schema bloat
    )
    weather_params = StdioServerParameters(
        command="python",
        args=["-m", "mcp_servers.accuweather.server"],
        env={"ACCUWEATHER_API_KEY": os.environ["ACCUWEATHER_API_KEY"]},
    )

    gcal_r, gcal_w = await stack.enter_async_context(stdio_client(gcal_params))
    gcal = await stack.enter_async_context(ClientSession(gcal_r, gcal_w))
    await gcal.initialize()

    wx_r, wx_w = await stack.enter_async_context(stdio_client(weather_params))
    wx = await stack.enter_async_context(ClientSession(wx_r, wx_w))
    await wx.initialize()

    return gcal, wx
```

**Tool-list aggregation:** call `list_tools()` on both sessions, merge into one list, and namespace with a prefix (`gcal__list-events`, `accuweather__search_location`) so the agentic loop can route tool calls to the correct session. This is the standard multi-server MCP pattern.

### 4.5 Orchestrator (`orchestrator.py`)

The full agentic loop. Same shape as your FHL pipeline: bound rounds, Gemma generates → parse for tool calls → execute → feed results back → repeat. `MAX_TOOL_ROUNDS = 6` is enough for: get-current-time → list-events → search_location (×1–2) → daily_forecast (×1–2) → final synthesis.

```python
MAX_TOOL_ROUNDS = 6

async def run_agentic(gemma, gcal, wx, system_prompt: str) -> str:
    tools = await aggregate_tools(gcal, wx)
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": "請給我明天的穿搭建議。"}]

    for round_idx in range(MAX_TOOL_ROUNDS):
        response = gemma.chat(messages, tools=tools)
        tool_calls = parse_tool_calls(response)              # match FHL parser
        if not tool_calls:
            return response                                  # final answer
        messages.append({"role": "assistant", "content": response})
        for call in tool_calls:
            session = route_to_session(call.name, gcal, wx)
            unprefixed = call.name.split("__", 1)[1]
            result = await session.call_tool(unprefixed, call.arguments)
            messages.append({"role": "tool", "name": call.name,
                             "content": result.content[0].text})
    raise RuntimeError("Exceeded MAX_TOOL_ROUNDS without final answer")
```

**Failure mode for runaway loops:** if Gemma doesn't converge in 6 rounds, raise → retry decorator catches → next attempt. After 5 failed runs, log and skip. This is the "fallout is OK" path you accepted.

### 4.6 Location resolution

Gemma sees the system prompt rule: "If tomorrow's events have a `location` field, search AccuWeather for each unique location and forecast each. If no events, search for both `Taipei Beitou` and `Chungli` and forecast both."

We don't deterministically pre-resolve. Gemma drives. Two consequences:

1. The `location_cache` SQLite table is populated by the AccuWeather MCP itself, not by orchestrator code. Add a small cache layer inside `mcp_servers/accuweather/server.py` so a hit avoids the API call entirely. This protects the 50/day quota.
2. If Gemma forgets to look up a location and goes straight to forecast with a city name, the call fails — Gemma sees the error in the next round and self-corrects. This is the price of full agentic.

**Bootstrap the cache once,** by calling `search_location` interactively for `"Taipei Beitou"`, `"Chungli"`, and `"中原大學"` and persisting. Then the no-events fallback path is one round shorter every night.

### 4.7 Notifier (`notifier.py`)

```python
from windows_toasts import Toast, WindowsToaster

_TOASTER = WindowsToaster("每日穿搭提醒")

def send_toast(body: str, title: str = "明日穿搭建議") -> None:
    assert len(body) <= 200, f"toast body {len(body)} chars > 200 limit"
    t = Toast()
    t.text_fields = [title, body]
    _TOASTER.show_toast(t)
```

Toast persists in Windows Action Center, so missing it at 22:00 doesn't matter. No click-through behavior needed.

### 4.8 zh-TW prompt + post-processing (`prompts.py`, `postprocess.py`)

**System prompt (excerpt):**

```
你是務實的穿搭顧問。請根據明日天氣與行程，給出簡短建議。

工具使用流程：
1. 先呼叫 gcal__get-current-time 取得目前時間，並計算明日的 Asia/Taipei 時間範圍。
2. 呼叫 gcal__list-events 取得明日行程。
3. 對每個行程的 location 欄位，呼叫 accuweather__search_location 取得 location_key。
   若明日沒有行程或行程無 location，請改查 "Taipei Beitou" 與 "Chungli" 兩地。
4. 對每個 location_key，呼叫 accuweather__daily_forecast(location_key, day=1)。
5. 綜合天氣與行程，產生穿搭建議。

輸出規則（嚴格遵守）：
- 繁體中文（台灣用語）。
- 總長度 ≤ 200 字元（含標點與換行）。
- 直接給建議，不要前言、解釋、免責聲明。
- 至少提到一個天氣重點：氣溫範圍、降雨機率、或風強。
- 多地點時，分別簡述。
- 行程含正式場合（會議、面試、報告）時，加註正式度建議。
- 不要重述天氣原始數值清單，要轉化為穿搭建議。
```

**OpenCC pass:** even with the prompt, Gemma occasionally drifts to simplified or to non-Taiwanese mainland phrasing. After generation:

```python
from opencc import OpenCC
_CC = OpenCC("s2twp")  # simplified → traditional with Taiwan idioms

def clamp_to_toast(text: str) -> str:
    text = _CC.convert(text.strip())
    if len(text) > 200:
        text = text[:197].rstrip() + "…"
    return text
```

The `s2twp` profile is the most thorough — handles `软件→軟體`, `信息→資訊`, etc. If Gemma's output is already traditional, the conversion is mostly idempotent.

### 4.9 Retry strategy (`retry.py`)

```python
import asyncio
from functools import wraps

class Retryable(Exception): pass
class Fatal(Exception): pass

def with_retry(max_attempts: int = 5, base_delay: float = 30.0):
    def deco(fn):
        @wraps(fn)
        async def wrapper(*args, **kwargs):
            last_err = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except Fatal:
                    raise
                except Exception as e:
                    last_err = e
                    if attempt == max_attempts:
                        raise
                    delay = base_delay * (2 ** (attempt - 1))
                    await asyncio.sleep(delay)
            raise last_err
        return wrapper
    return deco
```

**Classification:**

| Error class                                         | Retryable? |
|-----------------------------------------------------|------------|
| `httpx.HTTPStatusError` 5xx                         | yes        |
| `httpx.TimeoutException`, `ConnectError`            | yes        |
| `mcp.McpError` from tool call (transient)           | yes        |
| `RuntimeError` from MAX_TOOL_ROUNDS exceeded        | yes        |
| `httpx.HTTPStatusError` 401/403 (auth)              | **no — Fatal** |
| `httpx.HTTPStatusError` 429 (quota exhausted)       | **no — Fatal** (today's budget is gone) |
| `KeyError` / schema mismatch                        | **no — Fatal** |
| CUDA OOM                                            | **no — Fatal** |

Wrap `run_agentic` with `@with_retry()` at the top level in `run_outfit.py`.

### 4.10 SQLite schema (`db.py`)

```sql
CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    status      TEXT NOT NULL,            -- 'success' | 'failed'
    target_date TEXT NOT NULL,            -- ISO date for tomorrow
    attempts    INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS recommendations (
    rec_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              INTEGER NOT NULL REFERENCES runs(run_id),
    target_date         TEXT NOT NULL,
    text_zhtw           TEXT NOT NULL,
    locations_json      TEXT,             -- JSON list of {key, name}
    weather_json        TEXT,             -- JSON list of forecast dicts
    events_json         TEXT,             -- JSON list of {title, start, end, location}
    notification_sent   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS errors (
    err_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER REFERENCES runs(run_id),
    occurred_at TEXT NOT NULL,
    attempt     INTEGER NOT NULL,
    error_type  TEXT NOT NULL,
    error_msg   TEXT NOT NULL,
    traceback   TEXT
);

CREATE TABLE IF NOT EXISTS location_cache (
    query              TEXT PRIMARY KEY,
    accuweather_key    TEXT NOT NULL,
    canonical_name     TEXT,
    cached_at          TEXT NOT NULL
);
```

---

## 5. Setup

### 5.1 Prerequisites

- Python 3.11+
- Node.js 18+ (for `npx`)
- CUDA 12.x toolkit, recent NVIDIA driver
- ~5 GB disk for Gemma 4 E4B weights (HF cache)

### 5.2 AccuWeather

1. Sign up at https://developer.accuweather.com.
2. Create an app (any name). Free tier: 50 calls/day.
3. Copy the API key into `.env` as `ACCUWEATHER_API_KEY=...`.

### 5.3 Google Cloud OAuth (one-time)

1. Create a project at https://console.cloud.google.com.
2. Enable the **Google Calendar API**.
3. Configure OAuth consent screen: External, add yourself as a test user, scopes include `auth/calendar.readonly` (we only read).
4. Create credentials → OAuth client ID → **Desktop app** type.
5. Download JSON, save as `credentials/gcp_oauth.json`.
6. Run interactive auth once (browser window will open):

   ```powershell
   $env:GOOGLE_OAUTH_CREDENTIALS = "C:\path\to\gemma_outfit\credentials\gcp_oauth.json"
   npx -y @cocal/google-calendar-mcp auth
   ```

   This persists a refresh token. After this, headless cron runs work indefinitely (until token revocation or 6-month dormancy on test mode — promote the OAuth app to "production" status to remove the 7-day token expiry, accepting the unverified-app warning).

### 5.4 Python dependencies

`pyproject.toml`:

```toml
[project]
name = "gemma-outfit"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "torch>=2.4",
    "transformers>=4.50",
    "accelerate",
    "mcp>=1.0",
    "httpx",
    "windows-toasts",
    "opencc-python-reimplemented",
    "tzdata",                    # zoneinfo on Windows
]
```

Custom MCP server has its own `pyproject.toml` with just `mcp[cli]` and `httpx`.

### 5.5 Initial location cache bootstrap (recommended)

Before scheduling, run once interactively to pre-populate:

```python
# scripts/bootstrap_locations.py
import asyncio
from mcp_servers.accuweather.server import search_location
async def main():
    for q in ["Taipei Beitou", "Chungli", "中原大學"]:
        print(await search_location(q))
asyncio.run(main())
```

This costs 3 of the 50 daily AccuWeather calls and saves them on every subsequent run.

### 5.6 Windows Task Scheduler

PowerShell registration (`scripts/register_task.ps1`):

```powershell
$action = New-ScheduledTaskAction `
    -Execute "C:\path\to\python\pythonw.exe" `
    -Argument "-m outfit_agent.run_outfit" `
    -WorkingDirectory "C:\path\to\gemma_outfit"

$trigger = New-ScheduledTaskTrigger -Daily -At 10:00PM

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable:$false `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
    -MultipleInstances IgnoreNew

# Wake-to-run NOT enabled. Run only when logged on (default), do not wake the laptop.
Register-ScheduledTask `
    -TaskName "GemmaOutfitNightly" `
    -Action $action -Trigger $trigger -Settings $settings `
    -Description "Gemma 4 E4B nightly outfit recommendation at 22:00"
```

`pythonw.exe` (not `python.exe`) suppresses the console window. Logging goes to `logs/outfit_YYYY-MM-DD.log`.

---

## 6. Operational notes

**Cold-start budget.** Gemma load ~15–25 s on RTX 5070 from local HF cache. MCP subprocess startup ~1–2 s each. Agentic loop ~10–20 s for 4–6 rounds. Total ~30–50 s. Toast appears around 22:00:30–22:00:50.

**VRAM during run.** ~9.5 GB peak. Don't run heavy GPU work between 21:59 and 22:01. After exit, VRAM returns to baseline. If you want zero risk, the Task Scheduler XML can include a check that no other user processes hold the GPU; usually overkill.

**Token refresh.** `@cocal` handles refresh transparently using the saved token file. If you ever see auth errors in the `errors` table, re-run the one-time auth step in 5.3.

**Quota footprint.** Per night: 1 Calendar `list-events` + 1 `get-current-time` + 1–3 `search_location` (mostly cache hits after week 1) + 1–2 `daily_forecast`. Calendar API quota is 1M/day; AccuWeather is 50/day; we use ≤5/day → 90% safety margin.

**Test users vs production OAuth.** Test mode = 7-day token expiry, headless re-auth not possible → must re-run interactive auth weekly. Production mode = indefinite tokens, but Google shows an "unverified app" warning on first auth (acceptable for personal use). **Promote to production.**

**Daylight saving.** Taiwan doesn't observe DST. `Asia/Taipei` is always +08:00. Non-issue for you, but if you ever travel and your laptop's timezone changes, the 22:00 trigger fires in the new local time. Acceptable.

**Why `pythonw.exe` over `python.exe`.** Suppresses the brief flashing console window at 22:00. Stdout/stderr are still captured to `logs/`.

---

## 7. Testing plan

Build incrementally; don't go straight from zero to scheduled.

**Phase 1 — AccuWeather MCP standalone.**
- Run server in stdio mode, hit it with the MCP Inspector or a small async client script.
- Verify both tools, including unicode queries (`中壢`, `北投`).
- Verify error path: invalid API key → 401, invalid location → empty result.

**Phase 2 — Google Calendar MCP standalone.**
- After OAuth setup, use `@cocal`'s built-in test command or a small client script that calls `list-events` for tomorrow.
- Verify event with location field comes through cleanly.

**Phase 3 — Gemma + 1 MCP.**
- Wire only AccuWeather. Hardcode "tomorrow Beitou + Chungli" in the prompt (no calendar yet). See if Gemma successfully chains `search_location` → `daily_forecast` and produces a zh-TW recommendation.
- This is the riskiest moment for full-agentic-on-E4B. If it fails consistently, that's the signal to pivot to hybrid orchestration (you said fallout is OK — this is what that means).

**Phase 4 — Gemma + both MCPs.**
- Add Calendar. Verify multi-MCP routing in `mcp_clients.py`.
- Test cases: (a) tomorrow has 2 events at different locations, (b) tomorrow has events without location field, (c) tomorrow has no events.

**Phase 5 — Toast + retry + DB.**
- Manual `--dry-run` flag prints to console instead of toast.
- Force a failure (bad API key) and verify backoff timing + final skip.
- Inspect SQLite after each run.

**Phase 6 — Scheduled.**
- Register task at a near-future time (e.g., 22:00 same day if you're testing in the evening).
- Watch Task Scheduler "Last Run Result" + log file.
- Switch trigger to permanent 22:00 daily once stable.

A `--dry-run` flag in `run_outfit.py` is worth the 10 lines: skips the toast call, prints the recommendation to stdout. Useful for ad-hoc inspection without spamming notifications.

---

## 8. Future work / known limitations

**Token budget.** Calendar's `list-events` returns verbose event objects. If you ever expand the workflow (e.g., 7-day forecast, weekly outfit planning), the conversation history grows. E4B has 8K context — fine for now, but worth noting.

**Hybrid orchestration as fallback.** If full agentic on E4B is too unreliable in practice (>30% of nights fail), refactor the orchestrator to deterministic Python: code does Calendar fetch → location lookup → forecast fetch, and Gemma sees only a consolidated context for synthesis. Code change is ~50 lines. Keep this as a documented escape hatch.

**Multi-day planning.** Currently next-day only. Easy to extend to 3-day with `daily_forecast(day=1..3)` and a richer prompt — but 200 chars limits how much you can say.

**Wardrobe grounding.** The recommendation is generic ("長袖加防風外套"). With a small wardrobe DB (`{"jackets": [...], "shirts": [...]}`) injected into the system prompt, recommendations could name specific items you actually own. Out of scope for v1.

**Persistent daemon.** If cold-start ever feels too slow (it shouldn't at 22:00), the alternative is a long-running APScheduler daemon with Gemma resident in VRAM all day. Cost: ~9.5 GB VRAM held continuously, conflicting with PTT pipeline work. Not worth it for one nightly task.

**Vocabulary extension.** Per your existing roadmap, a continued-pretraining pass on Gemma 3 1B for Traditional Mandarin could replace E4B here entirely — much smaller VRAM, better zh-TW idiom. Different project, but the MCP plumbing in this repo transfers directly to that model.

---

## 9. Decisions locked in this spec

| Question                              | Decision                                          |
|---------------------------------------|---------------------------------------------------|
| OS                                    | Windows                                           |
| Notification channel                  | Windows toast, ≤200 chars body                    |
| Calendar scope                        | Tomorrow's events only (Asia/Taipei)              |
| Weather location                      | Per-event location; fallback to Beitou + Chungli  |
| Google Calendar MCP                   | Community `@cocal/google-calendar-mcp` via npx    |
| AccuWeather MCP                       | Custom, ours, in `mcp_servers/accuweather/`       |
| Orchestration                         | Full agentic, `MAX_TOOL_ROUNDS = 6` (FHL pattern) |
| Tool-call format                      | Reuse from existing FHL pipeline                  |
| Gemma load strategy                   | Cold load per run, exit after                     |
| Output language                       | zh-TW with OpenCC `s2twp` post-pass               |
| Retry policy                          | 5 attempts, exponential backoff (30→60→120→240→480 s) |
| Final-failure behavior                | Log to errors table, skip toast, exit silently    |
| Laptop sleep                          | Skip silently; do not wake-to-run                 |
| VRAM during day                       | Released — daytime PTT/research work unaffected   |
