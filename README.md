# Gemma Outfit — Nightly Outfit Recommender

A fully local, automated outfit recommendation system that runs nightly on Windows. It fetches tomorrow's calendar events and weather forecasts via MCP (Model Context Protocol) servers, feeds them to a locally-hosted **Gemma 4 E4B** model (int4 quantized), and delivers a concise outfit suggestion as a Windows toast notification.

```
┌─────────────────────────────────────────────────────────────────┐
│                    Windows Task Scheduler                       │
│                    (daily 22:00 trigger)                        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                     run_outfit.py                               │
│              (entry point, retry, logging)                      │
└──────────────────────────┬──────────────────────────────────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
┌──────────────────────┐  ┌──────────────────────────┐
│   mcp_clients.py     │  │    gemma_client.py       │
│  (spawn MCP servers) │  │ (load Gemma 4 E4B int4)  │
└───┬──────────┬───────┘  └──────────────┬───────────┘
    │          │                         │
    ▼          ▼                         │
┌────────┐ ┌───────────┐                 │
│ Google │ │AccuWeath- │                 │
│Calendar│ │er MCP     │                 │
│  MCP   │ │(custom)   │                 │
└───┬────┘ └────┬──────┘                 │
    │           │                        │
    └─────┬─────┘                        │
          ▼                              │
┌─────────────────────────────────────────────────────────────────┐
│                      orchestrator.py                            │
│         (pre-fetch data → build prompt → single-shot LLM call)  │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
              ┌────────────┴────────────┐
              ▼                         ▼
┌──────────────────────┐  ┌──────────────────────┐
│   postprocess.py     │  │     notifier.py      │
│ (s2twp, ≤200 chars)  │  │  (Windows toast)     │
└──────────────────────┘  └──────────────────────┘
              │
              ▼
┌──────────────────────┐
│       db.py          │
│ (SQLite run logging) │
└──────────────────────┘
```

## Architecture

### Two Orchestration Modes

The system implements two orchestration strategies in `orchestrator.py`:

#### 1. Pre-fetch Mode (primary) — `run_prefetch()`

The production path. All external data is gathered in Python code *before* the model is invoked:

```
Python code calls:
  1. gcal.list-events(tomorrow)         → calendar events
  2. wx.search_location(each location)  → AccuWeather location keys
  3. wx.daily_forecast(each key)        → weather forecasts

All results formatted into a single user prompt → one Gemma generation call → done
```

- **~28 seconds** end-to-end (15s model load + 5s MCP startup + 1s API calls + 7s generation)
- Deterministic tool execution — no model hallucination of tool names or arguments
- Single model round = minimal VRAM pressure and token budget

#### 2. Agentic Mode (fallback) — `run_agentic()`

The model autonomously decides which tools to call and in what order, using Gemma's native tool-calling format (`<|tool_call>call:name{args}<tool_call|>`). A routing table maps prefixed tool names (e.g., `gcal__list-events`) to the correct MCP session.

- Multi-round loop, up to `MAX_TOOL_ROUNDS` (10) iterations
- Model generates tool calls → Python executes them → results fed back → repeat
- Kept as fallback; not used in production due to higher latency (~56s) and occasional tool-call parsing failures

### MCP Tool Execution

The system uses the [Model Context Protocol](https://modelcontextprotocol.io/) to communicate with external services. Each MCP server runs as a subprocess connected via stdio:

| MCP Server | Transport | Tools | Source |
|---|---|---|---|
| Google Calendar | `python -m mcp_servers.google_calendar.server` | `list_events`, `get_current_time` | Custom (in-repo) |
| AccuWeather | `python -m mcp_servers.accuweather.server` | `search_location`, `daily_forecast` | Custom (in-repo) |

Both servers are custom-built using `FastMCP` and Google's official `google-api-python-client` / AccuWeather REST API directly — no third-party MCP packages. Credentials never leave your machine.

**Lifecycle:** `mcp_clients.py` spawns both servers via `StdioServerParameters`, initializes `ClientSession` objects, and manages their lifecycle through `AsyncExitStack`. In agentic mode, `aggregate_tools()` also collects tool schemas and builds a routing table with `gcal__` / `accuweather__` prefixes.

### Gemma 4 E4B Integration

`gemma_client.py` loads the model with:
- **int4 NF4 quantization** via BitsAndBytes — reduces Linear layer weights to 4-bit
- **~8.9 GB VRAM** (architectural floor: the 5.3 GB `embed_tokens_per_layer` is `nn.Embedding`, not quantizable)
- **Greedy decoding** (`do_sample=False`) for reproducibility
- `AutoModelForImageTextToText` (Gemma 4 is multimodal, though only text is used here)

Response parsing:
- `extract_tool_calls()` — parses Gemma's native `<|tool_call>call:name{args}<tool_call|>` format with fallback regex
- `clean_response()` — strips thinking blocks, tool calls, special tokens, and turn markers

### Google Calendar MCP Server

Custom MCP server (`mcp_servers/google_calendar/server.py`) built with `FastMCP` and Google's official `google-api-python-client`:

- **`list_events(calendarId, timeMin, timeMax, timeZone)`** — fetches events in a time range, returns summary, start/end, location, and description.
- **`get_current_time(timeZone)`** — returns current datetime in the specified timezone.
- **Auth**: uses `google-auth-oauthlib` for OAuth2 (calendar read-only scope). Token stored locally at `credentials/gcal_token.json`. Run `--auth` flag once for interactive browser sign-in.

### AccuWeather MCP Server

Custom MCP server (`mcp_servers/accuweather/server.py`) built with `FastMCP`:

- **`search_location(query)`** — searches AccuWeather's Taiwan city endpoint. Tries `en-us` first, then `zh-tw` fallback for Chinese queries. Results cached in `location_cache.sqlite` to conserve the free-tier 50 calls/day limit.
- **`daily_forecast(location_key, day)`** — fetches 5-day forecast and extracts: temperature range, condition text, rain probability, wind speed, humidity.

### Location Extraction

Calendar events often contain full addresses (e.g., `"北護大•杏一饗生活廣場, 112台灣臺北市北投區明德路365號"`) that AccuWeather cannot resolve. The orchestrator uses regex to extract the district name (`"北投區"`) from Taiwanese addresses before querying weather. Falls back to `FALLBACK_LOCATIONS` if no district is found or no events have locations.

### Postprocessing

`postprocess.py` applies two transforms before toast delivery:
1. **Simplified → Traditional Chinese** conversion via OpenCC (`s2twp` profile, Taiwan phrases)
2. **Clamp to 200 characters** (Windows toast body limit), truncating with `…` if needed

### Retry & Error Handling

`retry.py` provides a `@with_retry` decorator with exponential backoff:
- Up to 5 attempts, starting at 30s delay (30s → 60s → 120s → 240s)
- `Fatal` exceptions bypass retry (e.g., credential errors)
- On failure: errors logged to SQLite, CUDA memory explicitly freed (`gc.collect()` + `torch.cuda.empty_cache()`)

### Database

`db.py` manages an SQLite database (`data/outfit_log.sqlite`) with three tables:

| Table | Purpose |
|---|---|
| `runs` | Tracks each execution: start/end time, status, target date, attempt count |
| `recommendations` | Stores generated outfit text, with optional JSON for locations/weather/events |
| `errors` | Records each failure: error type, message, full traceback |

## Project Structure

```
gemma_outfit/
├── outfit_agent/                  # Core application
│   ├── run_outfit.py              # Entry point (asyncio.run)
│   ├── orchestrator.py            # Pre-fetch + agentic orchestration
│   ├── gemma_client.py            # Gemma 4 E4B model loading & inference
│   ├── mcp_clients.py             # MCP server lifecycle & tool aggregation
│   ├── prompts.py                 # System/user prompts (zh-TW)
│   ├── config.py                  # Paths, API keys, tuning constants
│   ├── locations.py               # Fallback locations (北投, 中壢)
│   ├── notifier.py                # Windows toast notifications
│   ├── postprocess.py             # OpenCC s2twp + character clamping
│   ├── db.py                      # SQLite logging (runs, recommendations, errors)
│   └── retry.py                   # Exponential backoff decorator
│
├── mcp_servers/
│   ├── google_calendar/
│   │   ├── server.py              # FastMCP server (list events, get time)
│   │   └── pyproject.toml
│   └── accuweather/
│       ├── server.py              # FastMCP server (search + forecast)
│       ├── location_cache.sqlite  # Cached location keys
│       └── pyproject.toml
│
├── scripts/
│   ├── register_task.ps1          # Register Windows Task Scheduler job
│   ├── dry_run.ps1                # Manual test (no toast)
│   ├── one_time_auth.ps1          # Google OAuth interactive setup
│   ├── bootstrap_locations.py     # Pre-populate location cache
│   └── check_vram*.py             # VRAM analysis utilities
│
├── skills/
│   ├── mcp-skills.md              # MCP patterns guide (general + this repo)
│   └── gemma4-tools-skills.md     # Gemma 4 tool-calling reference & pitfalls
│
├── credentials/                   # OAuth tokens (gitignored)
├── data/                          # SQLite database (gitignored)
├── logs/                          # Daily log files (gitignored)
├── .env                           # API keys (gitignored)
├── .env.example
├── pyproject.toml
└── .gitignore
```

## Setup

### Prerequisites

- Windows 10/11
- Python 3.11+
- NVIDIA GPU with ≥10 GB VRAM (RTX 3080 or better)
- [Gemma 4 E4B](https://huggingface.co/google/gemma-4-4b-it) model downloaded locally

### Installation

```powershell
# Clone and install dependencies
pip install -e .

# Copy and fill in API keys
copy .env.example .env
# Edit .env with your AccuWeather API key and model path
```

### Google Calendar OAuth (one-time)

```powershell
.\scripts\one_time_auth.ps1
# Follow the browser prompt to sign in
```

### Bootstrap Location Cache (optional)

```powershell
python scripts/bootstrap_locations.py
# Saves 3 API calls per nightly run
```

### Test

```powershell
.\scripts\dry_run.ps1
# Prints recommendation to console without sending toast
```

### Register Nightly Task

```powershell
# Run as Administrator
.\scripts\register_task.ps1
# Creates "GemmaOutfitNightly" — daily at 22:00
```

## Configuration

All constants in `outfit_agent/config.py`:

| Constant | Default | Description |
|---|---|---|
| `GEMMA_MODEL_PATH` | `C:\vscode\nlp\Gemma4\gemma4_e4b_model` | Local model directory |
| `TIMEZONE` | `Asia/Taipei` | Timezone for date calculations |
| `MAX_TOOL_ROUNDS` | `10` | Max agentic loop iterations (fallback mode only) |
| `MAX_TOAST_CHARS` | `200` | Windows toast body character limit |
| `MAX_RETRY_ATTEMPTS` | `5` | Retry count on failure |
| `RETRY_BASE_DELAY` | `30.0` | Initial retry delay in seconds |

## Skills / Reference Docs

The `skills/` directory contains detailed guides distilled from building this project:

| Document | Covers |
|---|---|
| [`mcp-skills.md`](skills/mcp-skills.md) | MCP protocol concepts, building servers with FastMCP, client lifecycle, and patterns specific to AccuWeather + Google Calendar (caching, OAuth, bilingual search, address normalization, credential security) |
| [`gemma4-tools-skills.md`](skills/gemma4-tools-skills.md) | Gemma 4 tool-calling format, the correct multi-turn message structure (5 critical rules), output parsing, thinking mode tradeoffs, performance tips, and a common mistakes table |

## Performance

Benchmarked on **NVIDIA RTX 5070 Ti (12 GB VRAM)**:

| Metric | Value |
|---|---|
| Total runtime (pre-fetch) | ~23s |
| Model load time | ~15s |
| MCP startup | ~4s |
| API calls (calendar + weather) | ~2s |
| Model generation | ~2-3s |
| VRAM usage | 8.9 GB (int4 NF4) |
