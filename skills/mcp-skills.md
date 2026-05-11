# MCP Skills Reference

A guide to building and consuming MCP (Model Context Protocol) servers — general patterns first, then this repo as a worked example.

---

## Part 1: General MCP Concepts

### What is MCP?

MCP is a protocol for connecting AI models to external tools and data sources. It defines a standard way for a **client** (your application) to communicate with a **server** (a tool provider) over a transport layer.

```
┌──────────┐    stdio / SSE     ┌──────────────┐
│  Client  │ ◄──────────────── │  MCP Server  │
│ (your app)│ ────────────────► │ (tool provider)│
└──────────┘   JSON-RPC msgs    └──────────────┘
```

### Core Abstractions

| Concept | Description |
|---|---|
| **Server** | Exposes tools (functions) that clients can call |
| **Client** | Discovers and invokes tools on servers |
| **Tool** | A typed function with name, description, and input schema |
| **Transport** | Communication channel — `stdio` (subprocess) or `SSE` (HTTP) |
| **Session** | A stateful connection between client and server |

### Transport: stdio vs SSE

| Transport | How it works | Best for |
|---|---|---|
| **stdio** | Server runs as a subprocess; messages via stdin/stdout | Local tools, privacy, no network overhead |
| **SSE** | Server runs as HTTP service; messages via Server-Sent Events | Remote/shared tools, multi-client |

For local-first applications (like this repo), **stdio** is preferred — no network exposure, no ports to manage, server lifecycle tied to client.

---

## Part 2: Building an MCP Server with FastMCP

### Minimal Server

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("my-server")

@mcp.tool()
async def hello(name: str) -> str:
    """Greet someone by name."""
    return f"Hello, {name}!"

if __name__ == "__main__":
    mcp.run(transport="stdio")
```

Run it: `python -m my_server`

### Adding Type Annotations

Use `Annotated` to provide parameter descriptions that clients can display:

```python
from typing import Annotated

@mcp.tool()
async def search(
    query: Annotated[str, "Search term in any language"],
    limit: Annotated[int, "Max results to return"] = 10,
) -> dict:
    """Search for items matching the query."""
    ...
```

### Return Types

Tools can return:
- `str` — plain text
- `dict` / `list` — auto-serialized to JSON
- Complex objects — implement `__str__` or return as dict

### Error Handling

Return errors as data (not exceptions) so the client can handle them gracefully:

```python
@mcp.tool()
async def risky_operation(id: str) -> dict:
    try:
        result = await do_something(id)
        return {"status": "ok", "data": result}
    except NotFoundError:
        return {"error": f"Item '{id}' not found"}
```

---

## Part 3: Building an MCP Client

### Spawning a Server

```python
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from contextlib import AsyncExitStack

async def main():
    stack = AsyncExitStack()

    params = StdioServerParameters(
        command="python",
        args=["-m", "my_server"],
        env={"API_KEY": "..."},  # pass config via env vars
    )

    reader, writer = await stack.enter_async_context(stdio_client(params))
    session = await stack.enter_async_context(ClientSession(reader, writer))
    await session.initialize()

    # Now you can call tools
    result = await session.call_tool("hello", {"name": "World"})
    print(result.content[0].text)  # "Hello, World!"
```

### Discovering Tools

```python
tools = await session.list_tools()
for t in tools.tools:
    print(f"{t.name}: {t.description}")
    print(f"  params: {t.inputSchema}")
```

### Multi-Server Architecture

When consuming multiple MCP servers, prefix tool names to avoid collisions:

```python
routing = {}
for t in gcal_tools.tools:
    prefixed = f"gcal__{t.name}"
    routing[prefixed] = (gcal_session, t.name)

for t in weather_tools.tools:
    prefixed = f"weather__{t.name}"
    routing[prefixed] = (weather_session, t.name)
```

Then dispatch by prefix:

```python
session, real_name = routing[tool_call_name]
result = await session.call_tool(real_name, arguments)
```

---

## Part 4: Patterns Used in This Repo

Specific patterns applied to the AccuWeather and Google Calendar MCP servers in this project.

### 1. AccuWeather Location Caching (50 calls/day limit)

AccuWeather's free tier allows only 50 API calls per day. Since location keys never change (北投 is always key `"315078"`), we cache them in SQLite to avoid wasting quota:

```python
# mcp_servers/accuweather/server.py
CACHE_DB = Path(__file__).parent / "location_cache.sqlite"

@mcp.tool()
async def search_location(query: str) -> dict:
    cached = _cache_get(query)
    if cached:
        return cached  # 0 API calls — key is permanent

    # Only hits AccuWeather API on first-ever lookup for this query
    hits = await _call_accuweather_search(query)
    _cache_put(query, hits[0])
    return hits[0]
```

**What gets cached:** `search_location` results (location key, name, lat/lon) — these never change.

**What does NOT get cached:** `daily_forecast` results — weather changes daily, must always call the API.

**Quota math:** 2 forecasts/night (北投 + 中壢) = 2 API calls/day. Location lookups are free after first run. Well within the 50/day limit.

### 2. Google Calendar OAuth (headless nightly runs)

The Calendar MCP server must authenticate with Google. Challenge: the nightly Task Scheduler run is headless (no browser). Solution: separate one-time interactive auth from runtime token refresh.

```python
# mcp_servers/google_calendar/server.py
SCOPES = ["https://www.googleapis.com/auth/calendar.readonly"]

def _get_credentials() -> Credentials:
    """Load token from disk, refresh if expired. No browser needed."""
    creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        TOKEN_PATH.write_text(creds.to_json())
    return creds

def _run_auth_flow():
    """One-time interactive auth — opens browser, saves refresh token."""
    flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRETS, SCOPES)
    creds = flow.run_local_server(port=0)
    TOKEN_PATH.write_text(creds.to_json())
```

**Key points for this project:**
- `calendar.readonly` scope — outfit recommender only reads events, never modifies them
- Token stored at `credentials/gcal_token.json` (gitignored)
- Client secrets at `credentials/gcp_oauth.json` (from GCP Console, also gitignored)
- Auth script: `scripts/one_time_auth.ps1` — run once after fresh setup
- Runtime: token auto-refreshes via refresh_token, no user interaction needed

### 3. Pre-fetch vs Agentic (why we chose pre-fetch)

This project tried both orchestration modes:

| | Agentic (original) | Pre-fetch (current) |
|---|---|---|
| How | Gemma decides which tools to call each round | Python calls all tools upfront, feeds data to Gemma once |
| Runtime | ~56s (6-7 model rounds) | ~23s (1 model round) |
| Reliability | Occasional tool-name hallucination, argument parsing errors | Deterministic — tools called with exact parameters |
| Batching | Model often called 1 tool/round despite prompting for batching | N/A — all calls sequential in Python (fast, ~1s total) |

**Why pre-fetch wins for this use case:** The tool-calling pattern is identical every night (calendar → locations → forecasts → recommend). There's no decision-making needed about *which* tools to use. Pre-fetch eliminates 5-6 unnecessary model inference rounds.

### 4. Calendar Location → AccuWeather District Extraction

Google Calendar events often have full addresses that AccuWeather can't resolve:

```
"北護大•杏一饗生活廣場, 112台灣臺北市北投區明德路365號"
```

AccuWeather needs a district name like `"北投區"`. We extract it with regex before querying weather:

```python
# outfit_agent/orchestrator.py
_DISTRICT_RE = re.compile(r"(?<=[市縣])([一-鿿]{1,3}區)")      # after 市 or 縣
_DISTRICT_FALLBACK = re.compile(r"([一-鿿]{2,3}區)")            # standalone district

def _extract_district(location: str) -> str:
    m = _DISTRICT_RE.search(location)
    if not m:
        m = _DISTRICT_FALLBACK.search(location)
    return m.group(1) if m else location
```

```
"112台灣臺北市北投區明德路365號"  →  "北投區"  ✓ AccuWeather resolves this
"320台灣桃園市中壢區中北路200號"  →  "中壢區"  ✓
"北投區溫泉路"                    →  "北投區"  ✓ (fallback pattern)
"Taipei 101"                      →  "Taipei 101" (no match, passed as-is)
```

### 5. AccuWeather Bilingual Search (en-us → zh-tw fallback)

AccuWeather's `/cities/TW/search` endpoint works better with English names, but calendar events contain Chinese. Solution: try English first, fall back to Chinese:

```python
# mcp_servers/accuweather/server.py
@mcp.tool()
async def search_location(query: str) -> dict:
    for lang in ("en-us", "zh-tw"):
        r = await _client.get(
            f"{BASE}/locations/v1/cities/TW/search",
            params={"apikey": API_KEY, "q": query, "language": lang, "alias": "Always"},
        )
        hits = r.json()
        if hits:
            break
```

**Why this order:**
- `"Beitou"` → found in en-us (first try)
- `"北投區"` → not found in en-us, found in zh-tw (second try)
- `alias=Always` enables matching romanized alternate names

### 6. Credential Security (lessons from this project)

We originally used `npx -y @cocal/google-calendar-mcp` — a third-party npm package that handled our Google OAuth tokens. This meant:
- Unknown code had access to our calendar credentials
- Token stored in an unknown location (npm cache somewhere)
- Required Node.js + npm at runtime

**What we did:** Replaced it with a custom Python MCP server using Google's official SDK. Now:

| Concern | Solution |
|---|---|
| Who handles my OAuth token? | Only `google-auth-oauthlib` (Google's official library) |
| Where is my token stored? | `credentials/gcal_token.json` (you control it, gitignored) |
| What can the token access? | `calendar.readonly` only — cannot modify or delete events |
| Runtime dependencies | Pure Python, no Node.js/npm needed |

### 7. Fallback Locations (when calendar has no events)

When tomorrow has no events (or events have no location field), the orchestrator still needs to query weather somewhere useful:

```python
# outfit_agent/orchestrator.py
if not locations_to_query:
    locations_to_query = list(FALLBACK_LOCATIONS)  # ["北投", "中壢"]
```

`FALLBACK_LOCATIONS` in `outfit_agent/locations.py` represents the user's common commute locations. This ensures the system always produces a weather-aware recommendation, even on days with no scheduled events.

---

## Part 5: This Repo as Worked Example

### Architecture

```
run_outfit.py (entry point)
  │
  ├── GemmaClient (local LLM, int4 quantized)
  │
  ├── Google Calendar MCP (custom server)
  │     └── google-api-python-client → googleapis.com
  │
  ├── AccuWeather MCP (custom server)
  │     ├── httpx → dataservice.accuweather.com
  │     └── location_cache.sqlite (avoid repeat lookups)
  │
  └── Orchestrator
        ├── run_prefetch() — production path
        │     1. Fetch calendar events
        │     2. Extract districts from locations
        │     3. Search AccuWeather for each district
        │     4. Fetch weather forecasts
        │     5. Format all data into one prompt
        │     6. Single LLM generation → outfit recommendation
        │
        └── run_agentic() — fallback path
              Multi-round LLM loop with tool calling
```

### Decisions & Rationale

| Decision | Why |
|---|---|
| Custom MCP servers (not npm packages) | Full control over credentials, no third-party trust |
| Pre-fetch over agentic | 23s vs 56s; small model unreliable at tool formatting |
| SQLite location cache | AccuWeather free tier = 50 calls/day; locations are permanent |
| Regex district extraction | Calendar addresses are too specific for weather APIs |
| stdio transport | Local-only, no network exposure, subprocess lifecycle management |
| No thinking mode | Gemma 4 E4B thinking consumed all token budget; removing it: 2.2min → 23s |

### File Map

| File | Role in MCP architecture |
|---|---|
| `mcp_servers/google_calendar/server.py` | MCP server: Google Calendar tools |
| `mcp_servers/accuweather/server.py` | MCP server: weather tools + cache |
| `outfit_agent/mcp_clients.py` | MCP client: spawns servers, manages sessions |
| `outfit_agent/orchestrator.py` | Consumes MCP tools via pre-fetch or agentic loop |
| `outfit_agent/gemma_client.py` | LLM inference (not MCP, but the consumer of MCP data) |
