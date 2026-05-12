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

Specific patterns applied to the OpenWeatherMap and Google Calendar MCP servers in this project.

### 1. OpenWeatherMap Geocoding Pitfalls (learned the hard way)

OpenWeatherMap's geocoding API (`/geo/1.0/direct`) has significant issues with Chinese location names:

```
"北投"  → 陂头 (CN)     ✗ Wrong country entirely
"中壢"  → Nakazato (JP)  ✗ Wrong country entirely
"桃園"  → 延平鄉 (TW)   ✗ Right country, wrong location
```

**Root cause:** The geocoding API treats Chinese queries as global search and often matches mainland China or Japan locations first. Even filtering results by `country == "TW"` doesn't help when the API returns no Taiwan results at all.

**Solution:** Try the query as-is first (works for English), then retry with `,TW` appended to force Taiwan results:

```python
# mcp_servers/openweathermap/server.py
hits = []
for q in (query, f"{query},TW"):
    r = await _client.get(
        f"{BASE}/geo/1.0/direct",
        params={"q": q, "limit": 5, "appid": API_KEY},
    )
    results = r.json()
    tw_hits = [h for h in results if h.get("country") == "TW"]
    if tw_hits:
        hits = tw_hits
        break
```

**Best practice for this project:** Use English names for fallback locations (`"Beitou"`, `"Zhongli"`) — these geocode correctly on the first try. Chinese names from calendar events get the `,TW` fallback.

### 2. OpenWeatherMap Forecast Aggregation (3-hour → daily)

The free-tier 5-day forecast API (`/data/2.5/forecast`) returns 3-hour intervals, not daily summaries. The MCP server aggregates them:

```python
# mcp_servers/openweathermap/server.py
by_date: dict[str, list] = defaultdict(list)
for entry in data["list"]:
    date_str = entry["dt_txt"][:10]
    by_date[date_str].append(entry)

entries = by_date[target_date]
return {
    "temp_min_c": round(min(e["main"]["temp_min"] for e in entries), 1),
    "temp_max_c": round(max(e["main"]["temp_max"] for e in entries), 1),
    "rain_chance": round(max(e.get("pop", 0) * 100 for e in entries)),
    "wind_kmh": round(max(e["wind"]["speed"] * 3.6 for e in entries), 1),
    "humidity": round(sum(e["main"]["humidity"] for e in entries) / len(entries)),
    "condition": dominant_condition,  # most frequent weather description
}
```

**Key conversions:**
- `pop` (probability of precipitation): 0–1 float → multiply by 100 for percentage
- `wind.speed`: m/s → multiply by 3.6 for km/h
- `temp_min`/`temp_max`: already in °C with `units=metric`
- `condition`: most frequent `weather[0]["description"]` across all 3-hour entries

**Why not One Call API 3.0?** It provides daily forecasts directly but requires a separate "One Call by Call" subscription — even the free tier needs explicit enrollment at https://openweathermap.org/price. The 5-day/3-hour API works with any free API key.

### 3. Why We Switched from AccuWeather to OpenWeatherMap

| | AccuWeather | OpenWeatherMap |
|---|---|---|
| Free tier quota | 50 calls/day | Unlimited (forecast endpoint) |
| Location model | Proprietary location keys | lat/lon coordinates |
| Forecast accuracy | District-level keys gave wildly different temps than city-level (北投區: 17–22°C vs 台北市: 20–26°C for the same day) | lat/lon based, consistent with the app |
| Geocoding | Reliable for Taiwan with bilingual fallback | Unreliable for Chinese names without `,TW` suffix |
| API tiers | Free tier returns lower-resolution daily data | Free 3-hour data aggregates to accurate daily |

**The AccuWeather accuracy problem:** AccuWeather assigns different forecast models to district-level vs city-level location keys. 北投區 (key `315073`) returned 17–22°C while 台北市 (key `4-315078_1_AL`) returned 20–26°C for the same day — the AccuWeather app showed the city-level data. This discrepancy made the outfit recommendations unreliable.

### 4. Location Caching (shared pattern)

Both AccuWeather and OpenWeatherMap servers use the same caching pattern — geocoding results are permanent (a city's coordinates never change), so we cache them in SQLite:

```python
CACHE_DB = Path(__file__).parent / "location_cache.sqlite"

@mcp.tool()
async def search_location(query: str) -> dict:
    cached = _cache_get(query)
    if cached:
        return cached  # 0 API calls

    # ... call geocoding API ...
    _cache_put(query, result)
    return result
```

**What gets cached:** Geocoding results (name, lat/lon, country) — these never change.

**What does NOT get cached:** `daily_forecast` results — weather changes daily, must always call the API.

### 5. Google Calendar OAuth (headless nightly runs)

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

### 6. Pre-fetch vs Agentic (why we chose pre-fetch)

This project tried both orchestration modes:

| | Agentic (original) | Pre-fetch (current) |
|---|---|---|
| How | Gemma decides which tools to call each round | Python calls all tools upfront, feeds data to Gemma once |
| Runtime | ~56s (6-7 model rounds) | ~28s (1 model round) |
| Reliability | Occasional tool-name hallucination, argument parsing errors | Deterministic — tools called with exact parameters |
| Batching | Model often called 1 tool/round despite prompting for batching | N/A — all calls sequential in Python (fast, ~1s total) |

**Why pre-fetch wins for this use case:** The tool-calling pattern is identical every night (calendar → locations → forecasts → recommend). There's no decision-making needed about *which* tools to use. Pre-fetch eliminates 5-6 unnecessary model inference rounds.

### 7. Calendar Location → District Extraction

Google Calendar events often have full addresses that weather APIs can't resolve:

```
"北護大•杏一饗生活廣場, 112台灣臺北市北投區明德路365號"
```

We extract the district name with regex before querying weather:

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
"112台灣臺北市北投區明德路365號"  →  "北投區"  ✓
"320台灣桃園市中壢區中北路200號"  →  "中壢區"  ✓
"北投區溫泉路"                    →  "北投區"  ✓ (fallback pattern)
"Taipei 101"                      →  "Taipei 101" (no match, passed as-is)
```

### 8. Credential Security (lessons from this project)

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

### 9. Fallback Locations (when calendar has no events)

When tomorrow has no events (or events have no location field), the orchestrator still needs to query weather somewhere useful:

```python
# outfit_agent/orchestrator.py
if not locations_to_query:
    locations_to_query = list(FALLBACK_LOCATIONS)  # ["Beitou", "Zhongli"]
```

`FALLBACK_LOCATIONS` in `outfit_agent/locations.py` represents the user's common commute locations. English names are used because OpenWeatherMap's geocoding handles them most reliably (see Pattern 1).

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
  ├── OpenWeatherMap MCP (custom server)
  │     ├── httpx → api.openweathermap.org
  │     └── location_cache.sqlite (cached geocoding results)
  │
  └── Orchestrator
        ├── run_prefetch() — production path
        │     1. Fetch calendar events
        │     2. Extract districts from locations
        │     3. Geocode each district via OpenWeatherMap
        │     4. Fetch 3-hour forecasts, aggregate to daily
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
| OpenWeatherMap over AccuWeather | AccuWeather district-level forecasts were inaccurate; OWM lat/lon model is consistent |
| Pre-fetch over agentic | 28s vs 56s; small model unreliable at tool formatting |
| SQLite geocoding cache | Coordinates never change; saves API calls on every run |
| English fallback locations | OpenWeatherMap geocoding unreliable for Chinese names without `,TW` |
| Regex district extraction | Calendar addresses are too specific for weather APIs |
| stdio transport | Local-only, no network exposure, subprocess lifecycle management |
| No thinking mode | Gemma 4 E4B thinking consumed all token budget; removing it: 2.2min → 23s |

### File Map

| File | Role in MCP architecture |
|---|---|
| `mcp_servers/google_calendar/server.py` | MCP server: Google Calendar tools |
| `mcp_servers/openweathermap/server.py` | MCP server: weather geocoding + forecast + cache |
| `mcp_servers/accuweather/server.py` | MCP server: (deprecated, kept for reference) |
| `outfit_agent/mcp_clients.py` | MCP client: spawns servers, manages sessions |
| `outfit_agent/orchestrator.py` | Consumes MCP tools via pre-fetch or agentic loop |
| `outfit_agent/gemma_client.py` | LLM inference (not MCP, but the consumer of MCP data) |
