import os
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import httpx
from mcp.server.fastmcp import FastMCP

API_KEY = os.environ.get("OPENWEATHERMAP_API_KEY", "")
BASE = "https://api.openweathermap.org"
CACHE_DB = Path(__file__).parent / "location_cache.sqlite"

mcp = FastMCP("openweathermap")
_client = httpx.AsyncClient(timeout=15.0)


def _init_cache() -> None:
    conn = sqlite3.connect(str(CACHE_DB))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS location_cache ("
        "  query       TEXT PRIMARY KEY,"
        "  name        TEXT NOT NULL,"
        "  country     TEXT,"
        "  lat         REAL NOT NULL,"
        "  lon         REAL NOT NULL,"
        "  cached_at   TEXT NOT NULL"
        ")"
    )
    conn.commit()
    conn.close()


def _cache_get(query: str) -> dict | None:
    conn = sqlite3.connect(str(CACHE_DB))
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM location_cache WHERE query = ?", (query.lower(),)
    ).fetchone()
    conn.close()
    if row:
        return {
            "key": f'{row["lat"]},{row["lon"]}',
            "name": row["name"],
            "country": row["country"],
            "lat": row["lat"],
            "lon": row["lon"],
        }
    return None


def _cache_put(query: str, data: dict) -> None:
    conn = sqlite3.connect(str(CACHE_DB))
    conn.execute(
        "INSERT OR REPLACE INTO location_cache "
        "(query, name, country, lat, lon, cached_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            query.lower(),
            data["name"],
            data.get("country"),
            data["lat"],
            data["lon"],
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    conn.close()


_init_cache()


@mcp.tool()
async def search_location(
    query: Annotated[str, "City or area name in any language"],
) -> dict:
    """Search location by name using OpenWeatherMap geocoding. Results are cached."""
    cached = _cache_get(query)
    if cached:
        return cached

    hits = []
    for q in (query, f"{query},TW"):
        r = await _client.get(
            f"{BASE}/geo/1.0/direct",
            params={"q": q, "limit": 5, "appid": API_KEY},
        )
        r.raise_for_status()
        results = r.json()
        tw_hits = [h for h in results if h.get("country") == "TW"]
        if tw_hits:
            hits = tw_hits
            break

    if not hits:
        return {"error": f"No location found for '{query}'"}

    h = hits[0]
    result = {
        "key": f'{h["lat"]},{h["lon"]}',
        "name": h.get("local_names", {}).get("zh", h["name"]),
        "country": h.get("country"),
        "lat": h["lat"],
        "lon": h["lon"],
    }
    _cache_put(query, result)
    return result


@mcp.tool()
async def daily_forecast(
    location_key: Annotated[str, "lat,lon string from search_location"],
    day: Annotated[int, "Day offset: 0=today, 1=tomorrow"] = 1,
) -> dict:
    """Get daily forecast by aggregating 5-day/3-hour forecast data."""
    lat, lon = location_key.split(",")
    r = await _client.get(
        f"{BASE}/data/2.5/forecast",
        params={
            "lat": lat,
            "lon": lon,
            "appid": API_KEY,
            "units": "metric",
            "lang": "zh_tw",
        },
    )
    r.raise_for_status()
    data = r.json()

    by_date: dict[str, list] = defaultdict(list)
    for entry in data["list"]:
        date_str = entry["dt_txt"][:10]
        by_date[date_str].append(entry)

    sorted_dates = sorted(by_date.keys())
    if day >= len(sorted_dates):
        day = len(sorted_dates) - 1
    target_date = sorted_dates[day]
    entries = by_date[target_date]

    temp_mins = [e["main"]["temp_min"] for e in entries]
    temp_maxs = [e["main"]["temp_max"] for e in entries]
    humidities = [e["main"]["humidity"] for e in entries]
    wind_speeds = [e["wind"]["speed"] * 3.6 for e in entries]
    rain_pops = [e.get("pop", 0) * 100 for e in entries]

    condition_counts: dict[str, int] = {}
    for e in entries:
        desc = e["weather"][0]["description"]
        condition_counts[desc] = condition_counts.get(desc, 0) + 1
    dominant_condition = max(condition_counts, key=condition_counts.get)

    return {
        "date": target_date,
        "temp_min_c": round(min(temp_mins), 1),
        "temp_max_c": round(max(temp_maxs), 1),
        "condition": dominant_condition,
        "rain_chance": round(max(rain_pops)),
        "wind_kmh": round(max(wind_speeds), 1),
        "humidity": round(sum(humidities) / len(humidities)),
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
