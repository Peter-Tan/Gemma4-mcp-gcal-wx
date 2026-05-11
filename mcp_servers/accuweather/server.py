import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import httpx
from mcp.server.fastmcp import FastMCP

API_KEY = os.environ.get("ACCUWEATHER_API_KEY", "")
BASE = "https://dataservice.accuweather.com"
CACHE_DB = Path(__file__).parent / "location_cache.sqlite"

mcp = FastMCP("accuweather")
_client = httpx.AsyncClient(timeout=15.0)


def _init_cache() -> None:
    conn = sqlite3.connect(str(CACHE_DB))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS location_cache ("
        "  query            TEXT PRIMARY KEY,"
        "  accuweather_key  TEXT NOT NULL,"
        "  canonical_name   TEXT,"
        "  country          TEXT,"
        "  lat              REAL,"
        "  lon              REAL,"
        "  cached_at        TEXT NOT NULL"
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
            "key": row["accuweather_key"],
            "name": row["canonical_name"],
            "country": row["country"],
            "lat": row["lat"],
            "lon": row["lon"],
        }
    return None


def _cache_put(query: str, data: dict) -> None:
    conn = sqlite3.connect(str(CACHE_DB))
    conn.execute(
        "INSERT OR REPLACE INTO location_cache "
        "(query, accuweather_key, canonical_name, country, lat, lon, cached_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            query.lower(),
            data["key"],
            data["name"],
            data.get("country"),
            data.get("lat"),
            data.get("lon"),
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
    """Search AccuWeather location key by name. Returns the first match. Results are cached."""
    cached = _cache_get(query)
    if cached:
        return cached

    hits = []
    for lang in ("en-us", "zh-tw"):
        r = await _client.get(
            f"{BASE}/locations/v1/cities/TW/search",
            params={"apikey": API_KEY, "q": query, "language": lang, "alias": "Always"},
        )
        r.raise_for_status()
        hits = r.json()
        if hits:
            break
    if not hits:
        return {"error": f"No location found for '{query}'"}
    h = hits[0]
    result = {
        "key": h["Key"],
        "name": h["LocalizedName"],
        "country": h["Country"]["ID"],
        "lat": h["GeoPosition"]["Latitude"],
        "lon": h["GeoPosition"]["Longitude"],
    }
    _cache_put(query, result)
    return result


@mcp.tool()
async def daily_forecast(
    location_key: Annotated[str, "AccuWeather location key from search_location"],
    day: Annotated[int, "Day offset: 0=today, 1=tomorrow"] = 1,
) -> dict:
    """Get the daily forecast for a location, condensed to the fields we need."""
    r = await _client.get(
        f"{BASE}/forecasts/v1/daily/5day/{location_key}",
        params={
            "apikey": API_KEY,
            "metric": "true",
            "details": "true",
            "language": "zh-tw",
        },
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
