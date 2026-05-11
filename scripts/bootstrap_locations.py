"""Pre-populate AccuWeather location cache for common locations.

Run once interactively to save 3 of the daily 50 API calls on every
subsequent nightly run.

Usage:
    python scripts/bootstrap_locations.py
"""

import asyncio
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(_PROJECT_ROOT / ".env")

from mcp_servers.accuweather.server import search_location


async def main():
    queries = ["Taipei", "Taoyuan", "Beitou", "Zhongli"]
    for q in queries:
        print(f"Searching: {q}")
        try:
            result = await search_location(q)
            print(f"  -> {result}\n")
        except Exception as e:
            print(f"  -> FAILED: {e}\n")
    print("Location cache bootstrapped.")


if __name__ == "__main__":
    asyncio.run(main())
