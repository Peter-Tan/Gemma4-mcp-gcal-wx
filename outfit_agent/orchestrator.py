import json
import logging
import re
from datetime import datetime

from mcp import ClientSession

from outfit_agent.config import MAX_TOOL_ROUNDS, TIMEZONE
from outfit_agent.gemma_client import GemmaClient, extract_tool_calls, clean_response
from outfit_agent.locations import FALLBACK_LOCATIONS

log = logging.getLogger(__name__)

_DISTRICT_RE = re.compile(r"(?<=[市縣])([一-鿿]{1,3}區)")
_DISTRICT_FALLBACK = re.compile(r"([一-鿿]{2,3}區)")


def _extract_district(location: str) -> str:
    """Extract district name from a Taiwanese address string."""
    m = _DISTRICT_RE.search(location)
    if not m:
        m = _DISTRICT_FALLBACK.search(location)
    return m.group(1) if m else location


async def _call_tool(session: ClientSession, name: str, args: dict) -> str:
    result = await session.call_tool(name, args)
    return result.content[0].text if result.content else "{}"


async def run_prefetch(
    gemma: GemmaClient,
    gcal: ClientSession,
    wx: ClientSession,
    system_prompt: str,
    target_date: str,
) -> str:
    log.info("Pre-fetching: calendar events for %s", target_date)
    events_raw = await _call_tool(gcal, "list_events", {
        "calendarId": "primary",
        "timeMin": f"{target_date}T00:00:00",
        "timeMax": f"{target_date}T23:59:59",
        "timeZone": TIMEZONE,
    })
    log.info("Events: %.200s", events_raw)

    events_data = json.loads(events_raw)
    events = events_data.get("events", [])

    locations_to_query = []
    if events:
        for ev in events:
            loc = ev.get("location", "")
            if loc:
                district = _extract_district(loc)
                if district not in locations_to_query:
                    locations_to_query.append(district)
    if not locations_to_query:
        locations_to_query = list(FALLBACK_LOCATIONS)

    log.info("Pre-fetching: weather for %s", locations_to_query)
    forecasts = {}
    for loc_name in locations_to_query:
        search_raw = await _call_tool(wx, "search_location", {"query": loc_name})
        search = json.loads(search_raw)
        if "error" in search:
            log.warning("Location search failed for %s: %s", loc_name, search["error"])
            continue
        loc_key = search["key"]
        display_name = search.get("name", loc_name)

        fc_raw = await _call_tool(wx, "daily_forecast", {"location_key": loc_key, "day": 1})
        forecasts[display_name] = json.loads(fc_raw)
        log.info("Forecast for %s: %.200s", display_name, fc_raw)

    events_summary = "無行程" if not events else "\n".join(
        f"- {ev.get('summary', '(無標題)')} ({ev.get('start', {}).get('dateTime', '?')})"
        + (f" 地點：{ev['location']}" if ev.get("location") else "")
        for ev in events
    )

    forecast_lines = []
    for name, fc in forecasts.items():
        forecast_lines.append(
            f"- {name}：{fc['temp_min_c']}–{fc['temp_max_c']}°C，"
            f"{fc['condition']}，降雨 {fc['rain_chance']}%，"
            f"風速 {fc['wind_kmh']} km/h，濕度 {fc.get('humidity', '?')}%"
        )

    target_dt = datetime.strptime(target_date, "%Y-%m-%d")
    weekday_zh = ["一", "二", "三", "四", "五", "六", "日"][target_dt.weekday()]

    user_prompt = (
        f"日期：{target_date}（星期{weekday_zh}）\n"
        f"行程：{events_summary}\n"
        f"天氣：\n" + "\n".join(forecast_lines) + "\n\n"
        f"請給出穿搭建議。"
    )
    log.info("Single-shot prompt:\n%s", user_prompt)

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
    ]
    response = gemma.chat(messages, tools=[], max_new_tokens=512)
    final = clean_response(response)
    if len(final) < 30:
        log.info("Response too short (%d chars) — retrying with 1024 tokens", len(final))
        messages.append({
            "role": "user",
            "content": [{"type": "text", "text": "請直接給出穿搭建議。"}],
        })
        response = gemma.chat(messages, tools=[], max_new_tokens=1024)
        final = clean_response(response)
    log.info("Final answer: %.200s", final)
    return final


async def run_agentic(
    gemma: GemmaClient,
    tools: list[dict],
    routing: dict[str, tuple[ClientSession, str]],
    system_prompt: str,
    user_prompt: str,
) -> str:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
    ]

    for round_idx in range(1, MAX_TOOL_ROUNDS + 1):
        log.info("=== Round %d/%d ===", round_idx, MAX_TOOL_ROUNDS)
        response = gemma.chat(messages, tools=tools, max_new_tokens=512)
        tool_calls = extract_tool_calls(response)

        if not tool_calls:
            final = clean_response(response)
            if len(final) < 30:
                log.info("Response too short (%d chars) — retrying with 1024 tokens", len(final))
                messages.append({
                    "role": "user",
                    "content": [{"type": "text", "text": "請直接給出穿搭建議，不需要分析過程。"}],
                })
                response = gemma.chat(messages, tools=tools, max_new_tokens=1024)
                final = clean_response(response)
            log.info("Final answer received. Text: %.200s", final)
            return final

        log.info("Tool calls: %s", [tc["name"] for tc in tool_calls])

        messages.append({
            "role": "assistant",
            "content": [],
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            name = tc["name"]
            arguments = tc["arguments"]

            if name not in routing:
                log.warning("Unknown tool call: %s", name)
                messages.append({
                    "role": "tool",
                    "name": name,
                    "content": [{"type": "text", "text": json.dumps({"error": f"Unknown tool: {name}"})}],
                })
                continue

            session, unprefixed = routing[name]
            log.info("Calling %s -> %s(%s)", name, unprefixed, json.dumps(arguments, ensure_ascii=False))

            result = await session.call_tool(unprefixed, arguments)
            result_text = result.content[0].text if result.content else "{}"
            log.info("Result preview: %.200s", result_text)

            messages.append({
                "role": "tool",
                "name": name,
                "content": [{"type": "text", "text": result_text}],
            })

    raise RuntimeError(f"Exceeded MAX_TOOL_ROUNDS ({MAX_TOOL_ROUNDS}) without final answer")
