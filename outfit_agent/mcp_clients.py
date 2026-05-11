import logging
import os
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from outfit_agent.config import ACCUWEATHER_API_KEY, GCP_OAUTH_CREDENTIALS

log = logging.getLogger(__name__)


async def open_sessions(
    stack: AsyncExitStack,
) -> tuple[ClientSession, ClientSession]:
    base_env = {k: v for k, v in os.environ.items()}

    gcal_params = StdioServerParameters(
        command="python",
        args=["-m", "mcp_servers.google_calendar.server"],
        env={
            **base_env,
            "GOOGLE_OAUTH_CREDENTIALS": GCP_OAUTH_CREDENTIALS,
        },
    )
    weather_params = StdioServerParameters(
        command="python",
        args=["-m", "mcp_servers.accuweather.server"],
        env={
            **base_env,
            "ACCUWEATHER_API_KEY": ACCUWEATHER_API_KEY,
        },
    )

    log.info("Starting Google Calendar MCP ...")
    gcal_r, gcal_w = await stack.enter_async_context(stdio_client(gcal_params))
    gcal = await stack.enter_async_context(ClientSession(gcal_r, gcal_w))
    await gcal.initialize()
    log.info("Google Calendar MCP ready.")

    log.info("Starting AccuWeather MCP ...")
    wx_r, wx_w = await stack.enter_async_context(stdio_client(weather_params))
    wx = await stack.enter_async_context(ClientSession(wx_r, wx_w))
    await wx.initialize()
    log.info("AccuWeather MCP ready.")

    return gcal, wx


async def aggregate_tools(
    gcal: ClientSession, wx: ClientSession
) -> tuple[list[dict], dict[str, tuple[ClientSession, str]]]:
    gcal_tools = await gcal.list_tools()
    wx_tools = await wx.list_tools()

    all_tools = []
    routing = {}

    for t in gcal_tools.tools:
        prefixed = f"gcal__{t.name}"
        schema = {
            "type": "function",
            "function": {
                "name": prefixed,
                "description": t.description or "",
                "parameters": t.inputSchema,
            },
        }
        all_tools.append(schema)
        routing[prefixed] = (gcal, t.name)

    for t in wx_tools.tools:
        prefixed = f"accuweather__{t.name}"
        schema = {
            "type": "function",
            "function": {
                "name": prefixed,
                "description": t.description or "",
                "parameters": t.inputSchema,
            },
        }
        all_tools.append(schema)
        routing[prefixed] = (wx, t.name)

    log.info(
        "Aggregated %d tools: %s",
        len(all_tools),
        [t["function"]["name"] for t in all_tools],
    )
    return all_tools, routing
