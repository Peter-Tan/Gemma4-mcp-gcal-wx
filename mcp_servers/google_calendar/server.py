import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from mcp.server.fastmcp import FastMCP

SCOPES = ["https://www.googleapis.com/auth/calendar.readonly"]

CLIENT_SECRETS = os.environ.get(
    "GOOGLE_OAUTH_CREDENTIALS",
    str(Path(__file__).resolve().parent.parent.parent / "credentials" / "gcp_oauth.json"),
)
TOKEN_PATH = Path(CLIENT_SECRETS).parent / "gcal_token.json"

mcp = FastMCP("google-calendar")


def _get_credentials() -> Credentials:
    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        TOKEN_PATH.write_text(creds.to_json())
    elif not creds or not creds.valid:
        raise RuntimeError(
            f"No valid token at {TOKEN_PATH}. "
            "Run: python -m mcp_servers.google_calendar.server --auth"
        )
    return creds


def _run_auth_flow() -> None:
    flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRETS, SCOPES)
    creds = flow.run_local_server(port=0)
    TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_PATH.write_text(creds.to_json())
    print(f"Token saved to {TOKEN_PATH}")
    print("You can now run the MCP server headlessly.")


def _build_service():
    creds = _get_credentials()
    return build("calendar", "v3", credentials=creds)


@mcp.tool()
async def list_events(
    calendarId: Annotated[str, "Calendar ID, typically 'primary'"] = "primary",
    timeMin: Annotated[str, "Start time in ISO format (e.g. 2026-05-11T00:00:00)"] = "",
    timeMax: Annotated[str, "End time in ISO format (e.g. 2026-05-11T23:59:59)"] = "",
    timeZone: Annotated[str, "IANA timezone (e.g. Asia/Taipei)"] = "Asia/Taipei",
) -> dict:
    """List calendar events within a time range."""
    service = _build_service()

    params = {
        "calendarId": calendarId,
        "timeZone": timeZone,
        "singleEvents": True,
        "orderBy": "startTime",
        "maxResults": 20,
    }
    if timeMin:
        if "T" in timeMin and not timeMin.endswith("Z") and "+" not in timeMin:
            timeMin = f"{timeMin}+08:00" if timeZone == "Asia/Taipei" else f"{timeMin}Z"
        params["timeMin"] = timeMin
    if timeMax:
        if "T" in timeMax and not timeMax.endswith("Z") and "+" not in timeMax:
            timeMax = f"{timeMax}+08:00" if timeZone == "Asia/Taipei" else f"{timeMax}Z"
        params["timeMax"] = timeMax

    result = service.events().list(**params).execute()
    items = result.get("items", [])

    events = []
    for item in items:
        ev = {
            "summary": item.get("summary", "(無標題)"),
            "start": item.get("start", {}),
            "end": item.get("end", {}),
        }
        if item.get("location"):
            ev["location"] = item["location"]
        if item.get("description"):
            ev["description"] = item["description"][:100]
        events.append(ev)

    return {"events": events, "totalCount": len(events)}


@mcp.tool()
async def get_current_time(
    timeZone: Annotated[str, "IANA timezone"] = "Asia/Taipei",
) -> dict:
    """Get the current time in the specified timezone."""
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo(timeZone))
    return {
        "datetime": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "timezone": timeZone,
    }


if __name__ == "__main__":
    import sys
    if "--auth" in sys.argv:
        _run_auth_flow()
    else:
        mcp.run(transport="stdio")
