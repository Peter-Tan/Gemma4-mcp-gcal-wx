import json
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from outfit_agent.config import SQLITE_DB_PATH, TIMEZONE

_TZ = ZoneInfo(TIMEZONE)

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    status      TEXT NOT NULL,
    target_date TEXT NOT NULL,
    attempts    INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS recommendations (
    rec_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              INTEGER NOT NULL REFERENCES runs(run_id),
    target_date         TEXT NOT NULL,
    text_zhtw           TEXT NOT NULL,
    locations_json      TEXT,
    weather_json        TEXT,
    events_json         TEXT,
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
"""


def _connect() -> sqlite3.Connection:
    SQLITE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(SQLITE_DB_PATH))
    conn.executescript(_SCHEMA)
    return conn


def _now() -> str:
    return datetime.now(_TZ).isoformat()


def create_run(target_date: str) -> int:
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO runs (started_at, status, target_date) VALUES (?, 'running', ?)",
        (_now(), target_date),
    )
    conn.commit()
    run_id = cur.lastrowid
    conn.close()
    return run_id


def finish_run(run_id: int, status: str, attempts: int) -> None:
    conn = _connect()
    conn.execute(
        "UPDATE runs SET ended_at = ?, status = ?, attempts = ? WHERE run_id = ?",
        (_now(), status, attempts, run_id),
    )
    conn.commit()
    conn.close()


def save_recommendation(
    run_id: int,
    target_date: str,
    text: str,
    locations: list | None = None,
    weather: list | None = None,
    events: list | None = None,
    notification_sent: bool = False,
) -> None:
    conn = _connect()
    conn.execute(
        "INSERT INTO recommendations "
        "(run_id, target_date, text_zhtw, locations_json, weather_json, events_json, notification_sent) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            run_id,
            target_date,
            text,
            json.dumps(locations, ensure_ascii=False) if locations else None,
            json.dumps(weather, ensure_ascii=False) if weather else None,
            json.dumps(events, ensure_ascii=False) if events else None,
            int(notification_sent),
        ),
    )
    conn.commit()
    conn.close()


def save_error(
    run_id: int | None,
    attempt: int,
    error_type: str,
    error_msg: str,
    tb: str | None = None,
) -> None:
    conn = _connect()
    conn.execute(
        "INSERT INTO errors (run_id, occurred_at, attempt, error_type, error_msg, traceback) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (run_id, _now(), attempt, error_type, error_msg, tb),
    )
    conn.commit()
    conn.close()
