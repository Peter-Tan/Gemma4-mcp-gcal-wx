import asyncio
import gc
import logging
import sys
import time
import traceback
from contextlib import AsyncExitStack
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from outfit_agent.config import LOG_DIR, TIMEZONE, MAX_RETRY_ATTEMPTS, RETRY_BASE_DELAY
from outfit_agent.db import create_run, finish_run, save_recommendation, save_error
from outfit_agent.gemma_client import GemmaClient
from outfit_agent.mcp_clients import open_sessions
from outfit_agent.notifier import send_toast
from outfit_agent.orchestrator import run_prefetch
from outfit_agent.postprocess import clamp_to_toast
from outfit_agent.prompts import SYSTEM_PROMPT
from outfit_agent.retry import with_retry, Fatal

_TZ = ZoneInfo(TIMEZONE)


def _setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now(_TZ).strftime("%Y-%m-%d")
    log_file = LOG_DIR / f"outfit_{today}.log"

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(str(log_file), encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def _tomorrow_date() -> str:
    return (datetime.now(_TZ) + timedelta(days=1)).strftime("%Y-%m-%d")


@with_retry(max_attempts=MAX_RETRY_ATTEMPTS, base_delay=RETRY_BASE_DELAY)
async def _run_once(dry_run: bool = False) -> None:
    log = logging.getLogger("outfit")
    target_date = _tomorrow_date()
    run_id = create_run(target_date)
    log.info("Run %d started — target date: %s (dry_run=%s)", run_id, target_date, dry_run)

    try:
        gemma = GemmaClient()
        gemma.load()

        async with AsyncExitStack() as stack:
            gcal, wx = await open_sessions(stack)

            raw_answer = await run_prefetch(
                gemma, gcal, wx, SYSTEM_PROMPT, target_date
            )

        recommendation = clamp_to_toast(raw_answer)
        log.info("Recommendation: %s", recommendation)

        if dry_run:
            print(f"\n{'='*40}")
            print(f"[DRY RUN] Target date: {target_date}")
            print(f"[DRY RUN] Recommendation:\n{recommendation}")
            print(f"{'='*40}\n")
            save_recommendation(run_id, target_date, recommendation, notification_sent=False)
        else:
            send_toast(recommendation)
            save_recommendation(run_id, target_date, recommendation, notification_sent=True)

        finish_run(run_id, "success", attempts=1)

    except Exception:
        tb = traceback.format_exc()
        save_error(run_id, 1, type(sys.exc_info()[1]).__name__, str(sys.exc_info()[1]), tb)
        finish_run(run_id, "failed", attempts=1)
        del gemma
        gc.collect()
        torch.cuda.empty_cache()
        raise


async def main() -> None:
    _setup_logging()
    log = logging.getLogger("outfit")
    dry_run = "--dry-run" in sys.argv

    t0 = time.perf_counter()
    try:
        await _run_once(dry_run=dry_run)
    except Fatal as e:
        log.error("Fatal error — not retrying: %s", e)
    except Exception as e:
        log.error("All retry attempts exhausted: %s", e)
    finally:
        elapsed = time.perf_counter() - t0
        log.info("Total elapsed: %.1fs (%.1f min)", elapsed, elapsed / 60)


if __name__ == "__main__":
    asyncio.run(main())
