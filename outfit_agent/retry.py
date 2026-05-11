import asyncio
import logging
from functools import wraps

log = logging.getLogger(__name__)


class Fatal(Exception):
    pass


def with_retry(max_attempts: int = 5, base_delay: float = 30.0):
    def deco(fn):
        @wraps(fn)
        async def wrapper(*args, **kwargs):
            last_err = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except Fatal:
                    raise
                except Exception as e:
                    last_err = e
                    log.warning("Attempt %d/%d failed: %s", attempt, max_attempts, e)
                    if attempt == max_attempts:
                        raise
                    delay = base_delay * (2 ** (attempt - 1))
                    log.info("Retrying in %.0f s ...", delay)
                    await asyncio.sleep(delay)
            raise last_err  # unreachable, but keeps type checkers happy
        return wrapper
    return deco
