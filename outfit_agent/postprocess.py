import re

from opencc import OpenCC

_CC = OpenCC("s2twp")
_MD_BOLD = re.compile(r"\*\*([^*]+)\*\*")


def clamp_to_toast(text: str) -> str:
    text = _CC.convert(text.strip())
    text = _MD_BOLD.sub(r"\1", text)
    from outfit_agent.config import MAX_TOAST_CHARS
    if len(text) > MAX_TOAST_CHARS:
        text = text[:MAX_TOAST_CHARS - 3].rstrip() + "…"
    return text
