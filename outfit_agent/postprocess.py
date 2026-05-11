from opencc import OpenCC

_CC = OpenCC("s2twp")


def clamp_to_toast(text: str) -> str:
    text = _CC.convert(text.strip())
    if len(text) > 200:
        text = text[:197].rstrip() + "…"
    return text
