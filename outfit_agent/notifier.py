import logging

from windows_toasts import Toast, WindowsToaster

log = logging.getLogger(__name__)
_TOASTER = WindowsToaster("每日穿搭提醒")


def send_toast(body: str, title: str = "明日穿搭建議") -> None:
    assert len(body) <= 200, f"toast body {len(body)} chars > 200 limit"
    t = Toast()
    t.text_fields = [title, body]
    _TOASTER.show_toast(t)
    log.info("Toast sent: %s", body[:60])
