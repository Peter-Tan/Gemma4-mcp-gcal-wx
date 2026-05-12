import logging

from windows_toasts import InteractableWindowsToaster, Toast, ToastDuration

log = logging.getLogger(__name__)
_TOASTER = InteractableWindowsToaster("每日穿搭提醒")


def send_toast(body: str, title: str = "明日穿搭建議") -> None:
    t = Toast()
    t.text_fields = [title, body]
    t.duration = ToastDuration.Long
    _TOASTER.show_toast(t)
    log.info("Toast sent: %s", body[:60])
