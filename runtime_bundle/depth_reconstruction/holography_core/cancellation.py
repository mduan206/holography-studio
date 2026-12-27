"""Cooperative cancellation scoped to the current reconstruction worker."""
from threading import Event, local

_worker = local()


class ProcessingCancelled(Exception):
    """The user requested a stop at a safe processing boundary."""


def set_cancel_event(event: Event | None) -> None:
    _worker.cancel_event = event


def cancel_requested() -> bool:
    event = getattr(_worker, "cancel_event", None)
    return event is not None and event.is_set()


def check_cancelled() -> None:
    if cancel_requested():
        raise ProcessingCancelled("用户已终止处理；已有文件保留，当前帧可能不完整。")
