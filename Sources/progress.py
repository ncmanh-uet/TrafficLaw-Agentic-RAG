"""Invocation-local progress. Only fixed stage codes cross the graph boundary."""
from contextvars import ContextVar
from typing import Callable
from threading import Event

progress_callback: ContextVar[Callable[[str], None] | None] = ContextVar("progress_callback", default=None)


stop_signal: ContextVar[Event | None] = ContextVar("stop_signal", default=None)


class ExecutionStopped(Exception):
    """Cooperative stop at a graph boundary."""


def check_stop():
    signal = stop_signal.get()
    if signal is not None and signal.is_set():
        raise ExecutionStopped()


def notify(code: str) -> None:
    check_stop()
    callback = progress_callback.get()
    if callback is not None:
        callback(code)
        check_stop()
