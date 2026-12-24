import os
import signal
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_stopped = threading.Event()


@contextmanager
def stop_signals() -> Iterator[None]:
    """End a command on Ctrl+C, SIGTERM, or a closed terminal by one KeyboardInterrupt that holds the signal number.

    Later signals change nothing until the process ends, so that they cannot cut the cleanup short. The checks
    of other threads end through raise_if_stopped.
    """
    _stopped.clear()
    # A command started with a signal ignored, as by nohup, leaves it ignored.
    before = {number: signal.getsignal(number) for number in STOP_SIGNALS}
    taken = {number: handler for number, handler in before.items() if handler not in (signal.SIG_IGN, None)}
    for number in taken:
        signal.signal(number, _stop)
    try:
        yield
    finally:
        for number, handler in taken.items():
            # Python gives its own handlers up before it ends, but not an ignored signal.
            signal.signal(number, signal.SIG_IGN if _stopped.is_set() else handler)


def _stop(number: int, frame: object) -> None:
    if not _stopped.is_set():
        _stopped.set()
        raise KeyboardInterrupt(number)


def raise_if_stopped() -> None:
    """Raise KeyboardInterrupt in a thread that waits for a check once a signal stopped the command."""
    if _stopped.is_set():
        raise KeyboardInterrupt


def kill_group(pid: int | None) -> None:
    """Kill every process of the group that a process leads, if it still has one."""
    if pid is not None:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)


@contextmanager
def child_group(command: list[str], **options) -> Iterator[subprocess.Popen]:
    """Start a child process in a group of its own, and at the end kill it with the processes that it started."""
    process = subprocess.Popen(command, process_group=0, **options)
    try:
        yield process
    finally:
        kill_group(process.pid)
        process.wait()


def end_with_parent() -> None:
    """Kill the group of this process, which it leads, once its parent dies, even while a program hangs."""
    threading.Thread(target=_watch, args=(os.getppid(),), daemon=True).start()


def _watch(parent: int) -> None:
    while os.getppid() == parent:
        time.sleep(1.0)
    os.killpg(0, signal.SIGKILL)
