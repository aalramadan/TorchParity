import multiprocessing
import os
import shutil
import time
from collections.abc import Callable, Iterator
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path

from torchparity.worker import serve

_context = multiprocessing.get_context("spawn")
DEADLINE_GRACE = 60.0


class _Worker:
    process: BaseProcess
    conn: Connection

    def __init__(self, index: int, folder: Path):
        self.index = index
        self.folder = folder / f"w{index}"
        self.job: dict | None = None
        self.deadline = 0.0
        self.done = 0
        self.start()

    def start(self) -> None:
        parent, child = _context.Pipe()
        self.process = _context.Process(
            target=serve, args=(child, str(self.folder), str(self.current), str(self.tmp)), daemon=True
        )
        self.process.start()
        child.close()
        self.conn = parent
        self.job = None
        self.done = 0

    def stop(self) -> None:
        if self.process.is_alive():
            self.process.kill()
            self.process.join(5)
        self.conn.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def retire(self) -> None:
        try:
            self.conn.send(None)
        except (BrokenPipeError, OSError):
            pass
        self.process.join(5)
        self.stop()

    @property
    def current(self) -> Path:
        return self.folder / "current.py"

    @property
    def tmp(self) -> Path:
        return self.folder / "tmp"

    def current_source(self) -> str | None:
        return self.current.read_text() if self.current.exists() else None


class WorkerPool:
    """Long-lived worker processes that check programs, restarted after a crash, a timeout, or N jobs."""

    def __init__(self, size: int, folder: Path, timeout: float, recycle: int = 200):
        os.environ.setdefault("PYTHONHASHSEED", "0")
        self.folder = folder
        self.timeout = timeout
        self.recycle = recycle
        self.workers = [_Worker(i, folder) for i in range(size)]

    def run(self, jobs: Iterator[dict], on_result: Callable[[dict], None], until: float | None = None) -> None:
        """Feed jobs to idle workers and pass each result to on_result, until the jobs or the time run out."""
        exhausted = False
        while True:
            now = time.time()
            for worker in self.workers:
                if worker.job is None and not exhausted and (until is None or now < until):
                    job = next(jobs, None)
                    if job is None:
                        exhausted = True
                        continue
                    worker.current.unlink(missing_ok=True)
                    worker.job = job
                    worker.deadline = now + job.get("timeout", self.timeout)
                    try:
                        worker.conn.send(job)
                    except (BrokenPipeError, OSError):
                        worker.stop()
                        worker.start()
                        worker.job = job
                        worker.conn.send(job)
            busy = [w for w in self.workers if w.job is not None]
            if not busy:
                return
            wait([w.conn for w in busy], timeout=1.0)
            for worker in busy:
                alive = worker.process.is_alive()
                if worker.conn.poll():
                    self._receive(worker, on_result)
                elif not alive:
                    self._lost(worker, "crash", on_result)
                elif until is not None and time.time() > until + DEADLINE_GRACE:
                    worker.stop()
                    worker.start()
                elif time.time() > worker.deadline:
                    self._lost(worker, "timeout", on_result)

    def _receive(self, worker: _Worker, on_result: Callable[[dict], None]) -> None:
        try:
            result = worker.conn.recv()
        except (EOFError, OSError):
            self._lost(worker, "crash", on_result)
            return
        worker.job = None
        worker.done += 1
        on_result(result)
        if worker.done >= self.recycle or result.get("recycle") or not worker.process.is_alive():
            # A kill keeps the loop from waiting on the exit of a CUDA process; stop() removes its tmp folder.
            worker.stop()
            worker.start()

    def _lost(self, worker: _Worker, status: str, on_result: Callable[[dict], None]) -> None:
        job = worker.job or {}
        if status == "crash":
            worker.process.join(1)
        exitcode = worker.process.exitcode
        source = worker.current_source()
        worker.stop()
        worker.start()
        on_result(
            {
                "id": job.get("id"),
                "family": job.get("family"),
                "seed": job.get("seed"),
                "device": job.get("device"),
                "source": source,
                "name": job.get("name", "program"),
                "verdict": {
                    "status": status,
                    "family": job.get("family"),
                    "seed": job.get("seed"),
                    "device": job.get("device"),
                    "findings": [],
                    "eager_error": f"worker exit code {exitcode}" if status == "crash" else None,
                },
                "seconds": job.get("timeout", self.timeout) if status == "timeout" else None,
            }
        )

    def close(self) -> None:
        """Stop every worker."""
        for worker in self.workers:
            if worker.job is None:
                worker.retire()
            else:
                worker.stop()
