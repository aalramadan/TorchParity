import multiprocessing
import os
import shutil
import signal
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from multiprocessing import resource_tracker
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path

from torchparity.device_access import jax_platforms
from torchparity.process_groups import kill_group, raise_if_stopped
from torchparity.worker import serve

_context = multiprocessing.get_context("spawn")
_starting = threading.Lock()
DEADLINE_GRACE = 60.0
# A worker that closed its connection may take this long to end, which gives the exit code of its crash.
EXIT_SECONDS = 10.0


@contextmanager
def device_environment(device: str):
    """Give a process started in this block the accelerator of its device alone, so that a CPU check opens none."""
    changed = {"JAX_PLATFORMS": jax_platforms(device)}
    if device != "cuda":
        changed["CUDA_VISIBLE_DEVICES"] = ""
    # The pools of parallel reductions start workers from several threads, which share the environment.
    with _starting:
        previous = {name: os.environ.get(name) for name in changed}
        os.environ.update(changed)
        try:
            yield
        finally:
            for name, value in previous.items():
                if value is None:
                    del os.environ[name]
                else:
                    os.environ[name] = value


@contextmanager
def _ctrl_c_held_back():
    """Start a process in this block with SIGINT blocked, which would end it with a traceback before it has a group."""
    resource_tracker.ensure_running()
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def _role(job: dict) -> str:
    return job.get("device", "cpu")


class _Worker:
    process: BaseProcess
    conn: Connection

    def __init__(self, index: int, folder: Path, cache: Path):
        self.index = index
        self.folder = folder / f"w{index}"
        self.cache = cache
        self.role = "cpu"
        self.job: dict | None = None
        self.deadline = 0.0
        self.done = 0
        self.start()

    def start(self) -> None:
        parent, child = _context.Pipe()
        self.process = _context.Process(
            target=serve,
            args=(child, str(self.folder), str(self.current), str(self.tmp), str(self.cache)),
            daemon=True,
        )
        with device_environment(self.role), _ctrl_c_held_back():
            self.process.start()
        child.close()
        self.conn = parent
        self.job = None
        self.done = 0

    def stop(self) -> None:
        # The group of the worker also holds the processes that its program started.
        kill_group(self.process.pid)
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

    @property
    def stage(self) -> Path:
        return self.folder / "stage.txt"

    def current_source(self) -> str | None:
        return self.current.read_text() if self.current.exists() else None

    def current_stage(self) -> str | None:
        return self.stage.read_text() if self.stage.exists() else None


class WorkerPool:
    """Long-lived worker processes that check programs, restarted after a crash, a timeout, or N jobs.

    The pool takes a number of jobs per worker ahead, among which a worker looks for one of its own device.
    """

    def __init__(self, size: int, folder: Path, timeout: float, recycle: int = 200, ahead: int = 1):
        os.environ.setdefault("PYTHONHASHSEED", "0")
        # A program may change the current folder of its worker.
        self.folder = folder.absolute()
        self.timeout = timeout
        self.recycle = recycle
        self.ahead = ahead
        self.caches = 0
        self.pending: deque[dict] = deque()
        self.workers: list[_Worker] = []
        self._remove_temporary_files()
        cache = self._fresh_cache()
        try:
            for i in range(size):
                self.workers.append(_Worker(i, self.folder, cache))
        except BaseException:
            self.close()
            raise

    def _fresh_cache(self) -> Path:
        """Return a new Inductor cache folder in the folder of this pool, which no other run shares."""
        self.caches += 1
        return self.folder / "inductor-cache" / str(self.caches)

    def _take_ahead(self, jobs: Iterator[dict]) -> None:
        while len(self.pending) < self.ahead * len(self.workers):
            job = next(jobs, None)
            if job is None:
                break
            self.pending.append(job)

    def _spread_devices(self) -> None:
        """Give the workers the devices of the waiting jobs in proportion, with as few restarts as possible."""
        waiting = sorted(_role(job) for job in self.pending)
        count = min(len(self.workers), len(waiting))
        wanted = Counter(waiting[(2 * i + 1) * len(waiting) // (2 * count)] for i in range(count))
        others = []
        for worker in self.workers:
            if wanted[worker.role]:
                wanted[worker.role] -= 1
            else:
                others.append(worker)
        for worker, role in zip(others, wanted.elements(), strict=False):
            self._switch(worker, role)

    def _switch(self, worker: _Worker, role: str) -> None:
        worker.stop()
        worker.role = role
        worker.start()

    def _next_job(self, worker: _Worker) -> dict | None:
        """Take a waiting job for the device of a worker, or else any job, for which the worker switches devices."""
        for job in self.pending:
            if _role(job) == worker.role:
                self.pending.remove(job)
                return job
        if not self.pending:
            return None
        job = self.pending.popleft()
        self._switch(worker, _role(job))
        return job

    def run(self, jobs: Iterator[dict], on_result: Callable[[dict], None], until: float | None = None) -> None:
        """Feed jobs to idle workers and pass each result to on_result, until the jobs or the time run out.

        A check still running when the time runs out goes on until its result or its timeout, so a hang gets a record.
        """
        self.pending.clear()
        self._take_ahead(jobs)
        self._spread_devices()
        noted = False
        while True:
            raise_if_stopped()
            now = time.time()
            for worker in self.workers:
                if worker.job is None and (until is None or now < until):
                    self._take_ahead(jobs)
                    job = self._next_job(worker)
                    if job is None:
                        continue
                    worker.current.unlink(missing_ok=True)
                    worker.stage.unlink(missing_ok=True)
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
            if not noted and until is not None and time.time() > until + DEADLINE_GRACE:
                noted = True
                left = max(w.deadline for w in busy) - time.time()
                print(
                    f"waiting for {len(busy)} {'check' if len(busy) == 1 else 'checks'} that may hang, "
                    f"at most {left:.0f} s until the timeout; --timeout sets a shorter one",
                    flush=True,
                )
            wait([w.conn for w in busy], timeout=1.0)
            for worker in busy:
                alive = worker.process.is_alive()
                if worker.conn.poll():
                    self._receive(worker, on_result)
                elif not alive:
                    self._lost(worker, "crash", on_result)
                elif time.time() > worker.deadline:
                    self._lost(worker, "timeout", on_result)

    def _receive(self, worker: _Worker, on_result: Callable[[dict], None]) -> None:
        try:
            result = worker.conn.recv()
        except (EOFError, OSError):
            self._lost(worker, "crash", on_result)
            return
        job = worker.job or {}
        worker.job = None
        worker.done += 1
        if result["verdict"]["status"] == "environment" and not job.get("retried"):
            # A broken cache file or a busy GPU gets one more try in a fresh worker with a fresh cache.
            worker.stop()
            worker.cache = self._fresh_cache()
            self._remove_unused_caches()
            worker.start()
            self.pending.appendleft({**job, "retried": True})
            return
        on_result(result)
        if worker.done >= self.recycle or result.get("recycle") or not worker.process.is_alive():
            # A kill keeps the loop from waiting on the exit of a CUDA process; stop() removes its tmp folder.
            worker.stop()
            worker.cache = self._fresh_cache()
            self._remove_unused_caches()
            worker.start()

    def _remove_unused_caches(self) -> None:
        """Remove the Inductor caches that no worker uses, which would otherwise fill the disk in a long run."""
        used = {w.cache for w in self.workers}
        for cache in (self.folder / "inductor-cache").glob("*"):
            if cache not in used:
                shutil.rmtree(cache, ignore_errors=True)

    def _lost(self, worker: _Worker, status: str, on_result: Callable[[dict], None]) -> None:
        job = worker.job or {}
        if status == "crash":
            worker.process.join(EXIT_SECONDS)
        exitcode = worker.process.exitcode
        source = worker.current_source()
        stage = worker.current_stage()
        worker.stop()
        worker.start()
        killed = status == "crash" and exitcode == -signal.SIGKILL
        if killed and not job.get("retried"):
            self.pending.appendleft({**job, "retried": True})
            return
        if killed:
            status = "environment"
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
                    "eager_error": _lost_error(status, exitcode),
                    "stage": stage,
                },
                "seconds": job.get("timeout", self.timeout) if status == "timeout" else None,
            }
        )

    def free_tpu(self) -> None:
        """Replace the workers of the TPU, which serves one process at a time, so that another one can open it."""
        for worker in self.workers:
            if worker.role == "tpu":
                self._switch(worker, "cpu")

    def close(self) -> None:
        """Stop every worker and remove the Inductor caches."""
        for worker in self.workers:
            if worker.job is None:
                worker.retire()
            else:
                worker.stop()
        self._remove_temporary_files()

    def _remove_temporary_files(self) -> None:
        """Remove the caches and the temporary folders of this pool or of a killed run in the same folder."""
        for path in (self.folder / "inductor-cache", *self.folder.glob("w*/tmp")):
            shutil.rmtree(path, ignore_errors=True)


def _lost_error(status: str, exitcode: int | None) -> str | None:
    if status == "environment":
        return "the machine killed the check process twice with signal 9, which it sends when memory runs out"
    return f"worker exit code {exitcode}" if status == "crash" else None
