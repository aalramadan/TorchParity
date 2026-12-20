import os
import tempfile
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path

from torch._inductor.runtime.cache_dir_utils import default_cache_dir

from torchparity.check_program import check_program
from torchparity.compile_configs import resolve_configs
from torchparity.generators import generate
from torchparity.program_loader import Program

try:
    import tqdm
except ImportError:
    tqdm = None

MAX_RESIDENT_MB = float(os.environ.get("TORCHPARITY_MAX_RESIDENT_MB", "2000"))
CUDA_FAILURES = ("CUDA error", "CUDA driver error", "CUDA out of memory", "AcceleratorError")


def serve(conn, folder: str, current: str, tmp: str) -> None:
    """Answer check jobs from the parent process until it sends None."""
    folder_path = Path(folder)
    folder_path.mkdir(parents=True, exist_ok=True)
    Path(tmp).mkdir(exist_ok=True)
    # Keep the default Inductor cache out of tmp, which the pool deletes after a kill.
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", default_cache_dir())
    tempfile.tempdir = tmp
    if tqdm is not None:
        # The default lock of tqdm is a named semaphore, which a killed worker leaks.
        tqdm.tqdm.set_lock(threading.RLock())
    log = os.open(folder_path / "log.txt", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(log, 1)
    os.dup2(log, 2)
    while True:
        try:
            job = conn.recv()
        except EOFError:
            return
        if job is None:
            return
        result = run_job(job, Path(current))
        broken = result["verdict"]["status"] == "generator-error" or _cuda_failed(result["verdict"])
        result["recycle"] = broken or _resident_mb() > MAX_RESIDENT_MB
        conn.send(result)
        if result["recycle"]:
            return


def _cuda_failed(verdict: dict) -> bool:
    errors = [verdict.get("eager_error") or ""] + [f.get("error") or "" for f in verdict.get("findings", [])]
    return any(marker in error for error in errors for marker in CUDA_FAILURES)


def _resident_mb() -> float:
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
    except (OSError, ValueError, IndexError):
        return 0.0
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**20


def run_job(job: dict, current: Path) -> dict:
    """Generate the program of a job if needed, save it, check it, and return the result."""
    start = time.perf_counter()
    result = {"id": job["id"], "family": job.get("family"), "seed": job.get("seed"), "device": job["device"]}
    try:
        if job.get("source") is not None:
            program = Program(job["source"], job.get("name", "program"), job.get("meta", {}))
        else:
            program = generate(job["family"], job["seed"], job["device"])
        result["source"] = program.source
        result["name"] = program.name
        current.write_text(program.source)
        names = job.get("configs") or program.meta.get("configs") or ["inductor"]
        configs = resolve_configs(names, job["device"])
        if job.get("inference"):
            configs = [replace(config, inference=True) for config in configs]
        verdict = check_program(
            program,
            job["device"],
            configs,
            seed=job.get("run_seed", 0),
            repeat_eager=job.get("repeat_eager", True),
            invalid_inputs=job.get("invalid_inputs", program.meta.get("invalid_inputs", False)),
        )
        result["verdict"] = verdict.to_dict()
    except Exception as exc:
        result["verdict"] = {
            "status": "generator-error",
            "device": job["device"],
            "findings": [],
            "eager_error": "".join(traceback.format_exception_only(exc)).strip()[:500],
        }
    result["seconds"] = round(time.perf_counter() - start, 3)
    return result
