import os
import signal
import tempfile
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path

import torch
import torch._dynamo
import torch._inductor.config

from torchparity.check_program import check_program
from torchparity.compile_configs import CONFIGS, resolve_configs, sampled_configs
from torchparity.generators import generate
from torchparity.inductor_options import with_drawn_options
from torchparity.process_groups import end_with_parent
from torchparity.program_loader import Program

try:
    import tqdm
except ImportError:
    tqdm = None

MAX_RESIDENT_MB = float(os.environ.get("TORCHPARITY_MAX_RESIDENT_MB", "2000"))
# The CUDA context that the first CUDA check sets up takes about 550 MB, which no later check adds again.
FIRST_JOB_ALLOWANCE_MB = 1024.0
CUDA_FAILURES = ("CUDA error", "CUDA driver error", "CUDA out of memory", "AcceleratorError")
ENVIRONMENT_FAILURES = (
    "file too short",
    "invalid ELF header",
    "busy or unavailable",
    "CUDA_HOME environment variable is not set",
    "Python.h",
    "The TPU is already in use",
    "failed to retrieve the PjRt client",
    "MemoryError",
    "Resource temporarily unavailable",
)


def torch_settings() -> dict:
    """Return the global settings of PyTorch that a program can change."""
    return {
        "default_dtype": torch.get_default_dtype(),
        "grad": torch.is_grad_enabled(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn": (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32),
        "flush_denormal": float((torch.tensor([1e-40]) * 1.0)[0]) == 0.0,
        "anomaly": torch.is_anomaly_enabled(),
        "threads": torch.get_num_threads(),
        "dynamo": torch._dynamo.config.get_config_copy(),
        "inductor": torch._inductor.config.get_config_copy(),
    }


def restore_torch_settings(saved: dict) -> None:
    """Set the global settings of PyTorch back to those that torch_settings returned."""
    torch.set_default_dtype(saved["default_dtype"])
    torch.set_grad_enabled(saved["grad"])
    torch.use_deterministic_algorithms(saved["deterministic"], warn_only=saved["deterministic_warn_only"])
    torch.set_float32_matmul_precision(saved["matmul_precision"])
    torch.backends.cuda.matmul.allow_tf32 = saved["cuda_matmul_tf32"]
    cudnn = torch.backends.cudnn
    cudnn.deterministic, cudnn.benchmark, cudnn.allow_tf32 = saved["cudnn"]
    torch.set_flush_denormal(saved["flush_denormal"])
    torch.autograd.set_detect_anomaly(saved["anomaly"])
    torch.set_num_threads(saved["threads"])
    # Setting every key, as load_config does, warns for each deprecated key.
    for config, values in ((torch._dynamo.config, saved["dynamo"]), (torch._inductor.config, saved["inductor"])):
        current = config.get_config_copy()
        for key, value in values.items():
            if current[key] != value:
                setattr(config, key, value)


def serve(conn, folder: str, current: str, tmp: str, cache: str) -> None:
    """Answer check jobs from the parent process until it sends None.

    The worker leads a process group of its own, which the pool kills with the processes that a program
    started; the group also ends when the parent dies, even while a program hangs.
    """
    os.setpgrp()
    _drop_signals_held_back()
    end_with_parent()
    own_pid = os.getpid()
    folder_path = Path(folder)
    folder_path.mkdir(parents=True, exist_ok=True)
    Path(tmp).mkdir(exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache
    tempfile.tempdir = tmp
    # A killed g++ leaves its temporary files there, which the pool removes with the folder.
    os.environ["TMPDIR"] = tmp
    if tqdm is not None:
        # The default lock of tqdm is a named semaphore, which a killed worker leaks.
        tqdm.tqdm.set_lock(threading.RLock())
    settings = torch_settings()
    log = os.open(folder_path / "log.txt", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(log, 1)
    os.dup2(log, 2)
    start = _resident_mb()
    limit = None
    while True:
        try:
            job = conn.recv()
        except EOFError:
            return
        if job is None:
            return
        result = run_job(job, Path(current))
        if os.getpid() != own_pid:
            # A process that the program forked returns here too; the worker alone answers.
            os._exit(0)
        changed = torch_settings() != settings
        if changed:
            restore_torch_settings(settings)
            changed = torch_settings() != settings
        verdict = result["verdict"]
        broken = verdict["status"] in ("generator-error", "environment") or _cuda_failed(verdict)
        broken = broken or _call_broke_the_process(verdict)
        resident = _resident_mb()
        if limit is None:
            limit = memory_limit(start, resident)
        result["recycle"] = broken or changed or resident > limit
        conn.send(result)
        if result["recycle"]:
            return


def _drop_signals_held_back() -> None:
    """Forget a Ctrl+C that the pool held back while this process started, and take later signals again."""
    handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
    signal.signal(signal.SIGINT, handler)


def _environment_failure(verdict: dict) -> str | None:
    """Return the error of a check that a broken Inductor cache or a busy GPU caused, or None."""
    errors = [verdict.get("eager_error") or ""] + [f.get("error") or "" for f in verdict.get("findings", [])]
    return next((e for e in errors for marker in ENVIRONMENT_FAILURES if marker in e), None)


def _cuda_failed(verdict: dict) -> bool:
    errors = [verdict.get("eager_error") or ""] + [f.get("error") or "" for f in verdict.get("findings", [])]
    return any(marker in error for error in errors for marker in CUDA_FAILURES)


def _call_broke_the_process(verdict: dict) -> bool:
    """Return whether compiled code that a failed call leaves broken raised after it compiled."""
    return any(
        f["kind"] == "error"
        and getattr(CONFIGS.get(f["config"]), "restart_after_failed_call", False)
        and not (f.get("error") or "").startswith("BackendCompilerFailed")
        for f in verdict.get("findings", [])
    )


def memory_limit(start_mb: float, after_first_mb: float) -> float:
    """Return the resident memory above which a worker restarts, beside what its first job set up, up to a bound."""
    return MAX_RESIDENT_MB + min(max(after_first_mb - start_mb, 0.0), FIRST_JOB_ALLOWANCE_MB)


def _resident_mb() -> float:
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
    except (OSError, ValueError, IndexError):
        return 0.0
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**20


def run_job(job: dict, current: Path) -> dict:
    """Generate the program of a job if needed, save it, check it, and return the result.

    The file stage.txt beside current names the run in progress, for the report of a crash.
    """
    stage = current.with_name("stage.txt")
    start = time.perf_counter()
    result = {"id": job["id"], "family": job.get("family"), "seed": job.get("seed"), "device": job["device"]}
    try:
        if job.get("source") is not None:
            program = Program(job["source"], job.get("name", "program"), job.get("meta", {}))
        else:
            program = generate(job["family"], job["seed"], job["device"], job.get("configs") or ())
        result["source"] = program.source
        result["name"] = program.name
        current.write_text(program.source)
        names = job.get("configs") or program.meta.get("configs") or ["inductor"]
        if not job.get("configs") and job.get("seed") is not None:
            names = sampled_configs(names, job["seed"])
        # A program without a seed draws its options from its text.
        seed = program.source if job.get("seed") is None else job["seed"]
        configs = resolve_configs(with_drawn_options(names, seed), job["device"])
        if job.get("inference"):
            configs = [replace(config, inference=True) for config in configs]
        verdict = check_program(
            program,
            job["device"],
            configs,
            seed=job.get("run_seed", 0),
            repeat_eager=job.get("repeat_eager", True),
            invalid_inputs=job.get("invalid_inputs", program.meta.get("invalid_inputs", False)),
            on_stage=lambda name: stage.write_text(name),
        )
        result["verdict"] = verdict.to_dict()
        failure = _environment_failure(result["verdict"])
        if failure is not None:
            result["verdict"] = {
                "status": "environment",
                "device": job["device"],
                "findings": [],
                "eager_error": f"the environment failed, not the program: {failure}",
            }
    except Exception as exc:
        result["verdict"] = {
            "status": "generator-error",
            "device": job["device"],
            "findings": [],
            "eager_error": "".join(traceback.format_exception_only(exc)).strip()[:500],
        }
    result["seconds"] = round(time.perf_counter() - start, 3)
    return result
