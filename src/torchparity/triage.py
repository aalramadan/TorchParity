from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import Protocol

from torchparity.child_check import check_in_child, config_fields
from torchparity.compile_configs import LOCALIZATION, Config, find_config, resolve_configs
from torchparity.finding_causes import stage_of
from torchparity.inductor_bisect import bisect_backend, bisect_in_child
from torchparity.inductor_options import Options, named_options, option_texts
from torchparity.reduce import (
    CRASH,
    CheckPool,
    Target,
    crash_exit,
    error_key,
    error_type,
    job_ids,
    keeps_target,
    leaf_type,
    path_section,
)
from torchparity.tensor_inputs import tensor_device

COMPONENTS = {
    "eager": "Dynamo",
    "aot_eager": "AOTAutograd",
    "aot_eager_decomp_partition": "decompositions",
    "inductor": "Inductor",
}


class TriagePool(CheckPool, Protocol):
    """The part of a worker pool that triage uses."""

    def free_tpu(self) -> None:
        """Leave the TPU to another process."""


def primary_target(verdict: dict) -> Target | None:
    """Return the mismatch that triage follows: the first gross one, else the first one."""
    findings = [f for f in verdict.get("findings", []) if f.get("kind") in ("mismatch", "accepts-invalid")]
    findings.sort(key=lambda f: f.get("severity") != "gross")
    shown = {f.get("config") for f in verdict.get("findings", [])}
    clean = tuple(c for c in LOCALIZATION[:-1] if c in verdict.get("compiled", {}) and c not in shown)
    if not findings:
        errors = [f for f in verdict.get("findings", []) if f.get("kind") == "error"]
        if not errors:
            return None
        error = errors[0].get("error", "")
        kind = "error:" + error_key(error)
        return Target(errors[0]["config"], verdict["device"], kind, True, error_type(error), "", clean)
    first = findings[0]
    mismatch = next((m for m in first["mismatches"] if m["severity"] == "gross"), first["mismatches"][0])
    return Target(
        first["config"],
        verdict["device"],
        mismatch["kind"],
        mismatch["severity"] == "gross",
        path_section(mismatch["path"]),
        leaf_type(mismatch),
        clean,
    )


def run_jobs(pool: TriagePool, jobs: list[dict]) -> dict[int, dict]:
    """Run jobs on the pool and return their results by job id."""
    results: dict[int, dict] = {}
    pool.run(iter(jobs), lambda r: results.__setitem__(r["id"], r))
    return results


def triage(
    source: str,
    target: Target,
    pool: TriagePool,
    other_builds: dict[str, str] | None = None,
    repeats: int = 3,
    devices: tuple[str, ...] | None = None,
) -> dict:
    """Repeat a mismatch, find the first backend that shows it, and rerun it on the other device and builds."""
    jobs = []

    def job(configs: list[str], device: str, tag: str, inference: bool = False) -> None:
        jobs.append(
            {
                "id": next(job_ids),
                "source": source,
                "device": device,
                "configs": configs,
                "tag": tag,
                "invalid_inputs": target.kind == "accepts-invalid",
                "inference": inference,
                "timeout": 600,
            }
        )

    for i in range(repeats):
        job([target.config], target.device, f"repeat{i}")
    base = find_config(target.config)
    inference = base is not None and base.inference
    # A configuration with dynamic shapes, a mode, or options keeps them under each backend it is localized to;
    # workers take configurations by name, therefore these checks run in a child process.
    stages = localization_configs(target.config)
    changed = base is not None and (base.dynamic is not None or bool(base.mode) or bool(base.options))
    in_child = target.config not in stages and (changed or (base is not None and base.compiled_autograd))
    if not in_child:
        for backend in stages:
            # A TPU runs torchax or TorchTPU alone; the stages before the compiler run on the tensors of the CPU.
            device = tensor_device(target.device) if backend in LOCALIZATION else target.device
            job([backend], device, f"backend:{backend}", inference)
    other = "cuda" if target.device == "cpu" else "cpu"
    rerun = devices is None or other in devices
    applies = base is None or bool(resolve_configs([target.config], other))
    if rerun and applies:
        job([target.config], other, f"device:{other}")
    tags = {j["id"]: j["tag"] for j in jobs}
    others = other_builds or {}
    on_tpu = target.device == "tpu"
    with ThreadPoolExecutor(1 if on_tpu else 1 + len(others)) as threads:
        builds = {} if on_tpu else submit_builds(threads, source, target, others)
        localized = threads.submit(localize_in_child, source, target, base) if in_child and base else None
        results = run_jobs(pool, jobs)
        if on_tpu and others:
            # The child processes of the other builds can open the TPU only after the pool leaves it.
            pool.free_tpu()
            builds = submit_builds(threads, source, target, others)
        by_tag = {tags[i]: r for i, r in results.items()}
        backends = (
            {b: keeps_target(by_tag.get(f"backend:{b}", {}), replace(target, config=b)) for b in stages}
            if localized is None
            else localized.result()
        )
        build_reports = {name: future.result() for name, future in builds.items()}
    reproduced = sum(keeps_target(by_tag.get(f"repeat{i}", {}), target) for i in range(repeats))
    first = next((b for b in stages if backends[b]), None)
    inductor_cause = bisect_finding(source, target, backends) if reproduced else None
    first_in_inductor = bisect_backend(backends) is not None
    drawn = bool(reproduced) and first_in_inductor and named_options(target.config) is not None
    return {
        "config": target.config,
        "device": target.device,
        "kind": target.kind,
        "reproduced": f"{reproduced} of {repeats}",
        "backends": backends,
        "component": COMPONENTS.get(first, stage_of(first)) if first else None,
        "inductor_cause": inductor_cause,
        "options_needed": option_texts(needed_options(source, target, base)) if drawn and base else None,
        "other_device": (
            {
                "device": other,
                "mismatch": keeps_target(by_tag.get(f"device:{other}", {}), target),
                "status": by_tag.get(f"device:{other}", {}).get("verdict", {}).get("status"),
            }
            if applies
            else {"device": other, "mismatch": None, "status": "not applicable"}
        )
        if rerun
        else None,
        "builds": build_reports,
    }


def bisect_finding(source: str, target: Target, backends: dict[str, bool]) -> dict | None:
    """Return what the bisection of a finding names inside Inductor, or None where Inductor does not show it first."""
    backend = bisect_backend(backends)
    base = find_config(target.config)
    if backend is None or base is None:
        return None
    return bisect_in_child(source, target, localized_config(base, backend), backend)


def needed_options(source: str, target: Target, base: Config) -> Options:
    """Return the options of a configuration without which a program no longer shows the difference."""

    def shown_with(options: Options) -> bool:
        item = {
            "source": source,
            "device": target.device,
            "config": config_fields(replace(base, options=options)),
            "invalid_inputs": target.kind == "accepts-invalid",
        }
        return shows_target(check_in_child([item])[1][0], target)

    if shown_with(()):
        return ()
    needed = base.options
    for option in base.options:
        rest = tuple(o for o in needed if o != option)
        if rest and shown_with(rest):
            needed = rest
    return needed


def localization_configs(name: str) -> tuple[str, ...]:
    """Return the configurations that localize a difference: the stages of torch.compile, ended by its compiler.

    A compiler other than Inductor takes the place of Inductor under its own configuration.
    """
    base = find_config(name)
    if base is None or name in LOCALIZATION or base.backend in LOCALIZATION:
        return LOCALIZATION
    return (*(c for c in LOCALIZATION if c != "inductor"), name)


def localized_config(base: Config, backend: str) -> Config:
    """Return a configuration under another backend that keeps the dynamic flag and grad mode of base.

    The mode and the options belong to Inductor and stay only when the backend is Inductor.
    """
    inductor = backend == "inductor"
    return replace(
        base,
        name=backend,
        backend=backend,
        mode=base.mode if inductor else None,
        options=base.options if inductor else (),
        cuda_only=False,
        cpu_only=False,
    )


def localize_in_child(source: str, target: Target, base: Config) -> dict[str, bool]:
    """Check a program under each backend of LOCALIZATION with the settings of base, in a child process."""
    items = [
        {
            "source": source,
            "device": target.device,
            "config": config_fields(localized_config(base, backend)),
            "invalid_inputs": target.kind == "accepts-invalid",
        }
        for backend in LOCALIZATION
    ]
    _, results = check_in_child(items)
    return {
        backend: shows_target(result, replace(target, config=backend))
        for backend, result in zip(LOCALIZATION, results, strict=True)
    }


def shows_target(result: dict, target: Target) -> bool:
    """Return whether a result of check_in_child shows the target difference, a crash by its signal."""
    if result.get("status") == "crash":
        return target.kind.startswith(CRASH) and result.get("exit") == crash_exit(target.kind)
    return keeps_target({"verdict": result.get("verdict", {})}, target)


def submit_builds(
    threads: ThreadPoolExecutor, source: str, target: Target, builds: dict[str, str]
) -> dict[str, Future]:
    """Check a program under each other PyTorch build in the threads and return the pending results by build."""
    return {name: threads.submit(check_with_build, source, target, path) for name, path in builds.items()}


def check_with_build(source: str, target: Target, python_path: str, timeout: float = 900) -> dict:
    """Check a program under another PyTorch build, given the folders to put first on PYTHONPATH."""
    item = {
        "source": source,
        "device": target.device,
        "config": target.config,
        "invalid_inputs": target.kind == "accepts-invalid",
    }
    build, (result,) = check_in_child([item], python_path, timeout)
    return {"torch": build.get("torch"), "status": result["status"], "mismatch": shows_target(result, target)}
