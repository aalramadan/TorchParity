import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from torchparity.compile_configs import CONFIGS, LOCALIZATION
from torchparity.reduce import CheckPool, Target, error_key, error_type, job_ids, keeps_target, leaf_type, path_section

COMPONENTS = {
    "eager": "Dynamo",
    "aot_eager": "AOTAutograd",
    "aot_eager_decomp_partition": "decompositions",
    "inductor": "Inductor",
}


def primary_target(verdict: dict) -> Target | None:
    """Return the mismatch that triage follows: the first gross one, else the first one."""
    findings = [f for f in verdict.get("findings", []) if f.get("kind") in ("mismatch", "accepts-invalid")]
    findings.sort(key=lambda f: f.get("severity") != "gross")
    if not findings:
        errors = [f for f in verdict.get("findings", []) if f.get("kind") == "error"]
        if not errors:
            return None
        error = errors[0].get("error", "")
        return Target(errors[0]["config"], verdict["device"], "error:" + error_key(error), True, error_type(error), "")
    first = findings[0]
    mismatch = first["mismatches"][0]
    return Target(
        first["config"],
        verdict["device"],
        mismatch["kind"],
        mismatch["severity"] == "gross",
        path_section(mismatch["path"]),
        leaf_type(mismatch),
    )


def run_jobs(pool: CheckPool, jobs: list[dict]) -> dict[int, dict]:
    """Run jobs on the pool and return their results by job id."""
    results: dict[int, dict] = {}
    pool.run(iter(jobs), lambda r: results.__setitem__(r["id"], r))
    return results


def triage(
    source: str, target: Target, pool: CheckPool, other_builds: dict[str, str] | None = None, repeats: int = 3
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
    inference = target.config in CONFIGS and CONFIGS[target.config].inference
    for backend in LOCALIZATION:
        job([backend], target.device, f"backend:{backend}", inference)
    other = "cpu" if target.device == "cuda" else "cuda"
    job([target.config], other, f"device:{other}")
    tags = {j["id"]: j["tag"] for j in jobs}
    results = run_jobs(pool, jobs)
    by_tag = {tags[i]: r for i, r in results.items()}
    reproduced = sum(keeps_target(by_tag.get(f"repeat{i}", {}), target) for i in range(repeats))
    backends = {b: keeps_target(by_tag.get(f"backend:{b}", {}), replace(target, config=b)) for b in LOCALIZATION}
    first = next((b for b in LOCALIZATION if backends[b]), None)
    report = {
        "config": target.config,
        "device": target.device,
        "kind": target.kind,
        "reproduced": f"{reproduced} of {repeats}",
        "backends": backends,
        "component": COMPONENTS.get(first) if first else None,
        "other_device": {
            "device": other,
            "mismatch": keeps_target(by_tag.get(f"device:{other}", {}), target),
            "status": by_tag.get(f"device:{other}", {}).get("verdict", {}).get("status"),
        },
        "builds": {},
    }
    for name, path in (other_builds or {}).items():
        report["builds"][name] = check_with_build(source, target, path)
    return report


def check_with_build(source: str, target: Target, python_path: str, timeout: float = 900) -> dict:
    """Check a program under another PyTorch build, given the folders to put first on PYTHONPATH."""
    folder = Path(os.environ.get("TMPDIR", "/tmp")) / "torchparity-builds"
    folder.mkdir(parents=True, exist_ok=True)
    program = folder / f"program_{os.getpid()}_{next(job_ids)}.py"
    program.write_text(source)
    package = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (python_path, package) if p))
    command = [
        sys.executable,
        "-m",
        "torchparity",
        "check",
        str(program),
        "--device",
        target.device,
        "--configs",
        target.config,
        "--json",
    ]
    if target.kind == "accepts-invalid":
        command.append("--invalid-inputs")
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    finally:
        program.unlink(missing_ok=True)
    version = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.__version__)"], env=env, capture_output=True, text=True
    ).stdout.strip()
    verdict = _last_json_object(done.stdout)
    shows = keeps_target({"verdict": verdict}, target) if verdict else False
    return {"torch": version, "status": verdict.get("status", f"exit {done.returncode}"), "mismatch": shows}


def _last_json_object(text: str) -> dict:
    decoder = json.JSONDecoder()
    end = len(text.rstrip())
    start = text.rfind("{", 0, end)
    while start >= 0:
        try:
            value, stop = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            value, stop = None, -1
        if stop == end and isinstance(value, dict):
            return value
        start = text.rfind("{", 0, start)
    return {}
