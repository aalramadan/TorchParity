import itertools
import json
import os
import time
from collections import Counter
from pathlib import Path

from torchparity.worker_pool import WorkerPool

FAMILY_DEVICES = {"python": ("cpu",)}
FAMILY_TIMEOUT = {"tensor": 600.0, "python": 120.0}
FAMILY_RECYCLE = {"tensor": 150, "python": 1000}


def finding_folder(out: Path, result: dict) -> Path:
    """Return the folder that keeps the program and verdict of a result."""
    status = result["verdict"]["status"]
    group = {"mismatch": "findings", "error": "errors", "crash": "crashes", "timeout": "crashes"}[status]
    return out / group / f"{result['family']}-{result['device']}-{result['seed']}"


def save_result(out: Path, result: dict) -> Path | None:
    """Write the program and verdict of a result that needs a look, and return its folder."""
    status = result["verdict"]["status"]
    if status not in ("mismatch", "error", "crash", "timeout"):
        return None
    folder = finding_folder(out, result)
    folder.mkdir(parents=True, exist_ok=True)
    if result.get("source"):
        (folder / "program.py").write_text(result["source"])
    (folder / "verdict.json").write_text(json.dumps(result["verdict"], indent=2) + "\n")
    return folder


def family_devices(family: str, devices: tuple[str, ...]) -> tuple[str, ...]:
    """Return the requested devices that the programs of a family may run on."""
    return tuple(d for d in devices if d in FAMILY_DEVICES.get(family, devices))


def campaign_jobs(
    family: str,
    devices: tuple[str, ...],
    first_seed: int,
    cuda_share: float,
    timeout: float,
    configs: tuple[str, ...] = (),
):
    """Yield one job per seed, alternating devices by the share of seeds that run on the GPU.

    Jobs with configs run under those configurations in place of the ones that each program picks.
    """
    allowed = family_devices(family, devices)
    for i, seed in enumerate(itertools.count(first_seed)):
        if "cuda" in allowed and "cpu" in allowed:
            device = "cuda" if (seed * 7919) % 1000 < cuda_share * 1000 else "cpu"
        else:
            device = allowed[0]
        job = {"id": i, "family": family, "seed": seed, "device": device, "timeout": timeout}
        if configs:
            job["configs"] = list(configs)
        yield job


def campaign(
    family: str,
    out: Path,
    workers: int,
    minutes: float,
    devices: tuple[str, ...] = ("cpu", "cuda"),
    first_seed: int = 0,
    cuda_share: float = 0.6,
    max_jobs: int | None = None,
    configs: tuple[str, ...] = (),
) -> Counter:
    """Generate and check programs of a family for a number of minutes and save every finding."""
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    counts: Counter = Counter()
    started = time.time()
    last_report = [started]
    path = out / "results.jsonl"
    seeds = [json.loads(line)["seed"] for line in path.read_text().splitlines() if line] if path.exists() else []
    if seeds:
        first_seed = max(first_seed, max(seeds) + 1)
        print(f"{path} holds seeds up to {max(seeds)}; continuing at seed {first_seed}", flush=True)
    results = path.open("a")
    timeout = FAMILY_TIMEOUT.get(family, 600.0)

    def on_result(result: dict) -> None:
        verdict = result["verdict"]
        counts[verdict["status"]] += 1
        folder = save_result(out, result)
        flagged = [f for f in verdict.get("findings", []) if f["kind"] != "error"]
        gross = any(f.get("severity") == "gross" for f in flagged)
        record = {
            "family": result["family"],
            "seed": result["seed"],
            "device": result["device"],
            "status": verdict["status"],
            "seconds": result.get("seconds"),
            "configs": sorted({f["config"] for f in flagged}),
            "severity": "gross" if gross else "precision" if flagged else "",
            "folder": str(folder.relative_to(out)) if folder else None,
        }
        if verdict["status"] in ("invalid", "generator-error") and verdict.get("eager_error"):
            record["error"] = verdict["eager_error"][:200]
        results.write(json.dumps(record) + "\n")
        results.flush()
        now = time.time()
        if now - last_report[0] >= 30:
            last_report[0] = now
            done = sum(counts.values())
            print(
                f"progress {done} programs in {(now - started) / 60:.1f} min: "
                + ", ".join(f"{k} {v}" for k, v in counts.most_common()),
                flush=True,
            )

    pool = WorkerPool(workers, out / "workers", timeout, FAMILY_RECYCLE.get(family, 200))
    source = campaign_jobs(family, devices, first_seed, cuda_share, timeout, configs)
    if max_jobs is not None:
        source = itertools.islice(source, max_jobs)
    try:
        pool.run(source, on_result, until=started + minutes * 60)
    finally:
        pool.close()
        results.close()
    print(
        f"done {sum(counts.values())} programs: " + ", ".join(f"{k} {v}" for k, v in counts.most_common()), flush=True
    )
    return counts
