import itertools
import json
import os
import time
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from torchparity.child_check import build_of
from torchparity.compile_configs import find_config, resolve_configs
from torchparity.device_access import usable_workers
from torchparity.found_bugs import FOUND_BUGS, GONE, TEMPLATES_VARIABLE, probe_states
from torchparity.preflight import (
    GENERATED,
    UNAVAILABLE_VARIABLE,
    PreflightFailed,
    environment_key,
    failed_pairs,
    missing_piece,
    optional_pairs,
    problem_line,
    required_pairs,
)
from torchparity.run_folder import (
    RUN_RECORD,
    latest_records,
    lock_run,
    open_results,
    quoted,
    read_json,
    read_results,
    same_build,
    write_json,
    write_text,
)
from torchparity.worker_pool import WorkerPool

FAMILY_DEVICES = {"python": ("cpu",)}
FAMILY_TIMEOUT = {"tensor": 600.0, "python": 120.0}
FAMILY_RECYCLE = {"tensor": 150, "python": 1000}
FINDING_FOLDERS = ("findings", "errors", "crashes")
# A worker restarts for the other device only once none of the waiting jobs, this many per worker, needs its own.
JOBS_AHEAD = 16
ENVIRONMENT = "environment"


def counted(number: int, noun: str) -> str:
    """Return a number with its noun, in the plural unless the number is 1."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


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
        write_text(folder / "program.py", result["source"])
    write_json(folder / "verdict.json", result["verdict"])
    return folder


def family_devices(family: str, devices: tuple[str, ...]) -> tuple[str, ...]:
    """Return the requested devices that the programs of a family may run on."""
    return tuple(d for d in devices if d in FAMILY_DEVICES.get(family, devices))


def job_devices(family: str, devices: tuple[str, ...], configs: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Return the devices of a campaign: those of the family on which a requested configuration applies."""
    allowed = family_devices(family, devices)
    return tuple(d for d in allowed if not configs or resolve_configs(list(configs), d))


def campaign_jobs(
    family: str,
    devices: tuple[str, ...],
    first_seed: int,
    cuda_share: float,
    timeout: float,
    configs: tuple[str, ...] = (),
    recheck: Iterable[int] = (),
):
    """Yield one job per seed, the seeds to check again first, alternating devices by the share of the GPU.

    Jobs with configs run under those configurations in place of the ones that each program picks.
    """
    allowed = job_devices(family, devices, configs)
    for i, seed in enumerate(itertools.chain(recheck, itertools.count(first_seed))):
        if "cuda" in allowed and "cpu" in allowed:
            device = "cuda" if (seed * 7919) % 1000 < cuda_share * 1000 else "cpu"
        else:
            device = allowed[0]
        job = {"id": i, "family": family, "seed": seed, "device": device, "timeout": timeout}
        if configs:
            job["configs"] = list(configs)
        yield job


def seeds_to_recheck(records: list[dict], starts: list[int], rechecked: list[int]) -> tuple[list[int], list[int]]:
    """Return the seeds that a stopped run dispatched without a result, and those already checked again once.

    Each campaign checks the seeds from its first seed on in order, so a seed below the highest saved seed
    of its campaign that has no record was in flight when the run stopped.
    """
    seen = {r["seed"] for r in records}
    if not seen:
        return [], []
    # The machine failed these checks, for example by a lack of memory, and says nothing about their programs.
    failed = {r["seed"] for r in latest_records(records) if r.get("status") == ENVIRONMENT}
    # Without a record of its campaigns, a run folder starts at its lowest saved seed.
    bounds = sorted(set(starts)) or [min(seen)]
    missing = []
    for start, end in zip(bounds, [*bounds[1:], None], strict=True):
        inside = [s for s in seen if s >= start and (end is None or s < end)]
        if inside:
            missing += [s for s in range(start, max(inside)) if s not in seen]
    missing = sorted(set(missing) | failed)
    again = set(rechecked)
    return [s for s in missing if s not in again], [s for s in missing if s in again]


def campaign(
    family: str,
    out: Path,
    workers: int,
    minutes: float,
    devices: tuple[str, ...] = ("cpu", "cuda"),
    first_seed: int = 0,
    cuda_share: float = 0.6,
    max_jobs: int | None = None,
    all_templates: bool = False,
    configs: tuple[str, ...] = (),
    timeout: float | None = None,
) -> Counter:
    """Generate and check programs of a family for a number of minutes and save every finding.

    A check that runs longer than timeout seconds, by default the one of the family, counts as a timeout.
    """
    lock = lock_run(out, "fuzz")
    before = {name: os.environ.get(name) for name in (TEMPLATES_VARIABLE, UNAVAILABLE_VARIABLE)}
    try:
        return _campaign(
            family, out, workers, minutes, devices, first_seed, cuda_share, max_jobs, all_templates, configs, timeout
        )
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        lock.close()


def check_compilers(
    family: str, out: Path, devices: tuple[str, ...], configs: tuple[str, ...], record: dict, build: dict
) -> list[str]:
    """Compile a trivial program for each configuration that a campaign may use; return the pairs to leave out.

    A requested configuration, or Inductor for generated programs, that fails stops the campaign with
    PreflightFailed. The passed pairs stay in the run record for the same build and compiler variables.
    """
    required = required_pairs(devices, configs or (GENERATED,))
    optional = optional_pairs(devices) if family == "tensor" and not configs else []
    key = environment_key(build)
    cached = record.get("preflight", {})
    passed = set(cached.get("passed", [])) if cached.get("key") == key else set()
    pending = [k for k in required + optional if k not in passed]
    failures = {}
    if pending:
        print(f"checking that this machine compiles for {', '.join(pending)}", flush=True)
        failures = failed_pairs(pending)
    record["preflight"] = {"key": key, "passed": sorted(passed | {k for k in pending if k not in failures})}
    blocking = [k for k in required if k in failures]
    if blocking:
        write_json(out / RUN_RECORD, record)
        raise PreflightFailed("\n".join(problem_line(k, failures[k]) for k in blocking))
    left = [k for k in optional if k in failures]
    for k in left:
        device, name = k.split(":", 1)
        print(f"left out {name} on {device}: this machine lacks {missing_piece(name, failures[k])}", flush=True)
    return left


def templates_to_switch(family: str, record: dict, build: dict, all_templates: bool) -> list[str]:
    """Return the found bugs whose left-out templates a run switches on: those that the build no longer has.

    The probes run once per build in child processes; their answers stay in the run record.
    """
    bugs = [bug for bug in FOUND_BUGS if bug.family == family]
    if all_templates:
        print(f"switched on the templates of every bug found before ({len(bugs)})", flush=True)
        return [bug.id for bug in bugs]
    saved = record.get("found_bugs", {})
    if same_build(saved.get("build", {}), build):
        states = saved.get("states", {})
    else:
        print(f"probing {counted(len(bugs), 'bug')} found before on PyTorch {build.get('torch')}", flush=True)
        _, states = probe_states(bugs)
        record["found_bugs"] = {"build": build, "states": states}
    gone = [bug.id for bug in bugs if states.get(bug.id) == GONE]
    kept = [bug.id for bug in bugs if states.get(bug.id) != GONE]
    if gone:
        print(f"switched on the templates of {', '.join(gone)}: this build no longer shows these bugs", flush=True)
    if kept:
        print(
            f"left out the templates of {counted(len(kept), 'bug')} that this build still shows ({', '.join(kept)}); "
            "--all-templates switches them on",
            flush=True,
        )
    return gone


def _campaign(
    family: str,
    out: Path,
    workers: int,
    minutes: float,
    devices: tuple[str, ...],
    first_seed: int,
    cuda_share: float,
    max_jobs: int | None,
    all_templates: bool,
    configs: tuple[str, ...],
    timeout: float | None,
) -> Counter:
    counts: Counter = Counter()
    # A folder may also hold the findings of check --out, whose seeds are names of program files.
    records = [r for r in read_results(out) if r.get("family") == family and type(r.get("seed")) is int]
    record = read_json(out / RUN_RECORD) or {}
    campaigns = record.get("campaigns", [])
    if records:
        highest = max(r["seed"] for r in records)
        first_seed = max(first_seed, highest + 1)
        print(f"{out / 'results.jsonl'} holds seeds up to {highest}; continuing at seed {first_seed}", flush=True)
    recheck, given_up = seeds_to_recheck(records, [c["first_seed"] for c in campaigns], record.get("rechecked", []))
    if recheck:
        print(f"checking again {counted(len(recheck), 'seed')} that a stopped run left without a result", flush=True)
    if given_up:
        print(
            f"left out {counted(len(given_up), 'seed')} that stopped twice without a result: {given_up[:10]}",
            flush=True,
        )
    build = build_of()
    if record.get("build") and not same_build(record["build"], build):
        print(
            f"note: this run was started with PyTorch {record['build'].get('torch')}; "
            f"the programs checked from now on run on PyTorch {build.get('torch')}",
            flush=True,
        )
    devices = job_devices(family, devices, configs)
    os.environ[UNAVAILABLE_VARIABLE] = ",".join(check_compilers(family, out, devices, configs, record, build))
    switched = templates_to_switch(family, record, build, all_templates)
    os.environ[TEMPLATES_VARIABLE] = ",".join(switched)
    started = time.time()
    campaigns.append(
        {
            "first_seed": first_seed,
            "build": build,
            "templates_of_found_bugs": switched,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    record.update(
        family=family,
        build=build,
        campaigns=campaigns,
        rechecked=record.get("rechecked", []),
    )
    write_json(out / RUN_RECORD, record)
    usable = usable_workers(workers, devices)
    print(
        f"checking {family} programs on {', '.join(devices)} with PyTorch {build.get('torch')} for {minutes:g} minutes"
        + (" with one worker, since a TPU serves one process at a time" if usable < workers else ""),
        flush=True,
    )
    last_report = [started]
    results = open_results(out)
    timeout = timeout or FAMILY_TIMEOUT.get(family, 600.0)

    def on_result(result: dict) -> None:
        verdict = result["verdict"]
        counts[verdict["status"]] += 1
        answered.add(result["seed"])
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
        if verdict["status"] in ("invalid", "generator-error", ENVIRONMENT) and verdict.get("eager_error"):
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

    ahead = JOBS_AHEAD if len(devices) > 1 else 1
    pool = WorkerPool(usable, out / "workers", timeout, FAMILY_RECYCLE.get(family, 200), ahead)
    taken: list[int] = []
    answered: set[int] = set()

    def taking(jobs):
        for job in jobs:
            taken.append(job["seed"])
            yield job

    source = taking(campaign_jobs(family, devices, first_seed, cuda_share, timeout, configs, recheck))
    if max_jobs is not None:
        source = itertools.islice(source, max_jobs)
    interruption = None
    try:
        pool.run(source, on_result, until=started + minutes * 60)
    except KeyboardInterrupt as exc:
        interruption = exc
    finally:
        pool.close()
        results.close()
        # The pool takes jobs ahead of its workers; a seed still in its queue was never sent.
        waiting = {job["seed"] for job in pool.pending}
        lost = {s for s in taken if s in set(recheck) and s not in answered and s not in waiting}
        if lost:
            record["rechecked"] = sorted(set(record["rechecked"]) | lost)
            write_json(out / RUN_RECORD, record)
    totals = ", ".join(f"{k} {v}" for k, v in counts.most_common())
    if interruption is not None:
        print(f"interrupted after {sum(counts.values())} programs: {totals}", flush=True)
        print(closing_line(out), flush=True)
        raise interruption
    print(f"done {sum(counts.values())} programs: {totals}", flush=True)
    print(closing_line(out), flush=True)
    return counts


def closing_line(out: Path) -> str:
    """Return the lines that name the findings saved in a run folder and the next command."""
    saved = {name: sum(1 for p in (out / name).glob("*") if p.is_dir()) for name in FINDING_FOLDERS}
    if not any(saved.values()):
        return f"saved the outcome of each program in {out / 'results.jsonl'}; no finding yet"
    parts = ", ".join(f"{name}/ {count}" for name, count in saved.items() if count)
    line = f"saved {sum(saved.values())} findings in {out} ({parts})"
    timeouts = timeout_folders(out)
    if sum(saved.values()) > len(timeouts):
        line += f"; next: torchparity reduce {quoted(out)}"
    return line + (f"\n{timeout_line(timeouts)}" if timeouts else "")


def timeout_folders(out: Path) -> list[Path]:
    """Return the finding folders of the checks that ran out of time, which no reduction shrinks."""
    folders = sorted(p for p in (out / "crashes").glob("*") if p.is_dir())
    return [p for p in folders if (read_json(p / "verdict.json") or {}).get("status") == "timeout"]


def recheck_command(folder: Path) -> str:
    """Return the command that checks the program of a timeout again, with three times the time of its family."""
    verdict = read_json(folder / "verdict.json") or {}
    stage = verdict.get("stage")
    configs = f" --configs {stage}" if find_config(stage) else ""
    seconds = 3 * FAMILY_TIMEOUT.get(verdict.get("family", ""), 600.0)
    device = verdict.get("device", "cpu")
    return f"torchparity check {quoted(folder / 'program.py')} --device {device}{configs} --timeout {seconds:g}"


def timeout_line(folders: list[Path]) -> str:
    """Return the line that names the timeouts of a run and the command that rechecks the first one."""
    names = ", ".join(f.name for f in folders[:8]) + (f" and {len(folders) - 8} more" if len(folders) > 8 else "")
    return (
        f"{counted(len(folders), 'timeout')} in crashes/, which no reduction shrinks ({names}); "
        f"recheck one with more time: {recheck_command(folders[0])}"
    )
