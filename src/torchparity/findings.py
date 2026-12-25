import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

from torchparity.child_check import check_in_child
from torchparity.crash_findings import crash_record, crash_target
from torchparity.device_access import usable_workers
from torchparity.finding_causes import cause_key
from torchparity.found_bugs import matching_bug
from torchparity.fuzz import FINDING_FOLDERS, counted, timeout_folders, timeout_line
from torchparity.inductor_bisect import cause_text
from torchparity.inductor_options import options_text, without_options
from torchparity.reduce import CRASH, Reducer, Target, matching_difference
from torchparity.repro_script import render_repro
from torchparity.run_folder import quoted, read_json, write_json, write_text
from torchparity.triage import bisect_finding, check_with_build, primary_target, triage
from torchparity.worker_pool import WorkerPool


def finding_folders(run: Path) -> list[Path]:
    """Return the finding folders of a run with a readable verdict, gross mismatches first."""
    verdicts = {
        p: read_json(p / "verdict.json")
        for group in FINDING_FOLDERS
        for p in sorted((run / group).glob("*"))
        if (p / "verdict.json").exists()
    }

    def rank(folder: Path) -> tuple:
        gross = any(f.get("severity") == "gross" for f in (verdicts[folder] or {}).get("findings", []))
        return (FINDING_FOLDERS.index(folder.parent.name), not gross, folder.name)

    return sorted((p for p, v in verdicts.items() if v is not None), key=rank)


def verdict_of(folder: Path) -> dict:
    """Return the saved verdict of a finding folder, or an empty verdict when it is damaged."""
    return read_json(folder / "verdict.json") or {}


def reduction_of(folder: Path) -> dict | None:
    """Return the record of the reduction of a finding, or None without one or without its reduced program."""
    record = read_json(folder / "reduced.json")
    if record and record.get("reproduced") and not (folder / "reduced.py").exists():
        return None
    return record


def target_of(folder: Path, verdict: dict) -> Target | None:
    """Return what a reduction of a finding keeps: its mismatch, its compile error, or the signal of its crash."""
    if verdict.get("status") == "crash":
        device = verdict.get("device", "cpu")
        return crash_target(crash_record(folder, device, verdict.get("eager_error"), verdict.get("stage")), device)
    return primary_target(verdict)


def saved_target(folder: Path, verdict: dict) -> Target | None:
    """Return the target of a finding from its saved files alone, without rerunning a crash."""
    if verdict.get("status") == "crash":
        return crash_target(read_json(folder / "crash.json") or {}, verdict.get("device", "cpu"))
    return primary_target(verdict)


def crash_frames(source: str, target: Target) -> list[str]:
    """Return the innermost frames of the stack of a reduced crash, rerun once in a child process."""
    _, (result,) = check_in_child([{"source": source, "device": target.device, "config": target.config}])
    return result.get("frames", []) if result.get("status") == "crash" else []


def cluster_key(verdict: dict) -> tuple | None:
    """Return the configuration, kind, path section, and leaf type of the mismatch that a reduction targets."""
    target = primary_target(verdict)
    return None if target is None else (without_options(target.config), target.kind, target.section, target.leaf)


PER_GROUP = 2
PROGRESS_SECONDS = 30.0
NOT_REPEATED = "the first check of the reduction did not show the difference"
SAME_GROUP = "same group, not reduced"


def reduce_plan(
    run: Path, limit: int | None, per_group: int | None, attempted: frozenset[Path] = frozenset()
) -> tuple[list[tuple[Path, Target]], list[Path]]:
    """Return the findings to reduce now with their targets, and the findings of full groups left unreduced.

    A group here is the configuration, kind, section, and value type of the difference, the key known before
    a reduction. A finding whose first check failed in an earlier run is tried once more.
    """
    chosen: list[tuple[Path, Target]] = []
    skipped: list[Path] = []
    seen: dict[tuple, int] = defaultdict(int)
    for folder in finding_folders(run):
        if not (folder / "program.py").exists():
            continue
        record = reduction_of(folder)
        verdict = verdict_of(folder)
        target = saved_target(folder, verdict) if record is not None else target_of(folder, verdict)
        if target is None:
            continue
        key = (without_options(target.config), target.kind, target.section, target.leaf)
        if record and record.get("reproduced"):
            seen[key] += 1
            continue
        retry = record is None or record.get("reason") == SAME_GROUP or record.get("retry")
        if not retry or folder in attempted:
            continue
        if per_group is not None and seen[key] >= per_group:
            skipped.append(folder)
            continue
        if limit is not None and len(chosen) >= limit:
            continue
        seen[key] += 1
        chosen.append((folder, target))
    return chosen, skipped


class ProgressPool:
    """The pool of one reduction, which prints its progress now and then and sends no check after a deadline.

    It also sends no check once stop is set, as after Ctrl+C.
    """

    def __init__(self, pool, deadline: float | None, progress: Callable[[], str], stop: threading.Event):
        self.pool = pool
        self.workers = pool.workers
        self.deadline = deadline
        self.progress = progress
        self.stop = stop
        self.stopped = False
        self.last = time.time()

    def run(self, jobs: Iterator[dict], on_result: Callable[[dict], None]) -> None:
        """Pass the jobs to the pool until the deadline, and print the progress at most every PROGRESS_SECONDS."""

        def until_deadline():
            for job in jobs:
                if self.stop.is_set():
                    return
                if self.deadline is not None and time.time() >= self.deadline:
                    self.stopped = True
                    return
                yield job

        def reported(result: dict) -> None:
            on_result(result)
            now = time.time()
            if now - self.last >= PROGRESS_SECONDS:
                self.last = now
                print(self.progress(), flush=True)

        self.pool.run(until_deadline(), reported)


def reduce_run(
    run: Path,
    workers: int,
    limit: int | None = None,
    timeout: float = 300.0,
    per_group: int | None = PER_GROUP,
    minutes: float | None = None,
) -> list[dict]:
    """Reduce the findings of a run, one finding per worker at a time, at most per_group in each group.

    With minutes, no finding starts after the limit, and a reduction in progress keeps the smallest program found.
    """
    deadline = None if minutes is None else time.time() + minutes * 60
    stop = threading.Event()
    chosen, skipped = reduce_plan(run, limit, per_group)
    count = usable_workers(max(1, min(workers, len(chosen))), {target.device for _, target in chosen})
    budget = "every finding" if per_group is None else f"at most {per_group} findings of each group"
    print(f"reducing {counted(len(chosen), 'finding')} with {counted(count, 'worker')}, {budget}", flush=True)
    timeouts = timeout_folders(run)
    if timeouts:
        print(timeout_line(timeouts), flush=True)
    for folder in finding_folders(run):
        if not (folder / "program.py").exists():
            print(f"skipped {folder}: the folder holds no program.py", flush=True)
    pools: Queue = Queue()
    for i in range(count):
        pools.put(WorkerPool(1, run / "reduce-workers" / str(i), timeout, recycle=400))

    def reduce_one(job: tuple[Path, Target]) -> dict | None:
        if deadline is not None and time.time() >= deadline:
            return None
        pool = pools.get()
        try:
            return reduce_finding(*job, pool, deadline, stop)
        finally:
            pools.put(pool)

    done: list[dict] = []
    attempted: set[Path] = set()
    try:
        # A group whose chosen findings failed their first check gets the next of its findings in another round.
        while chosen and (deadline is None or time.time() < deadline):
            attempted |= {folder for folder, _ in chosen}
            with ThreadPoolExecutor(count) as threads:
                try:
                    done += [d for d in threads.map(reduce_one, chosen) if d]
                except KeyboardInterrupt:
                    # The threads would otherwise finish their reductions before the command ends.
                    stop.set()
                    print("stopping the reductions in progress", flush=True)
                    raise
            left = None if limit is None else limit - len(attempted)
            chosen, skipped = reduce_plan(run, left, per_group, frozenset(attempted)) if left != 0 else ([], skipped)
    finally:
        while not pools.empty():
            pools.get().close()
    if deadline is not None and time.time() >= deadline:
        left = len(reduce_plan(run, None, per_group)[0])
        if left:
            print(
                f"stopped at the limit of {minutes:g} minutes; torchparity reduce {quoted(run)} reduces the "
                f"{counted(left, 'finding')} left",
                flush=True,
            )
    for folder in skipped:
        write_json(folder / "reduced.json", {"reproduced": False, "reason": SAME_GROUP})
    if skipped:
        names = ", ".join(f.name for f in skipped[:8]) + (f" and {len(skipped) - 8} more" if len(skipped) > 8 else "")
        print(
            f"left {counted(len(skipped), 'finding')} of the same groups unreduced ({names}); --all reduces them",
            flush=True,
        )
    return done


def reduce_finding(
    folder: Path, target: Target, pool, deadline: float | None = None, stop: threading.Event | None = None
) -> dict | None:
    """Reduce one finding with a pool, save reduced.py, reduced.json, and repro.py, and return its record.

    After the deadline the reduction sends no more checks and saves the smallest program that kept the target.
    Once stop is set, it sends no more checks and saves nothing, so that a later reduce starts it again.
    """
    stop = stop or threading.Event()
    start = time.time()
    source = (folder / "program.py").read_text()

    def progress() -> str:
        lines = min((s.count("\n") for s in reducer.differences), default=source.count("\n"))
        minutes = (time.time() - start) / 60
        return f"reducing {folder.name}: {reducer.checks} checks in {minutes:.1f} min, {lines} lines left"

    limited = ProgressPool(pool, deadline, progress, stop)
    reducer = Reducer(limited, target)
    first = reducer.fails([source])[0]
    if limited.stopped or stop.is_set():
        return None
    if not first:
        earlier = read_json(folder / "reduced.json") or {}
        # A first check may fail on a busy machine; the next run tries once more before giving up.
        write_json(folder / "reduced.json", {"reproduced": False, "reason": NOT_REPEATED, "retry": not earlier})
        print(f"kept {folder.name} unreduced: {NOT_REPEATED}", flush=True)
        return None
    reduced = reducer.reduce(source)
    if stop.is_set():
        return None
    write_text(folder / "reduced.py", reduced)
    record = {
        "reproduced": True,
        "config": target.config,
        "device": target.device,
        "kind": target.kind,
        "gross": target.gross,
        "section": target.section,
        "leaf": target.leaf,
        "checks": reducer.checks,
        "seconds": round(time.time() - start, 1),
        "lines": reduced.count("\n"),
        "difference": reducer.differences.get(reduced),
    }
    if limited.stopped:
        record["stopped_at_limit"] = True
    if target.kind.startswith(CRASH):
        record["frames"] = crash_frames(reduced, target)
    write_json(folder / "reduced.json", record)
    difference = record["difference"] or {}
    path, allowed = difference.get("path", ""), difference.get("allowed")
    random = bool(verdict_of(folder).get("random"))
    script = render_repro(reduced, target.config, target.device, path, target.kind, random, allowed)
    write_text(folder / "repro.py", script)
    ending = ", stopped at the time limit" if limited.stopped else ""
    print(
        f"reduced {folder.name}: {record['lines']} lines, {reducer.checks} checks, {record['seconds']} s{ending}",
        flush=True,
    )
    return {"folder": folder.name, **record}


def complete_reductions(run: Path, workers: int = 2) -> int:
    """Check once each reduced finding whose record lacks its difference or the innermost cause of its error.

    Reductions made before the records held these facts get them here; return how many were checked.
    """
    pending = []
    for folder in finding_folders(run):
        record = reduction_of(folder) or {}
        target = saved_target(folder, verdict_of(folder)) if record.get("reproduced") else None
        if target is None or target.kind.startswith(CRASH):
            continue
        error = target.kind.startswith("error:")
        if (error and "cause" in record) or (not error and "difference" in record):
            continue
        pending.append((folder, record, target))
    if not pending:
        return 0
    print(f"checking {len(pending)} reduced findings once to record their difference or cause", flush=True)
    items = [
        {
            "source": (folder / "reduced.py").read_text(),
            "device": target.device,
            "config": target.config,
            "invalid_inputs": target.kind == "accepts-invalid",
        }
        for folder, _, target in pending
    ]
    results = checks_in_children(items, workers)
    for (folder, record, target), result in zip(pending, results, strict=True):
        record["difference"] = matching_difference(result.get("verdict", {}), target)
        if target.kind.startswith("error:"):
            record["cause"] = result.get("cause")
        write_json(folder / "reduced.json", record)
    return len(pending)


def checks_in_children(items: list[dict], workers: int, python_path: str = "") -> list[dict]:
    """Check items in up to workers child processes at once and return one result per item, in order."""
    count = usable_workers(max(1, min(workers, len(items))), {item["device"] for item in items})
    chunks = [items[i::count] for i in range(count)]
    with ThreadPoolExecutor(count) as threads:
        done = list(threads.map(lambda chunk: check_in_child(chunk, python_path)[1], chunks))
    results: list[dict] = [{}] * len(items)
    for i, found in enumerate(done):
        for j, result in enumerate(found):
            results[i + j * count] = result
    return results


def group_findings(run: Path) -> list[dict]:
    """Group the reduced findings of a run by the stage, the kind, and the cause of their difference.

    A finding of a bug found before never joins one that no known bug explains, which its title would hide.
    """
    grouped: dict[tuple, list[str]] = defaultdict(list)
    first_config: dict[tuple, str] = {}
    for folder in finding_folders(run):
        record = reduction_of(folder) or {}
        if not record.get("reproduced"):
            continue
        verdict = verdict_of(folder)
        target = saved_target(folder, verdict)
        if target is None:
            continue
        if not record.get("difference"):
            record["difference"] = matching_difference(verdict, target)
        source = (folder / "reduced.py").read_text()
        key = (*cause_key(verdict, target, record, source), matching_bug(verdict, source))
        grouped[key].append(f"{folder.parent.name}/{folder.name}")
        first_config.setdefault(key, target.config)
    out = []
    for (stage, kind, cause, bug), folders in grouped.items():
        out.append(
            {
                "stage": stage,
                "kind": kind,
                "cause": cause,
                "config": first_config[(stage, kind, cause, bug)],
                "count": len(folders),
                "folders": folders,
                "bug": bug.id if bug else None,
                "title": bug.title if bug else None,
            }
        )
    out.sort(key=lambda g: (g["bug"] is not None, -g["count"]))
    return out


def triage_groups(
    run: Path, workers: int, builds: dict[str, str], timeout: float = 600.0, devices: tuple[str, ...] | None = None
) -> list[dict]:
    """Triage the first finding of each group and save the result beside its reduced program.

    A group triaged before gets only the builds and the cause inside Inductor that its saved result lacks.
    """
    reports = []
    groups = group_findings(run)
    checked_on = {verdict_of(run / group["folders"][0]).get("device", "cpu") for group in groups}
    pool = WorkerPool(usable_workers(workers, checked_on), run / "triage-workers", timeout, recycle=200)
    try:
        for number, group in enumerate(groups, 1):
            folder = run / group["folders"][0]
            saved = read_json(folder / "triage.json")
            target = target_of(folder, verdict_of(folder))
            if target is None:
                continue
            source = (folder / "reduced.py").read_text()
            missing = {name: path for name, path in builds.items() if name not in (saved or {}).get("builds", {})}
            uncaused = saved is not None and "inductor_cause" not in saved and "backends" in saved
            if saved is not None and not missing and not uncaused:
                reports.append(saved)
                continue
            label = f"group {number} of {len(groups)}, {group['folders'][0]} ({group['stage']} {group['kind']})"
            if saved is not None:
                if missing:
                    print(f"checking {label} on {', '.join(missing)}", flush=True)
                for name, path in missing.items():
                    saved["builds"][name] = check_with_build(source, target, path)
                if uncaused:
                    print(f"looking for the cause of {label}", flush=True)
                    saved["inductor_cause"] = bisect_finding(source, target, saved["backends"])
                report = saved
            else:
                print(f"triaging {label}", flush=True)
                report = triage(source, target, pool, builds, devices=devices)
                report.update({"folder": folder.name, "duplicates": group["folders"][1:], "count": group["count"]})
            write_json(folder / "triage.json", report)
            reports.append(report)
            print("  " + triage_line(report), flush=True)
    finally:
        pool.close()
    write_json(run / "groups.json", group_findings(run))
    return reports


def triage_line(report: dict) -> str:
    """Return one line on a triaged group: whether it repeats, its component and cause, and each other build."""
    builds = "; ".join(
        f"{name} ({result.get('torch')}): {'shows it' if result.get('mismatch') else 'does not show it'}"
        for name, result in report["builds"].items()
    )
    if report["reproduced"].startswith("0 "):
        line = f"the difference no longer repeats on this build: {report['reproduced']} repeats showed it"
    else:
        line = f"repeats {report['reproduced']}, first shown by {report['component'] or 'no single backend'}"
        if report.get("inductor_cause"):
            line += f"; {cause_text(report['inductor_cause'])}"
        if report.get("options_needed") is not None:
            line += f"; {options_text(report['options_needed'])}"
    return line + (f"; {builds}" if builds else "")
