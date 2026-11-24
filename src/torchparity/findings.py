import ast
import json
import time
from collections import defaultdict
from pathlib import Path

from torchparity.reduce import Reducer
from torchparity.repro_script import render_repro
from torchparity.triage import primary_target, triage
from torchparity.worker_pool import WorkerPool


def finding_folders(run: Path) -> list[Path]:
    """Return the finding folders of a run, gross mismatches first."""
    folders = [
        p for group in ("findings", "errors") for p in sorted((run / group).glob("*")) if (p / "verdict.json").exists()
    ]

    def rank(folder: Path) -> tuple:
        verdict = json.loads((folder / "verdict.json").read_text())
        gross = any(f.get("severity") == "gross" for f in verdict.get("findings", []))
        return (folder.parent.name != "findings", not gross, folder.name)

    return sorted(folders, key=rank)


def signature(source: str) -> str:
    """Return the sorted names of the functions and methods that fn calls, the key that groups duplicate findings."""
    tree = ast.parse(source)
    fn = next((s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == "fn"), tree)
    names = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            names.add(node.func.id)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            names.add(node.func.attr)
    return ", ".join(sorted(names))


def cluster_key(verdict: dict) -> tuple | None:
    """Return the configuration, kind, path section, and leaf type of the mismatch that a reduction targets."""
    target = primary_target(verdict)
    return None if target is None else (target.config, target.kind, target.section, target.leaf)


def reduce_run(
    run: Path, workers: int, limit: int | None = None, timeout: float = 300.0, per_cluster: int | None = None
) -> list[dict]:
    """Reduce up to limit unreduced findings of a run, with at most per_cluster reproduced ones in each cluster."""
    pool = WorkerPool(workers, run / "reduce-workers", timeout, recycle=400)
    done = []
    attempts = 0
    seen: dict[tuple | None, int] = defaultdict(int)
    try:
        for folder in finding_folders(run):
            if limit is not None and attempts >= limit:
                break
            verdict = json.loads((folder / "verdict.json").read_text())
            target = primary_target(verdict)
            if target is None:
                continue
            key = cluster_key(verdict)
            if (folder / "reduced.py").exists():
                seen[key] += 1
                continue
            if (folder / "reduced.json").exists() or (per_cluster is not None and seen[key] >= per_cluster):
                continue
            attempts += 1
            start = time.time()
            reducer = Reducer(pool, target)
            source = (folder / "program.py").read_text()
            if not reducer.fails([source])[0]:
                (folder / "reduced.json").write_text(json.dumps({"reproduced": False}) + "\n")
                continue
            reduced = reducer.reduce(source)
            (folder / "reduced.py").write_text(reduced)
            seen[key] += 1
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
                "signature": signature(reduced),
            }
            (folder / "reduced.json").write_text(json.dumps(record, indent=2) + "\n")
            (folder / "repro.py").write_text(render_repro(reduced, target.config, target.device))
            done.append({"folder": folder.name, **record})
            print(
                f"reduced {folder.name}: {record['lines']} lines, {reducer.checks} checks, {record['seconds']} s",
                flush=True,
            )
    finally:
        pool.close()
    return done


def group_findings(run: Path) -> list[dict]:
    """Group the reduced findings of a run by configuration, kind, path section, and the calls of fn."""
    grouped: dict[tuple, list[str]] = defaultdict(list)
    calls_of: dict[tuple, str] = {}
    for folder in finding_folders(run):
        path = folder / "reduced.json"
        if not path.exists() or not json.loads(path.read_text()).get("reproduced"):
            continue
        target = primary_target(json.loads((folder / "verdict.json").read_text()))
        if target is None:
            continue
        error = target.kind.startswith("error:")
        calls = signature((folder / "reduced.py").read_text())
        # The message and the location of a compile error already name its bug, whatever else fn calls.
        key = (target.config, target.kind[:80] if error else target.kind, target.section, "" if error else calls)
        grouped[key].append(f"{folder.parent.name}/{folder.name}")
        calls_of.setdefault(key, calls)
    out = [
        {
            "backend": "dynamo" if k[0] == "eager" else k[0].split("-")[0],
            "config": k[0],
            "kind": k[1],
            "section": k[2],
            "signature": calls_of[k],
            "count": len(v),
            "folders": v,
        }
        for k, v in grouped.items()
    ]
    out.sort(key=lambda g: -g["count"])
    return out


def triage_groups(run: Path, workers: int, builds: dict[str, str], timeout: float = 600.0) -> list[dict]:
    """Triage the first finding of each group and save the result beside its reduced program."""
    pool = WorkerPool(workers, run / "triage-workers", timeout, recycle=200)
    reports = []
    try:
        for group in group_findings(run):
            folder = run / group["folders"][0]
            if (folder / "triage.json").exists():
                reports.append(json.loads((folder / "triage.json").read_text()))
                continue
            verdict = json.loads((folder / "verdict.json").read_text())
            target = primary_target(verdict)
            if target is None:
                continue
            report = triage((folder / "reduced.py").read_text(), target, pool, builds)
            report.update({"folder": folder.name, "duplicates": group["folders"][1:], "count": group["count"]})
            (folder / "triage.json").write_text(json.dumps(report, indent=2) + "\n")
            reports.append(report)
            print(
                f"triaged {folder.name}: {report['component']}, reproduced {report['reproduced']}, "
                + ", ".join(
                    f"{k} {'mismatch' if v.get('mismatch') else v.get('status')}" for k, v in report["builds"].items()
                ),
                flush=True,
            )
    finally:
        pool.close()
    (run / "groups.json").write_text(json.dumps(group_findings(run), indent=2) + "\n")
    return reports
