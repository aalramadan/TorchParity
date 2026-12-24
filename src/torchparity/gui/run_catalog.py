import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

from torchparity.findings import group_findings
from torchparity.fuzz import FINDING_FOLDERS
from torchparity.gui.results_follower import ResultsFollower, writer_alive
from torchparity.run_folder import RESULTS, RUN_RECORD, read_json

FOLDER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
GROUPS = "groups.json"


class NotFound(LookupError):
    """A run, a finding folder, or a route that the server does not have."""


@dataclass
class ServedRun:
    """A run folder that the interface shows, with its id in the addresses of the page."""

    id: str
    path: Path
    follower: ResultsFollower
    groups_stamp: tuple | None = None
    groups: list[dict] = field(default_factory=list)
    groups_lock: threading.Lock = field(default_factory=threading.Lock)


class RunCatalog:
    """The run folders behind the pages, each read only from the files that a run writes."""

    def __init__(self, paths: list[Path]) -> None:
        missing = [str(p) for p in paths if not (p / RESULTS).is_file()]
        if missing:
            raise ValueError(f"no run folder with {RESULTS}: {', '.join(missing)}")
        self.runs: dict[str, ServedRun] = {}
        for path in paths:
            name = _id_part(path.resolve().name)
            run_id, number = name, 2
            while run_id in self.runs:
                run_id, number = f"{name}-{number}", number + 1
            self.runs[run_id] = ServedRun(run_id, path.resolve(), ResultsFollower(path.resolve()))

    def run(self, run_id: str) -> ServedRun:
        """Return the served run of an id, or raise NotFound."""
        served = self.runs.get(run_id)
        if served is None:
            raise NotFound(f"no run {run_id!r}")
        return served

    def finding_folder(self, run_id: str, folder: str) -> tuple[ServedRun, Path]:
        """Return the run and the path of a finding folder, or raise NotFound."""
        served = self.run(run_id)
        path = finding_path(served.path, folder)
        if path is None:
            raise NotFound(f"no finding folder {folder!r} in run {run_id!r}")
        return served, path

    def runs_page(self) -> dict:
        """Return the Runs page: each run with its counts by status, read on from where the last call ended."""
        return {"runs": [self.run_summary(served) for served in self.runs.values()]}

    def run_summary(self, served: ServedRun) -> dict:
        """Return one run with its build, its campaigns, its counts by status, and its saved folders."""
        served.follower.read_new()
        record = read_json(served.path / RUN_RECORD) or {}
        campaigns = record.get("campaigns", [])
        saved = {kind: _folder_count(served.path / kind) for kind in FINDING_FOLDERS}
        return {
            "id": served.id,
            "path": str(served.path),
            "family": record.get("family"),
            "build": _build_label(record.get("build")),
            "campaigns": len(campaigns),
            "started": campaigns[0].get("started") if campaigns else None,
            "programs": len(served.follower.latest),
            "counts": served.follower.counts(),
            "damaged_lines": served.follower.damaged,
            "bytes_read": served.follower.offset,
            "saved": saved,
            "writer": writer_alive(served.path),
        }

    def groups_of(self, served: ServedRun) -> tuple[list[dict], str]:
        """Return the groups of a run and where they come from: groups.json of triage, or the reduced findings."""
        saved = served.path / GROUPS
        if saved.is_file():
            groups = _list_json(saved)
            if groups is not None:
                return [_group_fields(g, served.path) for g in groups], GROUPS
        stamp = _folders_stamp(served.path)
        with served.groups_lock:
            if stamp != served.groups_stamp:
                served.groups = [_group_fields(g, served.path) for g in group_findings(served.path)]
                served.groups_stamp = stamp
            return served.groups, "reduced findings"

    def groups_page(self, run_id: str) -> dict:
        """Return the Groups page: the groups of findings of a run and every saved finding folder."""
        served = self.run(run_id)
        served.follower.read_new()
        cached, source = self.groups_of(served)
        groups = [dict(g) for g in cached]
        for group in groups:
            triage = read_json(served.path / group["folders"][0] / "triage.json") if group["folders"] else None
            group["triage"] = (
                {"reproduced": triage.get("reproduced"), "component": triage.get("component")} if triage else None
            )
        grouped = {folder: number for number, g in enumerate(groups) for folder in g["folders"]}
        findings = []
        for record in served.follower.records():
            folder = record.get("folder")
            if finding_path(served.path, folder) is None:
                continue
            reduced = read_json(served.path / folder / "reduced.json")
            findings.append(
                {
                    "folder": folder,
                    "status": record["status"],
                    "severity": record.get("severity") or "",
                    "configs": record.get("configs") or [],
                    "seed": record["seed"],
                    "device": record.get("device"),
                    "reduced": bool(reduced and reduced.get("reproduced")),
                    "lines": reduced.get("lines") if reduced else None,
                    "group": grouped.get(folder),
                    "report": (served.path / folder / "report.md").is_file(),
                }
            )
        findings.sort(
            key=lambda f: (FINDING_FOLDERS.index(f["folder"].split("/")[0]), f["severity"] != "gross", f["folder"])
        )
        return {"run": run_id, "path": str(served.path), "source": source, "groups": groups, "findings": findings}

    def group_of(self, served: ServedRun, folder: str) -> dict | None:
        """Return the group whose folders hold a finding folder, or None."""
        groups, _ = self.groups_of(served)
        return next((g for g in groups if folder in g["folders"]), None)


def finding_path(run: Path, folder: object) -> Path | None:
    """Return the path of a finding folder named as KIND/NAME, such as findings/tensor-cpu-7, or None.

    A folder counts only when it and all its files lie in the run folder, so that no name or link leads out of it.
    """
    kind, _, name = folder.partition("/") if isinstance(folder, str) else ("", "", "")
    if kind not in FINDING_FOLDERS or not FOLDER_NAME.fullmatch(name):
        return None
    path = run / kind / name
    if not (path / "verdict.json").is_file() or not path.resolve().is_relative_to(run):
        return None
    with os.scandir(path) as entries:
        links = [Path(entry.path) for entry in entries if entry.is_symlink()]
    return path if all(link.resolve().is_relative_to(run) for link in links) else None


def _group_fields(group: dict, run: Path) -> dict:
    folders = group.get("folders")
    folders = folders if isinstance(folders, list) else []
    # groups.json of older runs named the stage `backend` and the cause `signature`.
    return {
        "stage": group.get("stage") or group.get("backend") or "",
        "kind": group.get("kind", ""),
        "cause": group.get("cause") or group.get("signature") or "",
        "config": group.get("config", ""),
        "count": group.get("count", len(folders)),
        "folders": [folder for folder in folders if finding_path(run, folder) is not None],
        "bug": group.get("bug"),
        "title": group.get("title"),
    }


def _list_json(path: Path) -> list[dict] | None:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, list) and all(isinstance(g, dict) for g in value) else None


def _id_part(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.") or "run"


def _folder_count(path: Path) -> int:
    return sum(1 for p in path.iterdir() if p.is_dir()) if path.is_dir() else 0


def _folders_stamp(run: Path) -> tuple:
    # Reduce saves each file by a rename inside its folder, which moves the time of that folder.
    stamps = []
    for kind in FINDING_FOLDERS:
        if (run / kind).is_dir():
            stamps += [(p.name, p.stat().st_mtime_ns) for p in (run / kind).iterdir() if p.is_dir()]
    return tuple(sorted(stamps))


def _build_label(build: dict | None) -> dict | None:
    if not build:
        return None
    return {"torch": build.get("torch"), "git": (build.get("git") or "")[:12], "python": build.get("python")}
