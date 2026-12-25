import difflib
from itertools import zip_longest
from pathlib import Path

from torchparity.gui.difference_fields import difference_fields
from torchparity.gui.run_catalog import RunCatalog, ServedRun
from torchparity.inductor_bisect import cause_text
from torchparity.inductor_options import options_text
from torchparity.run_folder import quoted, read_json

REPORT = "report.md"
TRIAGE = "triage.json"
MAX_CHARACTERS = 200_000
DIFF_LINES = 2000


def source_diff(program: str, reduced: str) -> list[dict]:
    """Return the program and its reduced form as rows of two columns, each row same, changed, removed, or added."""
    left, right = program.splitlines(), reduced.splitlines()
    rows = []
    # Many equal lines take a time that grows with the product of both lengths unless difflib skips frequent lines.
    matcher = difflib.SequenceMatcher(None, left, right, autojunk=len(right) > DIFF_LINES)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        state = {"equal": "same", "replace": "changed", "delete": "removed", "insert": "added"}[tag]
        for i, j in zip_longest(range(i1, i2), range(j1, j2)):
            rows.append(
                {
                    "state": state,
                    "left": None if i is None else i + 1,
                    "left_text": None if i is None else left[i],
                    "right": None if j is None else j + 1,
                    "right_text": None if j is None else right[j],
                }
            )
    return rows


def differences(verdict: dict) -> list[dict]:
    """Return each flagged configuration of a verdict with its compile error or its differences as fields."""
    out = []
    for finding in verdict.get("findings", []):
        out.append(
            {
                "config": finding.get("config", ""),
                "kind": finding.get("kind", ""),
                "severity": finding.get("severity", ""),
                "error": finding.get("error"),
                "mismatches": [difference_fields(m) for m in finding.get("mismatches", [])],
            }
        )
    return out


def group_file(catalog: RunCatalog, served: ServedRun, folder: str, name: str) -> tuple[Path | None, str | None]:
    """Return a file of a finding folder, or else the same file of the first folder of its group, with that folder.

    Triage and report write their files into the first folder of a group alone.
    """
    own = served.path / folder / name
    if own.is_file():
        return own, folder
    group = catalog.group_of(served, folder)
    if group and group["folders"]:
        first = served.path / group["folders"][0] / name
        if first.is_file():
            return first, group["folders"][0]
    return None, None


def triage_view(triage: dict) -> dict:
    """Return the result of triage as rows of configurations and of builds."""
    other = triage.get("other_device")
    cause, needed = triage.get("inductor_cause"), triage.get("options_needed")
    return {
        "reproduced": triage.get("reproduced"),
        "component": triage.get("component"),
        "inductor_cause": {**cause, "summary": cause_text(cause)} if cause else None,
        "options": None if needed is None else options_text(needed),
        "configs": [{"name": name, "shows": shows} for name, shows in (triage.get("backends") or {}).items()],
        "other_device": other,
        "builds": [
            {"name": name, "torch": b.get("torch"), "status": b.get("status"), "shows": b.get("mismatch")}
            for name, b in (triage.get("builds") or {}).items()
        ],
        "duplicates": triage.get("duplicates", []),
    }


def finding_page(catalog: RunCatalog, run_id: str, folder: str) -> dict:
    """Return the Finding page: the values of each difference, the program beside its reduction, and triage."""
    served, path = catalog.finding_folder(run_id, folder)
    verdict = read_json(path / "verdict.json") or {}
    program = _text(path / "program.py") or ""
    reduced = _text(path / "reduced.py")
    triage_path, triage_folder = group_file(catalog, served, folder, TRIAGE)
    triage = read_json(triage_path) if triage_path else None
    _, report_folder = group_file(catalog, served, folder, REPORT)
    return {
        "run": run_id,
        "folder": folder,
        "path": str(path),
        "status": verdict.get("status"),
        "device": verdict.get("device"),
        "seconds": verdict.get("seconds"),
        "uncompiled_error": verdict.get("eager_error"),
        "stage": verdict.get("stage"),
        "random": bool(verdict.get("random")),
        "compiled": verdict.get("compiled") or {},
        "skipped": verdict.get("skipped") or [],
        "differences": differences(verdict),
        "program": program,
        "reduced": reduced,
        "reduction": read_json(path / "reduced.json"),
        "source_diff": source_diff(program, reduced) if reduced is not None else None,
        "crash": read_json(path / "crash.json"),
        "group": catalog.group_of(served, folder),
        "triage": triage_view(triage) if triage else None,
        "triage_folder": triage_folder,
        "report_folder": report_folder,
    }


def report_page(catalog: RunCatalog, run_id: str, folder: str) -> dict:
    """Return the Report page: the draft of the issue of a finding or of its group, and its script."""
    served, path = catalog.finding_folder(run_id, folder)
    report, report_folder = group_file(catalog, served, folder, REPORT)
    script = served.path / report_folder / "repro.py" if report_folder else path / "repro.py"
    return {
        "run": run_id,
        "folder": folder,
        "report": _text(report) if report else None,
        "report_folder": report_folder,
        "script": _text(script),
        "command": f"torchparity report {quoted(served.path / folder)}",
    }


def _text(path: Path) -> str | None:
    try:
        with path.open(errors="replace") as file:
            text = file.read(MAX_CHARACTERS + 1)
    except OSError:
        return None
    if len(text) > MAX_CHARACTERS:
        return f"{text[:MAX_CHARACTERS]}\n... cut after {MAX_CHARACTERS} characters\n"
    return text
