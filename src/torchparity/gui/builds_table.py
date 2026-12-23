from torchparity.found_bugs import FOUND_BUGS, GONE, PRESENT
from torchparity.gui.run_catalog import RunCatalog
from torchparity.run_folder import RUN_RECORD, read_json


def builds_page(catalog: RunCatalog) -> dict:
    """Return the Builds page: one row per reported bug and one column per PyTorch build that a run saw.

    A run records whether each bug is present on its own build in run.json; triage records whether
    the group of a bug shows on each other build in triage.json.
    """
    columns: dict[str, dict] = {}
    cells: dict[str, dict[str, str]] = {bug.id: {} for bug in FOUND_BUGS}
    found: dict[str, list[dict]] = {bug.id: [] for bug in FOUND_BUGS}
    for served in catalog.runs.values():
        probed = (read_json(served.path / RUN_RECORD) or {}).get("found_bugs") or {}
        build = probed.get("build") or {}
        if probed.get("states"):
            key = f"probe {build.get('torch')} {build.get('git')}"
            column = columns.setdefault(key, {"key": key, "label": f"PyTorch {build.get('torch')}", "runs": []})
            column["runs"].append(served.id)
            for bug_id, state in probed["states"].items():
                if bug_id in cells:
                    cells[bug_id][key] = state
        groups, _ = catalog.groups_of(served)
        for group in groups:
            if group["bug"] not in cells or not group["folders"]:
                continue
            found[group["bug"]].append({"run": served.id, "folder": group["folders"][0], "count": group["count"]})
            triage = read_json(served.path / group["folders"][0] / "triage.json")
            if triage is None:
                continue
            for name, result in (triage.get("builds") or {}).items():
                key = f"triage {name} {result.get('torch')}"
                column = columns.setdefault(key, {"key": key, "label": f"{name} {result.get('torch')}", "runs": []})
                if served.id not in column["runs"]:
                    column["runs"].append(served.id)
                cells[group["bug"]][key] = PRESENT if result.get("mismatch") else GONE
    rows = [
        {
            "id": bug.id,
            "title": bug.title,
            "issue": bug.issue,
            "config": bug.config,
            "family": bug.family,
            "states": cells[bug.id],
            "found": found[bug.id],
        }
        for bug in FOUND_BUGS
    ]
    return {"columns": list(columns.values()), "bugs": rows}
