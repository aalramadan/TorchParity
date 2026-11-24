import ast
import json
from pathlib import Path

import torch

from torchparity.check_program import check_program
from torchparity.compile_configs import resolve_configs
from torchparity.program_loader import Program

FIXED_ISSUES = Path(__file__).parent / "fixed_issues"


def fixed_issue_programs(folder: Path = FIXED_ISSUES) -> list[tuple[Program, dict]]:
    """Return the programs of fixed PyTorch issues with their facts: issue, title, device, config."""
    out = []
    for path in sorted(folder.glob("issue_*.py")):
        source = path.read_text()
        facts = {}
        for stmt in ast.parse(source).body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                if name in ("ISSUE", "TITLE", "DEVICE", "CONFIG", "INVALID_INPUTS"):
                    facts[name.lower()] = ast.literal_eval(stmt.value)
        out.append((Program(source, path.stem, facts), facts))
    return out


def validate(folder: Path = FIXED_ISSUES, issues: set[int] | None = None) -> dict:
    """Check every program of a fixed issue under the installed PyTorch and report which ones torchparity flags."""
    rows = []
    for program, facts in fixed_issue_programs(folder):
        if issues and facts["issue"] not in issues:
            continue
        device = facts.get("device", "cpu")
        if device == "cuda" and not torch.cuda.is_available():
            rows.append({"issue": facts["issue"], "flagged": None, "status": "no GPU"})
            continue
        configs = resolve_configs([facts.get("config", "inductor")], device)
        if not configs:
            rows.append({"issue": facts["issue"], "flagged": None, "status": "skipped"})
            continue
        verdict = check_program(program, device, configs, invalid_inputs=facts.get("invalid_inputs", False))
        first = next((m for f in verdict.findings for m in f.get("mismatches", [])), None)
        rows.append(
            {
                "issue": facts["issue"],
                "title": facts.get("title", ""),
                "device": device,
                "config": facts.get("config", "inductor"),
                "status": verdict.status,
                "flagged": verdict.status == "mismatch",
                "detail": first["detail"][:200] if first else (verdict.eager_error or "")[:200],
            }
        )
    return {"torch": torch.__version__, "rows": rows}


def print_validation(result: dict, out: Path | None = None) -> None:
    """Print one line per fixed issue and save the result as JSON when asked."""
    print(f"torch {result['torch']}")
    for row in result["rows"]:
        mark = {True: "flagged", False: "passed", None: "skipped"}[row["flagged"]]
        print(f"  #{row['issue']:<7} {mark:<8} {row['status']:<17} {row.get('title', '')[:70]}")
    ran = [r for r in result["rows"] if r["flagged"] is not None]
    flagged = sum(1 for r in ran if r["flagged"])
    print(f"{flagged} of {len(ran)} flagged, {len(result['rows']) - len(ran)} skipped")
    if out is not None:
        out.write_text(json.dumps(result, indent=2) + "\n")
