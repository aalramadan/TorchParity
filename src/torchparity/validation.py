import ast
import json
import os
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr
from pathlib import Path

import torch

from torchparity.check_program import check_program
from torchparity.compile_configs import resolve_configs
from torchparity.program_loader import Program

FIXED_ISSUES = Path(__file__).parent / "fixed_issues"
REPEATS = 5


def fixed_issue_programs(folder: Path = FIXED_ISSUES) -> list[tuple[Program, dict]]:
    """Return the programs of fixed PyTorch issues with their facts: issue, title, device, config."""
    out = []
    for path in sorted(folder.glob("issue_*.py")):
        source = path.read_text()
        facts = {}
        for stmt in ast.parse(source).body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                if name in ("ISSUE", "TITLE", "DEVICE", "CONFIG", "INVALID_INPUTS", "UNSTABLE"):
                    facts[name.lower()] = ast.literal_eval(stmt.value)
        out.append((Program(source, path.stem, facts), facts))
    return out


@contextmanager
def captured_stderr() -> Iterator[list[str]]:
    """Send what this process writes to stderr, from Python and C alike, to a file; yield a list for its text."""
    text: list[str] = []
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile() as log:
        os.dup2(log.fileno(), 2)
        # sys.stderr may be an object that does not write to descriptor 2, as under pytest.
        with open(2, "w", buffering=1, closefd=False) as stream, redirect_stderr(stream):
            try:
                yield text
            finally:
                stream.flush()
                os.dup2(saved, 2)
                os.close(saved)
        log.seek(0)
        text.append(log.read().decode(errors="replace"))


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
        # A program marked UNSTABLE shows its bug in some runs only; it is checked REPEATS times.
        repeats = REPEATS if facts.get("unstable") else 1
        # Dynamo and Triton warn on stderr during a check; the row keeps their text for --verbose.
        with captured_stderr() as log:
            verdicts = [
                check_program(program, device, configs, invalid_inputs=facts.get("invalid_inputs", False))
                for _ in range(repeats)
            ]
        flagged_runs = sum(v.status == "mismatch" for v in verdicts)
        verdict = next((v for v in verdicts if v.status == "mismatch"), verdicts[0])
        first = next((m for f in verdict.findings for m in f.get("mismatches", [])), None)
        rows.append(
            {
                "issue": facts["issue"],
                "title": facts.get("title", ""),
                "device": device,
                "config": facts.get("config", "inductor"),
                "status": verdict.status,
                "flagged": flagged_runs > 0,
                "runs": f"flagged {flagged_runs} of {repeats}" if repeats > 1 else "",
                "detail": first["detail"][:200] if first else (verdict.eager_error or "")[:200],
                "log": log[0],
            }
        )
    return {"torch": torch.__version__, "rows": rows}


def print_validation(result: dict, out: Path | None = None, verbose: bool = False) -> None:
    """Print one line per fixed issue, with what its checks wrote to stderr when verbose, and save the JSON if asked."""
    print(f"torch {result['torch']}")
    for row in result["rows"]:
        mark = {True: "flagged", False: "passed", None: "skipped"}[row["flagged"]]
        runs = f" ({row['runs']} runs)" if row.get("runs") else ""
        print(f"  #{row['issue']:<7} {mark:<8} {row['status']:<17} {row.get('title', '')[:70]}{runs}")
        if verbose and row.get("log"):
            print("\n".join(f"    {line}" for line in row["log"].rstrip().splitlines()))
    ran = [r for r in result["rows"] if r["flagged"] is not None]
    flagged = sum(1 for r in ran if r["flagged"])
    print(f"{flagged} of {len(ran)} flagged, {len(result['rows']) - len(ran)} skipped")
    if out is not None:
        out.write_text(json.dumps(result, indent=2) + "\n")
