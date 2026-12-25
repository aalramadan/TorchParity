import re
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from torchparity.child_check import check_in_child, child_environment
from torchparity.compile_configs import CONFIGS, config_on
from torchparity.finding_causes import cause_key, differing_call
from torchparity.findings import group_findings, reduction_of, saved_target, target_of, verdict_of
from torchparity.fuzz import recheck_command
from torchparity.inductor_bisect import cause_text
from torchparity.inductor_options import options_text
from torchparity.reduce import CRASH, Target, leaf_type, matching_difference
from torchparity.repro_script import compile_call, render_repro
from torchparity.run_folder import read_json, running_build, write_text

REPORT = "report.md"
SCRIPT = "repro.py"
OUTPUT_LINES = 40
TITLE_ERROR = 100
EXCEPTION_LINE = re.compile(r"[\w.]+(Error|Exception|Failed|Interrupt): ")


def report_target(folder: Path) -> tuple[Target, str, dict]:
    """Return the target, the program, and the reduction record of a finding folder, the reduced program if any."""
    verdict = verdict_of(folder)
    if verdict.get("status") == "timeout":
        raise ValueError(
            f"{folder} holds a check that ran out of time, with no difference to report; "
            f"recheck it with more time: {recheck_command(folder)}"
        )
    record = reduction_of(folder) or {}
    reduced = record.get("reproduced")
    if not reduced and not (folder / "program.py").exists():
        raise ValueError(f"{folder} holds no program.py to report on")
    target = saved_target(folder, verdict) if reduced else target_of(folder, verdict)
    if target is None:
        raise ValueError(f"{folder} holds no difference to report")
    source = (folder / ("reduced.py" if reduced else "program.py")).read_text()
    return target, source, record


def run_script(script: Path, device: str, python_path: str = "", timeout: float = 600.0) -> str:
    """Run a script on a device as a user would and return what it printed, with the way it ended."""
    env = child_environment(python_path, device)
    try:
        done = subprocess.run(
            [sys.executable, script.name], cwd=script.parent, env=env, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return f"(no end after {timeout:.0f} s)"
    lines = done.stdout.rstrip().splitlines()[:OUTPUT_LINES]
    if done.returncode < 0:
        lines.append(f"(the process died with {signal.Signals(-done.returncode).name})")
    elif done.returncode:
        raised = [line for line in done.stderr.splitlines() if EXCEPTION_LINE.match(line)]
        rest = [line for line in done.stderr.splitlines() if line and not line.startswith(" ")]
        # The script itself ends with exit code 1 after its results, where stderr holds warnings at most.
        lines += (raised or ([] if lines else rest))[-1:] + [f"(exit code {done.returncode})"]
    return "\n".join(lines)


def showing_configs(folder: Path, verdict: dict, target: Target) -> list[str]:
    """Return the configurations, in the order of CONFIGS, whose check of the finding shows its difference."""
    if target.kind.startswith(CRASH):
        runs = (read_json(folder / "crash.json") or {}).get("runs", {})
        return [name for name, run in runs.items() if run.get("status") == "crash"] or [target.config]
    triaged = saved_triage(folder, target).get("backends", {})
    if target.config not in triaged:
        # Triage kept the options of this configuration under each backend, which no configuration name states.
        triaged = {}
    names = dict.fromkeys((*CONFIGS, target.config))
    found = [c for c in names if triaged.get(c) or matching_difference(verdict, replace(target, config=c))]
    return found or [target.config]


def saved_triage(folder: Path, target: Target) -> dict:
    """Return the triage.json of a finding folder, or an empty dict without one for this difference."""
    triage = read_json(folder / "triage.json") or {}
    same = [triage.get(key) for key in ("config", "device", "kind")] == [target.config, target.device, target.kind]
    return triage if same else {}


def title(stage: str, target: Target, source: str, difference: dict | None) -> str:
    """Return the title of a report: the stage in brackets and what differs."""
    if target.kind == "accepts-invalid":
        return f"[{stage}] the compiled program accepts inputs that the uncompiled program rejects"
    if target.kind.startswith(CRASH):
        return f"[{stage}] the compiled program ends the process with {target.kind.removeprefix(CRASH)}"
    if target.kind.startswith("error:"):
        error = target.kind.removeprefix("error:")
        short = error if len(error) <= TITLE_ERROR else error[:TITLE_ERROR].rsplit(" ", 1)[0] + " ..."
        return f"[{stage}] compiling raises {short}"
    path = (difference or {}).get("path", "")
    call = differing_call(source, path) if path else ""
    what = f"`{call}`" if call and not call.startswith("argument") else "the result"
    types = leaf_type(difference) if difference else ""
    uncompiled, _, compiled = types.partition("/")
    if compiled and uncompiled != compiled:
        return f"[{stage}] {what} is {compiled} when compiled and {uncompiled} uncompiled"
    noun = {
        "value": "different values",
        "nonfinite": "different NaN or infinite values",
        "signed-zero": "a different sign of zero",
        "python": "a different value",
    }.get(target.kind, f"a different {target.kind}")
    return f"[{stage}] {what} gives {noun} when compiled"


def build_results(source: str, target: Target, script: Path, builds: dict[str, dict]) -> list[tuple[str, str, str]]:
    """Return, for each other build, its PyTorch version, whether the program still shows the difference, and output."""
    rows = []
    for name, build in builds.items():
        item = {
            "source": source,
            "device": target.device,
            "config": target.config,
            "invalid_inputs": target.kind == "accepts-invalid",
        }
        result = check_in_child([item], build["paths"])[1][0]
        shown = matching_difference(result.get("verdict", result), target) is not None
        state = "shows the difference" if shown else f"does not show the difference (status {result.get('status')})"
        rows.append((f"{name} ({build['torch']})", state, run_script(script, target.device, build["paths"])))
    return rows


def versions(timeout: float = 300.0) -> str:
    """Return the output of torch.utils.collect_env, or the versions of PyTorch and Python when it fails."""
    try:
        done = subprocess.run(
            [sys.executable, "-m", "torch.utils.collect_env"], capture_output=True, text=True, timeout=timeout
        )
        if done.returncode == 0 and done.stdout.strip():
            return done.stdout.strip()
    except subprocess.TimeoutExpired:
        pass
    build = running_build()
    return f"PyTorch {build['torch']} (git {build['git']})\nPython {build['python']}"


def write_report(folder: Path, builds: dict[str, dict]) -> Path:
    """Write repro.py and report.md into a finding folder from the facts that torchparity holds; return the report."""
    folder = folder.resolve()
    verdict = verdict_of(folder)
    target, source, record = report_target(folder)
    difference = record.get("difference") or matching_difference(verdict, target)
    shown = difference if isinstance(difference, dict) else {}
    path, allowed = shown.get("path", ""), shown.get("allowed")
    script = folder / SCRIPT
    random = bool(verdict.get("random"))
    write_text(script, render_repro(source, target.config, target.device, path, target.kind, random, allowed))
    triage = saved_triage(folder, target)
    stage = triage.get("component") or cause_key(verdict, target, record, source)[0]
    configs = showing_configs(folder, verdict, target)
    first = configs[0]
    members = _group_members(folder)
    build = running_build()
    lines = [
        f"# {title(stage, target, source, difference)}",
        "",
        f"The script below runs the program without compilation and with "
        f"`{compile_call(config_on(target.config, target.device))}` on {target.device} and prints both results.",
        "",
        "```python",
        script.read_text().rstrip(),
        "```",
        "",
        f"Output of `PYTHONHASHSEED=0 python {SCRIPT}` with PyTorch {build['torch']}:",
        "",
        "```",
        run_script(script, target.device),
        "```",
        "",
        f"Configurations that show the difference, from the least compiled: {', '.join(configs)}. "
        f"The first is `{first}`.",
    ]
    if triage.get("inductor_cause"):
        lines += ["", f"The bisector of PyTorch: {cause_text(triage['inductor_cause'])}."]
    if triage.get("options_needed") is not None:
        lines += ["", f"Drawn options of Inductor: {options_text(triage['options_needed'])}."]
    if len(members) > 1:
        same = f"Findings of the run with the same stage, kind, and cause ({len(members)}): {', '.join(members)}."
        lines += ["", same]
    for name, state, output in build_results(source, target, script, builds):
        lines += ["", f"With {name} the program {state}. Output:", "", "```", output, "```"]
    lines += ["", "Versions:", "", "```", versions(), "```", ""]
    report = folder / REPORT
    write_text(report, "\n".join(lines))
    return report


def _group_members(folder: Path) -> list[str]:
    name = f"{folder.parent.name}/{folder.name}"
    for group in group_findings(folder.parent.parent):
        if name in group["folders"]:
            return group["folders"]
    return [name]
