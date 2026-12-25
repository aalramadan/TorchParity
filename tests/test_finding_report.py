import json
import subprocess
import sys

import pytest

import torchparity.finding_report as finding_report
from torchparity.finding_report import title, write_report
from torchparity.found_bugs import FOUND_BUGS
from torchparity.inductor_bisect import cause
from torchparity.reduce import Target

HEAD = "import ctypes\n\nimport torch\n\n"
DEFAULT_INPUTS = "\ndef inputs(T):\n    return (T.randn(3),)\n"

VALUE = (
    HEAD
    + """def fn(a0):
    v0 = a0.sin()
    if torch.compiler.is_compiling():
        v0 = v0 + 1
    return (v0,)
"""
    + DEFAULT_INPUTS
)

PYTHON = """import torch

def fn(x, data):
    n1 = len(data['nums'])
    if torch.compiler.is_compiling():
        n1 = float(n1)
    return ((n1,),)

def scenario(f, T):
    x = T.randn(1)
    data = {'nums': [1, 2]}
    observed = [T.snap(f(x, data))]
    return observed
"""

# A bug of Dynamo open upstream (issue 197093): no compile error of the eager backend is reliable without one.
ERROR = next(bug.probe for bug in FOUND_BUGS if bug.id == "format-code-dynamic")

CRASH = (
    HEAD
    + """def fn(a0):
    if torch.compiler.is_compiling():
        ctypes.string_at(0)
    return (a0.cos(),)
"""
    + DEFAULT_INPUTS
)

INVALID = (
    HEAD
    + """def fn(a0):
    if not torch.compiler.is_compiling():
        torch._check(a0.shape[0] == 3)
    return (a0.cos(),)

def inputs(T):
    return (T.randn(5),)
"""
)


ACCEPTS = {"path": "", "kind": "accepts-invalid", "severity": "gross", "detail": "the uncompiled run raised"}


def mismatch_verdict(path: str, kind: str, detail: str, dtype: str | None = None) -> dict:
    found = {"path": path, "kind": kind, "severity": "gross", "detail": detail}
    if dtype:
        found["dtype"] = dtype
    finding = {"config": "eager", "kind": "mismatch", "mismatches": [found]}
    return {"status": "mismatch", "device": "cpu", "findings": [finding]}


CASES = {
    "value": (
        VALUE,
        mismatch_verdict("[0]['out'][0]", "value", "largest difference 1", "float32"),
        {"reproduced": True},
    ),
    "python": (
        PYTHON,
        mismatch_verdict("[0][0][0]", "type", "uncompiled 2, compiled 2.0"),
        {"reproduced": True},
    ),
    "error": (
        ERROR,
        {
            "status": "error",
            "device": "cpu",
            "findings": [{"config": "eager", "kind": "error", "error": "ValueError: Unknown format code"}],
        },
        {"reproduced": True},
    ),
    "crash": (CRASH, {"status": "crash", "device": "cpu", "eager_error": "worker exit code -11", "findings": []}, {}),
    "accepts-invalid": (
        INVALID,
        {
            "status": "mismatch",
            "device": "cpu",
            "findings": [{"config": "eager", "kind": "accepts-invalid", "mismatches": [ACCEPTS]}],
        },
        {"reproduced": True},
    ),
}

EXPECTED = {
    "value": "largest difference: 1.0",
    "python": "compiled result[0][0]:   2.0",
    "error": "Unknown format code",
    "crash": "died with SIGSEGV",
    "accepts-invalid": "compiled run returned",
}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(finding_report, "versions", lambda: "PyTorch test")


def add_case(run, name: str):
    source, verdict, record = CASES[name]
    folder = run / ("crashes" if name == "crash" else "findings") / f"case-{name}"
    folder.mkdir(parents=True)
    (folder / "program.py").write_text(source)
    (folder / "verdict.json").write_text(json.dumps(verdict))
    if record:
        (folder / "reduced.py").write_text(source)
        (folder / "reduced.json").write_text(json.dumps(record))
    if name == "crash":
        runs = {"uncompiled": {"status": "ok"}, "eager": {"status": "crash", "signal": "SIGSEGV", "frames": ["fn"]}}
        crash = {"torch": "x", "runs": runs, "config": "eager", "signal": "SIGSEGV", "exit": -11, "frames": ["x.py:fn"]}
        (folder / "crash.json").write_text(json.dumps(crash))
    return folder


@pytest.mark.parametrize("name", list(CASES))
def test_report_script_runs_alone_and_shows_the_difference_of_each_finding_kind(tmp_path, name):
    folder = add_case(tmp_path, name)
    report = write_report(folder, {}).read_text()
    done = subprocess.run([sys.executable, "repro.py"], cwd=folder, capture_output=True, text=True, timeout=300)
    shown = done.stdout + done.stderr + (" died with SIGSEGV" if done.returncode == -11 else "")
    assert EXPECTED[name] in shown
    output = report.split("Output of", 1)[1].split("Configurations", 1)[0]
    assert report.startswith("# [Dynamo] ") and "```python" in report and EXPECTED[name] in output


def test_report_names_the_stage_and_the_configurations_that_triage_found(tmp_path, monkeypatch):
    monkeypatch.setattr(finding_report, "run_script", lambda script, device, python_path="": "output")
    folder = add_case(tmp_path, "value")
    verdict = json.loads((folder / "verdict.json").read_text())
    verdict["findings"][0]["config"] = "inductor"
    (folder / "verdict.json").write_text(json.dumps(verdict))
    assert write_report(folder, {}).read_text().startswith("# [Inductor] ")
    backends = {"eager": False, "aot_eager": False, "aot_eager_decomp_partition": True, "inductor": True}
    triage = {"config": "inductor", "device": "cpu", "kind": "value", "backends": backends}
    (folder / "triage.json").write_text(json.dumps({**triage, "component": "decompositions"}))
    report = write_report(folder, {}).read_text()
    assert report.startswith("# [decompositions] ")
    assert "from the least compiled: aot_eager_decomp_partition, inductor. " in report
    (folder / "triage.json").write_text(json.dumps({**triage, "kind": "dtype", "component": "decompositions"}))
    assert write_report(folder, {}).read_text().startswith("# [Inductor] ")


def test_report_names_the_cause_inside_inductor_that_triage_found(tmp_path, monkeypatch):
    monkeypatch.setattr(finding_report, "run_script", lambda script, device, python_path="": "output")
    folder = add_case(tmp_path, "value")
    triage = {"config": "eager", "device": "cpu", "kind": "value", "inductor_cause": cause("lowerings", 4, "sin")}
    triage["options_needed"] = ["use_dce=False"]
    (folder / "triage.json").write_text(json.dumps(triage))
    report = write_report(folder, {}).read_text()
    assert "Bisection of Inductor: the difference starts with the lowering of sin (number 4 of lowerings).\n" in report
    assert "Drawn options of Inductor: the difference needs the option use_dce=False.\n" in report


def test_report_of_drawn_options_names_them_in_the_configuration_and_the_script(tmp_path, monkeypatch):
    monkeypatch.setattr(finding_report, "run_script", lambda script, device, python_path="": "output")
    folder = add_case(tmp_path, "value")
    name = "inductor-options:cpp.simdlen=1+use_dce=False"
    verdict = json.loads((folder / "verdict.json").read_text())
    verdict["findings"][0]["config"] = name
    (folder / "verdict.json").write_text(json.dumps(verdict))
    report = write_report(folder, {}).read_text()
    assert report.startswith("# [Inductor] ") and f"from the least compiled: {name}. " in report
    assert "torch.compile(fn, options={'cpp.simdlen': 1, 'use_dce': False})" in (folder / "repro.py").read_text()


def test_script_output_leaves_out_a_warning_after_the_two_results(tmp_path):
    script = tmp_path / "repro.py"
    script.write_text(
        "import sys\nprint('compiled result: 2')\nprint('x.py:1: UserWarning: old', file=sys.stderr)\nsys.exit(1)"
    )
    assert finding_report.run_script(script, "cpu") == "compiled result: 2\n(exit code 1)"


def test_report_names_the_result_of_each_other_build(tmp_path, monkeypatch):
    folder = add_case(tmp_path, "value")
    gone = {"status": "ok", "verdict": {"status": "ok", "findings": []}}
    monkeypatch.setattr(finding_report, "check_in_child", lambda items, path: ({}, [gone]))
    monkeypatch.setattr(finding_report, "run_script", lambda script, device, python_path="": "output")
    report = write_report(folder, {"nightly": {"paths": "/n", "torch": "2.17"}}).read_text()
    assert "With nightly (2.17) the program does not show the difference (status ok)." in report


def test_title_names_the_stage_the_call_and_the_two_types():
    target = Target("eager", "cpu", "type", True, "[0]", "int/float")
    difference = {"path": "[0][0][0]", "kind": "type", "detail": "uncompiled 2, compiled 2.0"}
    assert title("Dynamo", target, PYTHON, difference) == "[Dynamo] `float` is float when compiled and int uncompiled"


def test_the_title_of_a_value_or_shape_difference_reads_as_a_sentence():
    source = "import torch\n\ndef fn(a0):\n    return (torch.sin(a0),)\n"
    ends = {"value": "different values", "nonfinite": "different NaN or infinite values", "shape": "a different shape"}
    ends["signed-zero"] = "a different sign of zero"
    for kind, end in ends.items():
        difference = {"path": "[0]['out'][0]", "kind": kind, "severity": "gross", "detail": "d"}
        target = Target("inductor", "cpu", kind, True, "out", "")
        assert title("Inductor", target, source, difference) == f"[Inductor] `sin` gives {end} when compiled"
