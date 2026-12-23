import torch

from torchparity.program_loader import load_module, unload_module
from torchparity.tensor_inputs import TensorFactory
from torchparity.validation import fixed_issue_programs, print_validation, validate

MISMATCHED = """
import torch

ISSUE = 900001
TITLE = "a configuration for another device"
DEVICE = "cpu"
CONFIG = "inductor-cudagraphs"


def fn(x):
    return x + 1


def inputs(T):
    return (T.randn(4),)
"""


def test_program_whose_configuration_does_not_apply_to_its_device_is_skipped(tmp_path):
    (tmp_path / "issue_900001.py").write_text(MISMATCHED)
    rows = validate(tmp_path)["rows"]
    assert [(r["issue"], r["flagged"], r["status"]) for r in rows] == [(900001, None, "skipped")]


def test_summary_counts_only_the_programs_that_ran(capsys):
    rows = [
        {"issue": 1, "flagged": True, "status": "mismatch"},
        {"issue": 2, "flagged": False, "status": "ok"},
        {"issue": 3, "flagged": None, "status": "no GPU"},
    ]
    print_validation({"torch": "test", "rows": rows})
    assert capsys.readouterr().out.splitlines()[-1] == "1 of 2 flagged, 1 skipped"


def test_fixed_issue_program_inputs_that_require_grad_are_leaves():
    for program, _ in fixed_issue_programs():
        if "def inputs(" not in program.source:
            continue
        module = load_module(program)
        try:
            args = module.inputs(TensorFactory("cpu"))
            args = args if isinstance(args, tuple) else (args,)
            grads = [a for a in args if isinstance(a, torch.Tensor) and a.requires_grad]
            assert all(a.is_leaf for a in grads), program.name
        finally:
            unload_module(module)


SOMETIMES = """
import torch

ISSUE = 900002
TITLE = "a difference in some runs only"
DEVICE = "cpu"
CONFIG = "eager"
UNSTABLE = True

torch.__dict__.setdefault("_validation_test_runs", [])


def fn(x):
    if torch.compiler.is_compiling():
        torch._validation_test_runs.append(1)
        if len(torch._validation_test_runs) % 2 == 0:
            return x + 1
    return x


def inputs(T):
    return (T.randn(4),)
"""


def test_unstable_program_is_checked_several_times_and_counts_the_flagged_runs(tmp_path, capsys):
    (tmp_path / "issue_900002.py").write_text(SOMETIMES)
    result = validate(tmp_path)
    del torch._validation_test_runs
    (row,) = result["rows"]
    assert row["flagged"] and row["runs"].startswith("flagged ") and row["runs"].endswith(" of 5")
    print_validation(result)
    assert "runs)" in capsys.readouterr().out


NOISY = """
import os
import sys

import torch

ISSUE = 900002
TITLE = "a program whose checks write warnings"
DEVICE = "cpu"
CONFIG = "eager"


def fn(x):
    print("warning from python", file=sys.stderr)
    os.write(2, b"warning from c\\n")
    return x + 1


def inputs(T):
    return (T.randn(4),)
"""


def test_validate_keeps_the_warnings_of_each_check_in_its_row_and_prints_them_only_when_verbose(tmp_path, capfd):
    (tmp_path / "issue_900002.py").write_text(NOISY)
    result = validate(tmp_path)
    assert "warning from" not in capfd.readouterr().err
    assert "warning from python" in result["rows"][0]["log"] and "warning from c" in result["rows"][0]["log"]
    print_validation(result)
    assert "warning from" not in capfd.readouterr().out
    print_validation(result, verbose=True)
    assert "    warning from c" in capfd.readouterr().out
