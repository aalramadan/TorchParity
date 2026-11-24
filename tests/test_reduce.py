import tempfile
from pathlib import Path

import torch
from torch._dynamo import register_backend

from torchparity.compile_configs import CONFIGS, Config
from torchparity.findings import signature
from torchparity.reduce import Reducer, Target, error_key, keeps_target, leaf_type, literal_inputs, path_section
from torchparity.tensor_inputs import TensorFactory
from torchparity.triage import primary_target
from torchparity.worker import run_job

PROGRAM = """import torch

def fn(a0, a1, a2):
    v0 = a0.sin()
    v1 = a1 * 2
    v2 = torch.square(a0)
    v3 = v2.sum(0)
    v4 = a2.cos()
    return (v3, v1, v4)

def inputs(T):
    a0 = T.randn(6, 5)
    a1 = T.randn(3)
    a2 = T.randn(4)
    return (a0, a1, a2)
"""

TWO_DIFFERENCES = """import torch

def fn(a0, a1):
    v0 = a0.sin()
    v1 = a1[:2]
    return (v0, v1)

def inputs(T):
    a0 = T.randn(3)
    a1 = T.randn(4)
    return (a0, a1)
"""

ALTERNATING = """import torch

LOADS = torch.__dict__.setdefault("_torchparity_test_loads", [])
LOADS.append(None)
PARITY = len(LOADS) % 2

def fn(a0):
    v0 = a0.sin()
    v1 = 0.0 if torch.compiler.is_compiling() or a0.dtype == torch.float64 else PARITY * 1e-3
    v1 = v1 * 0.0
    return (v0 + v1,)

def inputs(T):
    a0 = T.randn(3)
    return (a0,)
"""

RAISES_EAGERLY = """import torch

def fn(a0):
    if not torch.compiler.is_compiling():
        raise RuntimeError('eager rejects the input')
    return (a0 + 1,)

def inputs(T):
    a0 = T.randn(3)
    return (a0,)
"""

EMPTY_INPUTS = """import torch

def fn(a0, a1):
    return (a0.sum(0), a1.sum(1))

def inputs(T):
    a0 = T.randn(0, 3)
    a1 = T.randn(2, 0, 3, dtype=torch.float64)
    return (a0, a1)
"""


@register_backend
def squares_wrong(gm, example_inputs):
    uses_square = any("square" in str(node.target) for node in gm.graph.nodes)

    def run(*args):
        outs = gm(*args)
        if uses_square:
            return tuple(o + 1 if isinstance(o, torch.Tensor) and o.is_floating_point() else o for o in outs)
        return tuple(outs)

    return run


def computed_from_sin(node) -> bool:
    return "sin" in str(node.target) or any(computed_from_sin(n) for n in node.all_input_nodes)


@register_backend
def sin_wrong(gm, example_inputs):
    output = next(node for node in gm.graph.nodes if node.op == "output")
    from_sin = [computed_from_sin(node) for node in output.args[0]]

    def run(*args):
        outs = gm(*args)
        return tuple(
            (o + 1 if wrong else o.clone()) if isinstance(o, torch.Tensor) else o
            for o, wrong in zip(outs, from_sin, strict=True)
        )

    return run


class InlinePool:
    """Runs every job in this process on the CPU, so that tests can use the backends registered here."""

    workers = [None, None]

    def __init__(self):
        self.devices = []

    def run(self, jobs, on_result):
        for job in jobs:
            self.devices.append(job["device"])
            on_result(run_job({**job, "device": "cpu"}, current=_scratch()))

    def close(self):
        pass


def _scratch():
    return Path(tempfile.mkdtemp()) / "current.py"


def use_backend(monkeypatch, name: str) -> None:
    monkeypatch.setitem(CONFIGS, name, Config(name, backend=name))


def mismatch_target(config: str, path: str = "[0]['out'][0]", kind: str = "value") -> Target:
    verdict = {
        "device": "cpu",
        "findings": [
            {
                "config": config,
                "kind": "mismatch",
                "severity": "gross",
                "mismatches": [
                    {"path": path, "kind": kind, "severity": "gross", "detail": "differs", "dtype": "float32"}
                ],
            }
        ],
    }
    target = primary_target(verdict)
    assert target is not None
    return target


def test_reducer_keeps_only_the_statements_that_trigger_the_mismatch(monkeypatch):
    use_backend(monkeypatch, "squares_wrong")
    reducer = Reducer(InlinePool(), mismatch_target("squares_wrong"))
    reduced = reducer.reduce(PROGRAM)
    assert "torch.square" in reduced
    assert "sin" not in reduced and "a1 * 2" not in reduced and "a1" not in reduced.split("def inputs")[0]


def test_reducer_keeps_the_section_of_the_targeted_difference(monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    reduced = Reducer(InlinePool(), mismatch_target("sin_wrong")).reduce(TWO_DIFFERENCES)
    assert "a0.sin()" in reduced and "a1[:2]" not in reduced


def test_reducer_rejects_a_candidate_whose_eager_runs_differ(monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    reduced = Reducer(InlinePool(), mismatch_target("sin_wrong")).reduce(ALTERNATING)
    assert "v1 * 0.0" in reduced


def test_reducer_checks_an_accepts_invalid_target_in_invalid_input_mode():
    target = mismatch_target("eager", path="", kind="accepts-invalid")
    assert Reducer(InlinePool(), target).fails([RAISES_EAGERLY]) == [True]


def test_literal_inputs_keep_the_drawn_values():
    literal = literal_inputs(PROGRAM)
    assert "T.randn" not in literal and "T.tensor(" in literal


def test_literal_inputs_keep_the_shape_of_empty_inputs():
    namespace: dict = {}
    exec(literal_inputs(EMPTY_INPUTS), namespace)
    shapes = [(tuple(t.shape), t.dtype) for t in namespace["inputs"](TensorFactory())]
    assert shapes == [((0, 3), torch.float32), ((2, 0, 3), torch.float64)]


def test_error_key_keeps_the_file_of_the_error_location():
    first = "BackendCompilerFailed: backend='inductor' raised: (at graph.py:1113)"
    assert error_key(first) == error_key(first.replace("1113", "1200"))
    assert error_key(first) != error_key(first.replace("graph.py:1113", "_meta_registrations.py:780"))


def test_signature_ignores_names_and_constants():
    a = "def fn(x, data):\n    n0 = x.sum() + 3\n    return n0\n"
    b = "def fn(y, other):\n    n7 = y.sum() + 9\n    return n7\n"
    assert signature(a) == signature(b)


def test_leaf_type_of_a_tensor_difference_is_its_dtype():
    assert leaf_type({"kind": "value", "detail": "RMSE against float64", "dtype": "bfloat16"}) == "bfloat16"
    assert leaf_type({"kind": "value", "detail": "RMSE against float64"}) == "tensor"


def test_leaf_type_reads_the_value_types_of_old_and_new_labels():
    for label in ("eager", "uncompiled"):
        assert leaf_type({"kind": "python", "detail": f"{label} 1, compiled 2.5"}) == "int/float"


def test_target_of_a_verdict_without_dtypes_keeps_matching_new_checks():
    old = {
        "device": "cpu",
        "findings": [
            {
                "config": "inductor",
                "kind": "mismatch",
                "severity": "gross",
                "mismatches": [{"path": "[0]['out'][0]", "kind": "value", "severity": "gross", "detail": "differs"}],
            }
        ],
    }
    target = primary_target(old)
    assert target is not None and target.leaf == "tensor"
    new = {
        "verdict": {
            "status": "mismatch",
            "findings": [
                {
                    **old["findings"][0],
                    "mismatches": [
                        {
                            "path": "[0]['out'][0]",
                            "kind": "value",
                            "severity": "gross",
                            "detail": "differs",
                            "dtype": "float32",
                        }
                    ],
                }
            ],
        }
    }
    assert keeps_target(new, target)


def test_path_section_of_a_scenario_program_is_its_observation():
    assert path_section("[0]['out'][1]") == "out"
    assert path_section("[3][1][0]") == "[3]"
    assert path_section("[1]['count']") == "[1]"
    assert path_section("") == ""
