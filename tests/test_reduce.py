import itertools
import tempfile
from pathlib import Path

import torch
from torch._dynamo import register_backend

from torchparity.compile_configs import CONFIGS, Config
from torchparity.reduce import (
    Reducer,
    Target,
    error_key,
    keeps_target,
    leaf_type,
    literal_inputs,
    matching_difference,
    path_section,
)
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
            with tempfile.TemporaryDirectory() as folder:
                result = run_job({**job, "device": "cpu"}, current=Path(folder) / "current.py")
            on_result(result)

    def close(self):
        pass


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


def test_error_key_is_the_same_for_errors_that_differ_only_in_an_object_address():
    first = "PassError: cannot fold <onnx_ir.Value object at 0x7cc4a8b2bd80> (at _pass.py:12)"
    assert error_key(first) == error_key(first.replace("0x7cc4a8b2bd80", "0x7f3e01dd9a40"))


def test_error_key_is_the_same_for_two_kernel_files_that_inductor_names_by_a_hash():
    error = "RuntimeError: expected int arg (at {}.py:73)"
    first = error.format("cqog4qjuuhlevlkqphoctivinbajmu764s543c67ngvvx7yh7aw7")
    again = error.format("c72q2vyfzw6bbyfcfmhcbb7oieo4b4hrte634g76ddmhh4zzwsyj")
    assert error_key(first) == error_key(again)


def test_error_key_keeps_the_file_of_the_error_location():
    first = "BackendCompilerFailed: backend='inductor' raised: (at graph.py:1113)"
    assert error_key(first) == error_key(first.replace("1113", "1200"))
    assert error_key(first) != error_key(first.replace("graph.py:1113", "_meta_registrations.py:780"))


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


SEGFAULTS = """import ctypes

import torch

def fn(a0, a1):
    v0 = a0.sin()
    v1 = a1 * 2
    if torch.compiler.is_compiling():
        ctypes.string_at(0)
    return (v0, v1)

def inputs(T):
    a0 = T.randn(3)
    a1 = T.randn(4)
    return (a0, a1)
"""


class CrashingPool:
    """Reports a worker that died with SIGSEGV for every program that reads address zero."""

    workers = [None, None]

    def run(self, jobs, on_result):
        for job in jobs:
            dies = "ctypes.string_at(0)" in job["source"]
            verdict = {"status": "crash", "eager_error": "worker exit code -11"} if dies else {"status": "ok"}
            on_result({"id": job["id"], "verdict": verdict})

    def close(self):
        pass


def test_reducer_keeps_the_statement_that_makes_the_process_die_with_the_same_signal():
    target = Target("aot_eager", "cpu", "crash:SIGSEGV", True, "", "")
    reduced = Reducer(CrashingPool(), target).reduce(SEGFAULTS)
    assert "ctypes.string_at(0)" in reduced and "a1 * 2" not in reduced
    assert not keeps_target({"verdict": {"status": "crash", "eager_error": "worker exit code -6"}}, target)


def test_matching_difference_accepts_a_float_difference_whose_detail_names_no_types():
    target = Target("eager", "cpu", "python", True, "[0]", "float/float")
    detail = "RMSE against float64: compiled 25.1, uncompiled 0; at (0,) uncompiled 15.708, compiled -9.42478"
    mismatch = {"path": "[0][0][0]", "kind": "python", "severity": "gross", "detail": detail}
    verdict = {"status": "mismatch", "findings": [{"config": "eager", "mismatches": [mismatch]}]}
    assert matching_difference(verdict, target) == mismatch


def test_matching_difference_accepts_the_target_at_another_observation_of_a_scenario():
    target = Target("eager", "cpu", "python", True, "[3]", "str/str")
    detail = "uncompiled '[5]', compiled '[6]'"
    mismatch = {"path": "[1][0][0]", "kind": "python", "severity": "gross", "detail": detail}
    verdict = {"status": "mismatch", "findings": [{"config": "eager", "mismatches": [mismatch]}]}
    assert matching_difference(verdict, target) == mismatch
    assert matching_difference(verdict, Target("eager", "cpu", "python", True, "out", "str/str")) is None


CLASS_AND_UNREAD_PARAMETER = """import torch

class Box:

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f'Box({self.value!r})'

    def doubled(self):
        return self.value * 2

def fn(x, data):
    v = data['nums'][0]
    if torch.compiler.is_compiling():
        v = v + 1
    return ((Box(v).value,),)

def scenario(f, T):
    x = T.randn(1)
    data = {'nums': [1, 2]}
    observed = [T.snap(f(x, data))]
    return observed
"""


def test_reducer_checks_each_program_text_once(monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    reducer = Reducer(InlinePool(), mismatch_target("sin_wrong"))
    assert reducer.fails([PROGRAM, PROGRAM]) == reducer.fails([PROGRAM]) * 2
    assert reducer.checks == 1


def test_reducer_drops_class_members_and_parameters_that_fn_never_reads():
    target = Target("eager", "cpu", "python", True, "[0]", "int/int")
    reduced = Reducer(InlinePool(), target).reduce(CLASS_AND_UNREAD_PARAMETER)
    assert "doubled" not in reduced and "__repr__" not in reduced
    assert "def fn(data)" in reduced and "T.randn" not in reduced


MODEL_PROGRAM = """import torch

class Model(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.lin0 = torch.nn.Linear(3, 3)
        self.lin1 = torch.nn.Linear(3, 3)
        self.register_buffer('buf2', torch.ones(3))

    def forward(self, a0):
        v0 = self.lin0(a0)
        v1 = self.lin1(v0)
        v2 = a0.sin()
        v3 = v1 + self.buf2
        return (v2, v3)

def inputs(T):
    a0 = T.randn(3)
    return (a0,)
"""


def test_reducer_shrinks_the_forward_and_init_methods_of_a_model(monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    reduced = Reducer(InlinePool(), mismatch_target("sin_wrong")).reduce(MODEL_PROGRAM)
    assert "a0.sin()" in reduced
    assert "lin0" not in reduced and "lin1" not in reduced and "buf2" not in reduced


def test_reducer_drops_the_draws_that_literal_inputs_left_dead(monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    source = TWO_DIFFERENCES.replace("    a1 = T.randn(4)\n", "    a1 = T.randn(4)\n    T.randn(5)\n    T.mask(2)\n")
    reduced = Reducer(InlinePool(), mismatch_target("sin_wrong")).reduce(source)
    inputs = reduced.split("def inputs")[1]
    assert all(line.strip().startswith(("a0 =", "return", "(T)")) for line in inputs.splitlines() if line.strip())


def test_literal_inputs_write_an_arithmetic_progression_as_a_comprehension():
    source = (
        "import torch\n\ndef fn(a0):\n    return (a0 * 2,)\n\n"
        "def inputs(T):\n    return (T.tensor([i / 4 for i in range(9)]),)\n"
    )
    literal = literal_inputs(source.replace("[i / 4 for i in range(9)]", "[0.25 * k for k in range(9)]"))
    assert "for i in range(9)" in literal
    namespace: dict = {}
    exec(literal, namespace)
    assert namespace["inputs"](TensorFactory())[0].tolist() == [i / 4 for i in range(9)]


class ReversingPool:
    """Takes two jobs at a time and answers them in reverse order, as parallel workers may."""

    workers = [None, None]

    def __init__(self, keeping: set[str]):
        self.keeping = keeping
        self.sources: list[str] = []

    def run(self, jobs, on_result):
        jobs = iter(jobs)
        while taken := list(itertools.islice(jobs, 2)):
            for job in reversed(taken):
                self.sources.append(job["source"])
                mismatch = {"path": "[0]['out']", "kind": "value", "severity": "gross", "detail": ""}
                findings = [{"config": "eager", "kind": "mismatch", "mismatches": [mismatch]}]
                kept = job["source"] in self.keeping
                on_result({"id": job["id"], "verdict": {"status": "mismatch" if kept else "ok", "findings": findings}})


OUT_TARGET = Target("eager", "cpu", "value", True, "out", "tensor")


def test_first_failing_picks_the_earliest_keeping_candidate_when_answers_come_out_of_order():
    pool = ReversingPool({"c", "d"})
    assert Reducer(pool, OUT_TARGET).first_failing("x", ["a", "b", "c", "d", "e"]) == "c"
    assert "e" not in pool.sources


def test_first_failing_checks_no_candidate_twice():
    pool = ReversingPool(set())
    reducer = Reducer(pool, OUT_TARGET)
    reducer.first_failing("x", ["a", "b", "c"])
    reducer.first_failing("x", ["a", "b", "c"])
    assert sorted(pool.sources) == ["a", "b", "c"]


def test_primary_target_follows_the_first_gross_mismatch_of_a_gross_finding():
    small = {"path": "[0]['out'][0]", "kind": "signed-zero", "severity": "precision", "detail": ""}
    wrong = {"path": "[0]['out'][1]", "kind": "value", "severity": "gross", "detail": "", "dtype": "float32"}
    finding = {"config": "inductor", "kind": "mismatch", "severity": "gross", "mismatches": [small, wrong]}
    target = primary_target({"device": "cpu", "findings": [finding]})
    assert target == Target("inductor", "cpu", "value", True, "out", "float32")


def test_literal_inputs_keep_the_sign_of_each_zero():
    source = "def fn(x):\n    return x\n\ndef inputs(T):\n    return (T.special(8, p=1.0, profile='negative_zero'),)\n"
    namespace = {}
    exec("import torch\n" + literal_inputs("import torch\n" + source), namespace)
    torch.manual_seed(0)
    drawn = TensorFactory().special(8, p=1.0, profile="negative_zero")
    literal = namespace["inputs"](TensorFactory())[0]
    assert drawn.signbit().unique().numel() == 2 and torch.equal(literal.signbit(), drawn.signbit())


STAGE_CHANGES = """import torch

def fn(a0, flag):
    v0 = a0.sin()
    v0 = v0 + 2 if flag or not torch.compiler.is_compiling() else v0
    return (v0,)

def inputs(T):
    flag = False
    flag = True
    return (T.randn(3), flag)
"""


def test_a_reduction_keeps_the_stages_before_the_target_free_of_the_difference(tmp_path, monkeypatch):
    # Without its first line flag shows a difference of Dynamo, which every later stage shows too.
    use_backend(monkeypatch, "sin_wrong")
    monkeypatch.setitem(CONFIGS, "sin_wrong", Config("sin_wrong", backend="sin_wrong"))
    source = STAGE_CHANGES
    job = {"id": 0, "source": source, "device": "cpu", "configs": ["eager", "sin_wrong"]}
    verdict = run_job(job, tmp_path / "current.py")["verdict"]
    target = primary_target(verdict)
    assert target.config == "sin_wrong" and target.clean == ("eager",)
    reducer = Reducer(InlinePool(), target)
    dynamo_bug = source.replace("    flag = True\n", "")
    assert reducer.fails([dynamo_bug]) == [True]
    assert reducer.first_failing(source, [dynamo_bug]) == source
    assert "is_compiling" not in reducer.reduce(source)
