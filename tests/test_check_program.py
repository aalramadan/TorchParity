import pytest
import torch
from torch._dynamo.backends.common import aot_autograd

import torchparity.check_program as checking
from torchparity.check_program import _error_summary, check_program, run_program
from torchparity.compile_configs import CONFIGS, Config, resolve_configs
from torchparity.program_loader import Program
from torchparity.tie_order import ReversedTies

VIEWS = """
import torch

def fn(x, y):
    a = x.t()
    a.mul_(2)
    return (a + y).sum(0), a

def inputs(T):
    return T.randn(4, 4), T.randn(4)
"""

GRAD = """
import torch

def fn(x, w):
    return torch.tanh(x @ w).sum(0)

def inputs(T):
    return T.randn(3, 4, requires_grad=True), T.randn(4, 2, requires_grad=True)
"""

STATE = """
import torch

SCALE = 2

def fn(x):
    return x * SCALE

def scenario(f, T):
    global SCALE
    x = T.randn(3)
    first = T.snap(f(x))
    SCALE = 5
    return [first, T.snap(f(x))]
"""


def scaled_backend(gm, example_inputs):
    def run(*args):
        outs = gm(*args)
        return [o * 1.5 if isinstance(o, torch.Tensor) and o.is_floating_point() else o for o in outs]

    return run


STALE = {}


def stale_backend(gm, example_inputs):
    def run(*args):
        if "out" not in STALE:
            STALE["out"] = gm(*args)
        return STALE["out"]

    return run


def test_correct_backend_finds_nothing():
    for source in (VIEWS, GRAD, STATE):
        verdict = check_program(Program(source), "cpu", resolve_configs(["eager", "aot_eager"], "cpu"))
        assert verdict.status == "ok", verdict.findings


def test_wrong_values_are_flagged_with_their_path():
    verdict = check_program(Program(VIEWS), "cpu", [Config("scaled", backend=scaled_backend)])
    assert verdict.status == "mismatch"
    paths = [m["path"] for f in verdict.findings for m in f["mismatches"]]
    assert "[0]['out'][0]" in paths


def test_wrong_gradients_are_flagged():
    verdict = check_program(Program(GRAD), "cpu", [Config("scaled", backend=scaled_backend)])
    kinds = {m["path"].split("]")[1] for f in verdict.findings for m in f["mismatches"]}
    assert "['grads'" in kinds


def refuse(*args):
    raise RuntimeError("no backward")


@pytest.mark.parametrize(
    ("fails", "place"),
    [({"bw_compiler": lambda gm, inputs: refuse}, {"path": "[1]['grads']"}), ({"fw_compiler": refuse}, {})],
)
def test_an_error_names_the_gradients_only_when_the_backward_pass_raised_it(fails, place):
    backend = aot_autograd(**{"fw_compiler": lambda gm, inputs: gm, **fails})
    (finding,) = check_program(Program(GRAD), "cpu", [Config("refuses", backend=backend)]).findings
    assert finding["kind"] == "error" and "no backward" in finding["error"]
    assert {k: v for k, v in finding.items() if k == "path"} == place


def test_stale_results_across_calls_are_flagged():
    STALE.clear()
    verdict = check_program(Program(STATE), "cpu", [Config("stale", backend=stale_backend)])
    assert verdict.status == "mismatch"


def test_program_that_raises_eagerly_is_invalid():
    source = "import torch\n\ndef fn(x):\n    return x @ x\n\ndef inputs(T):\n    return T.randn(2, 3)\n"
    assert check_program(Program(source), "cpu", resolve_configs(["eager"], "cpu")).status == "invalid"


def test_reference_run_uses_float64():
    run = run_program(Program(VIEWS), "cpu", reference=True)
    assert run.leaves is not None
    tensors = [leaf.value.tensor for leaf in run.leaves if leaf.kind == "tensor"]
    assert tensors and all(t.dtype == torch.float64 for t in tensors)


def test_configurations_follow_their_device():
    names = ["inductor", "inductor-cudagraphs", "inductor-cpp-wrapper", "inductor-max-autotune"]
    assert [c.name for c in resolve_configs(names, "cpu")] == [
        "inductor",
        "inductor-cpp-wrapper",
        "inductor-max-autotune",
    ]
    assert [c.name for c in resolve_configs(names, "cuda")] == names
    assert "inductor-dynamic" in CONFIGS


CAST = """
import torch

def fn(x):
    y = x.to(torch.float32)
    y = y - y.mean()
    return (y * y.sin()).sum() - (y * y.sin()).flip(0).cumsum(0)[-1]

def inputs(T):
    return (T.randn(65536) * 1e3,)
"""

CREATED = """
import torch

def fn(x):
    return x @ torch.ones(4, 2)

def inputs(T):
    return (T.randn(3, 4),)
"""

ROUND_TRIP = """
import torch

def fn(x):
    return x.to(torch.bfloat16).to(torch.float32) * 3

def inputs(T):
    return (T.randn(256),)
"""

RANDOM = """
import torch

def fn(x):
    return x * torch.rand_like(x)

def inputs(T):
    return (T.randn(64),)
"""

NON_LEAF_GRAD = """
import torch

GRAD = True

def fn(a0):
    return a0.sin() * 2

def inputs(T):
    return (T.randn(2, 3, 4, 4, requires_grad=True){layout},)
"""

MODEL = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)

def inputs(T):
    return (T.randn(3, 4),)
"""

CLOCK = """
import time

def fn(x):
    return x + 1, time.perf_counter_ns()

def inputs(T):
    return (T.randn(2),)
"""

CALLS = """
import torch

CALLS = 3

def fn(x):
    x.add_(1)
    return x * 2

def inputs(T):
    return (T.randn(4),)
"""

SHAPES = """
import torch

VARIANTS = ("longer",)

def fn(x):
    return x.cumsum(0)

def inputs(T):
    return (T.randn(4),)

def longer(T):
    return (T.randn(6),)
"""

VIEW_OUT = """
import torch

def fn(x):
    return x[:2]

def inputs(T):
    return (T.randn(4),)
"""


def _dropping_casts(gm, dtype):
    for node in list(gm.graph.nodes):
        if node.op == "call_method" and node.target == "to" and any(a is dtype for a in node.args):
            node.replace_all_uses_with(node.args[0])
            gm.graph.erase_node(node)
    gm.recompile()
    return gm


def float64_backend(gm, example_inputs):
    gm = _dropping_casts(gm, torch.float32)

    def run(*args):
        outs = gm(*[a.double() if isinstance(a, torch.Tensor) and a.is_floating_point() else a for a in args])
        return [o.float() if isinstance(o, torch.Tensor) and o.is_floating_point() else o for o in outs]

    return run


def bfloat16_dropping_backend(gm, example_inputs):
    return _dropping_casts(gm, torch.bfloat16)


class _ScaleGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t):
        return t.clone()

    @staticmethod
    def backward(ctx, *grads):
        return grads[0] * 1.5


def grad_scaled_backend(gm, example_inputs):
    def run(*args):
        return [_ScaleGrad.apply(o) if isinstance(o, torch.Tensor) and o.requires_grad else o for o in gm(*args)]

    return run


GRAD_MODES = []


def grad_mode_backend(gm, example_inputs):
    GRAD_MODES.append(torch.is_grad_enabled())
    return gm


def failing_backend(gm, example_inputs):
    raise RuntimeError("backend failed")


def cloning_backend(gm, example_inputs):
    def run(*args):
        return [o.clone() if isinstance(o, torch.Tensor) else o for o in gm(*args)]

    return run


def _paths(verdict):
    return [m["path"] for f in verdict.findings for m in f.get("mismatches", [])]


@pytest.mark.parametrize("source", [CAST, CREATED])
def test_reference_run_of_casts_and_created_tensors_uses_float64(source):
    eager = run_program(Program(source), "cpu")
    run = run_program(Program(source), "cpu", reference=True, casts=eager.casts)
    assert run.leaves is not None, run.error
    tensors = [leaf.value.tensor for leaf in run.leaves if leaf.kind == "tensor"]
    assert tensors and all(t.dtype == torch.float64 for t in tensors)


def test_compile_more_accurate_than_eager_passes_despite_a_float32_cast():
    verdict = check_program(Program(CAST), "cpu", [Config("float64", backend=float64_backend)])
    assert verdict.status == "ok", verdict.findings


def test_dropped_bfloat16_round_trip_is_flagged():
    verdict = check_program(Program(ROUND_TRIP), "cpu", [Config("dropped", backend=bfloat16_dropping_backend)])
    assert verdict.status == "mismatch"
    assert "[0]['out']" in _paths(verdict)


def test_eager_run_notes_random_draws_inside_fn():
    assert run_program(Program(RANDOM), "cpu").random_draws
    assert not run_program(Program(VIEWS), "cpu").random_draws


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_eager_run_notes_random_draws_on_the_gpu():
    assert run_program(Program(RANDOM), "cuda").random_draws
    assert not run_program(Program(VIEWS), "cuda").random_draws


def test_random_programs_skip_configurations_that_draw_other_numbers():
    verdict = check_program(Program(RANDOM), "cpu", [Config("scaled", backend=scaled_backend)])
    assert verdict.status == "not-compiled" and verdict.random
    assert verdict.skipped[0]["config"] == "scaled" and "random" in verdict.skipped[0]["reason"]


def test_a_check_that_compiles_no_configuration_is_not_compiled():
    verdict = check_program(Program(RANDOM), "cpu", resolve_configs(["aot_eager_decomp_partition"], "cpu"))
    assert verdict.status == "not-compiled" and verdict.skipped[0]["config"] == "aot_eager_decomp_partition"
    assert check_program(Program(VIEWS), "cpu", []).status == "not-compiled"


def test_random_programs_run_inductor_with_the_random_numbers_of_the_uncompiled_run():
    verdict = check_program(Program(RANDOM), "cpu", resolve_configs(["inductor"], "cpu"))
    assert verdict.status == "ok", verdict.findings
    assert verdict.to_dict()["random"] is True


def test_random_values_are_not_compared_under_configurations_that_draw_their_own():
    config = Config("own-draws", backend=scaled_backend, own_random=True)
    verdict = check_program(Program(RANDOM), "cpu", [config])
    assert verdict.status == "ok", verdict.findings


def reshaped_backend(gm, example_inputs):
    def run(*args):
        return [o.reshape(-1, 1) if isinstance(o, torch.Tensor) else o for o in gm(*args)]

    return run


def test_random_programs_keep_their_shape_checks_under_configurations_that_draw_their_own():
    config = Config("own-draws", backend=reshaped_backend, own_random=True)
    verdict = check_program(Program(RANDOM), "cpu", [config])
    assert verdict.status == "mismatch"
    assert any(m["kind"] == "shape" for f in verdict.findings for m in f["mismatches"])


@pytest.mark.parametrize(
    ("name", "own_random"),
    [
        ("inductor", False),
        ("onnxruntime", True),
        ("openvino", True),
        ("inductor-fallback-random", False),
        ("aot_eager", False),
    ],
)
def test_configurations_that_draw_their_own_random_numbers_are_marked(name, own_random):
    assert CONFIGS[name].own_random is own_random


@pytest.mark.parametrize("layout", ["", ".transpose(2, 3)", ".contiguous(memory_format=torch.channels_last)"])
def test_wrong_gradients_of_non_leaf_inputs_are_flagged(layout):
    source = NON_LEAF_GRAD.replace("{layout}", layout)
    verdict = check_program(Program(source), "cpu", [Config("scaled", backend=grad_scaled_backend)])
    assert verdict.status == "mismatch"
    assert any("['grads']" in p for p in _paths(verdict))


def test_inference_configurations_compile_and_compare_without_grad():
    GRAD_MODES.clear()
    config = Config("inference", backend=grad_mode_backend, inference=True)
    verdict = check_program(Program(MODEL), "cpu", [config, Config("eager", backend="eager")])
    assert verdict.status == "ok", verdict.findings
    assert GRAD_MODES == [False]


def test_program_that_differs_between_eager_runs_is_nondeterministic():
    assert check_program(Program(CLOCK), "cpu", resolve_configs(["eager"], "cpu")).status == "nondeterministic"


def test_compile_errors_stay_in_the_verdict_of_a_nondeterministic_program():
    configs = [Config("failing", backend=failing_backend), *resolve_configs(["eager"], "cpu")]
    verdict = check_program(Program(CLOCK), "cpu", configs)
    assert verdict.status == "error"
    assert [(f["config"], f["kind"]) for f in verdict.findings] == [("failing", "error")]


def test_compile_failure_gives_the_error_status():
    verdict = check_program(Program(VIEWS), "cpu", [Config("failing", backend=failing_backend)])
    assert verdict.status == "error"
    assert verdict.findings[0]["kind"] == "error"
    assert "backend failed" in verdict.findings[0]["error"]


def test_each_of_several_calls_is_observed():
    run = run_program(Program(CALLS), "cpu")
    assert run.leaves is not None
    assert any(leaf.path.startswith("[2]['out']") for leaf in run.leaves)
    STALE.clear()
    verdict = check_program(Program(CALLS), "cpu", [Config("stale", backend=stale_backend)])
    assert any(p.startswith("[1]") for p in _paths(verdict))


def test_input_variants_are_called_and_compared():
    STALE.clear()
    verdict = check_program(Program(SHAPES), "cpu", [Config("stale", backend=stale_backend)])
    assert verdict.status == "mismatch"
    assert any(p.startswith("[1]['out']") for p in _paths(verdict))


def test_lost_alias_between_output_and_input_is_flagged():
    assert check_program(Program(VIEW_OUT), "cpu", resolve_configs(["eager"], "cpu")).status == "ok"
    verdict = check_program(Program(VIEW_OUT), "cpu", [Config("cloning", backend=cloning_backend)])
    assert any("['probe']" in p for p in _paths(verdict))


GRAD_VIEW = """
import torch

def fn(a0):
    return (a0[:2] * 1, a0[1:])

def inputs(T):
    return (T.randn(3, requires_grad=True),)
"""


def test_inference_configurations_check_programs_that_return_views_of_grad_inputs():
    GRAD_MODES.clear()
    config = Config("inference", backend=grad_mode_backend, inference=True)
    verdict = check_program(Program(GRAD_VIEW), "cpu", [config])
    assert verdict.status == "ok", verdict.findings
    assert GRAD_MODES == [False]


UPCAST_THEN_WRITE = """
import torch

def fn(x):
    v = x.to(torch.float32)
    v.mul_(2)
    return v + x.to(torch.float32)

def inputs(T):
    return (T.randn(64, dtype=torch.bfloat16),)
"""

DTYPE_BRANCH = """
import torch

def fn(x):
    if x.dtype == torch.float32:
        x = x.float()
    return x * 3

def inputs(T):
    return (T.randn(8),)
"""


def test_wrong_outputs_after_an_upcast_of_a_low_precision_input_are_flagged():
    verdict = check_program(Program(UPCAST_THEN_WRITE), "cpu", [Config("scaled", backend=scaled_backend)])
    assert verdict.status == "mismatch"


def test_float64_run_that_takes_another_branch_than_eager_is_not_used():
    eager = run_program(Program(DTYPE_BRANCH), "cpu")
    assert run_program(Program(DTYPE_BRANCH), "cpu", reference=True, casts=eager.casts).leaves is None
    verdict = check_program(Program(DTYPE_BRANCH), "cpu", [Config("scaled", backend=scaled_backend)])
    details = [m["detail"] for f in verdict.findings for m in f["mismatches"]]
    assert any("no float64 reference" in d for d in details)


SCENARIO_BACKWARD = """
import torch

def fn(x):
    return x * 2

def scenario(f, T):
    x = T.randn(3, requires_grad=True)
    f(x).sum().backward()
    return [T.snap(x.grad)]
"""


def test_inference_configuration_that_eager_cannot_run_without_grad_is_reported_as_skipped():
    verdict = check_program(Program(SCENARIO_BACKWARD), "cpu", [Config("inference", backend="eager", inference=True)])
    assert verdict.status == "not-compiled"
    skipped = verdict.to_dict()["skipped"]
    assert skipped[0]["config"] == "inference" and "grad" in skipped[0]["reason"]


def test_error_summary_follows_the_causes_of_an_onnx_conversion_error():
    class ConversionError(Exception):
        pass

    class DispatchError(Exception):
        pass

    try:
        try:
            raise DispatchError("No ONNX function found for <OpOverload(op='prims.frexp', overload='default')>")
        except DispatchError as inner:
            raise ConversionError("Failed to convert the exported program to an ONNX model.\nNext steps") from inner
    except ConversionError as exc:
        summary = _error_summary(exc)

    assert summary.startswith("ConversionError: DispatchError: No ONNX function found for <OpOverload(op='prims.frexp'")


PARAMETER_GRAD = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(4, 4))

    def forward(self, x):
        w = self.w
        if torch.compiler.is_compiling():
            w = w.detach() * 0.5 + w * 0.5
        return x @ w

def inputs(T):
    return (T.randn(3, 4, requires_grad=True),)
"""

BUFFER = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("count", torch.zeros(3))

    def forward(self, x):
        if not torch.compiler.is_compiling():
            self.count.add_(x)
        return x * 2

def inputs(T):
    return (T.randn(3),)
"""

GLOBAL_LIST = """
import torch

SEEN = []

def fn(x):
    if not torch.compiler.is_compiling():
        SEEN.append(1)
    return x + 1

def inputs(T):
    return (T.randn(3),)
"""

INTEGER_VIEW = """
import torch

def fn(x, y):
    if torch.compiler.is_compiling():
        return x.clone().view(-1), y * 1
    return x.view(-1), y * 1

def inputs(T):
    return T.randint(0, 100, 2, 4), T.randn(3)
"""

OUTPUT_VIEWS = """
import torch

def fn(x):
    y = x * 2
    if torch.compiler.is_compiling():
        return y, y.clone().view(2, 4)
    return y, y.view(2, 4)

def inputs(T):
    return (T.randn(8),)
"""

EMPTY_VIEW = """
import torch

def fn(x):
    y = x * 2
    if torch.compiler.is_compiling():
        return y, y[:0].clone()
    return y, y[:0]

def inputs(T):
    return (T.randn(8),)
"""

GENERATOR_OUT = """
import torch

def fn(x):
    return x * 2, (v for v in range(3))

def inputs(T):
    return (T.randn(4),)
"""

RAISES = """
import torch

def fn(x):
    y = x + 1
    if y.sum() > -1e9:
        raise ValueError("uncompiled rejects this input")
    return y

def inputs(T):
    return (T.randn(3),)
"""


def type_error_backend(gm, example_inputs):
    def run(*args):
        raise TypeError("compiled rejects this input")

    return run


def test_parameter_gradients_of_a_module_are_compared():
    verdict = check_program(Program(PARAMETER_GRAD), "cpu", resolve_configs(["eager"], "cpu"))
    assert "[2]['module']['grads']['w']" in _paths(verdict)


def test_buffers_of_a_module_are_compared():
    verdict = check_program(Program(BUFFER), "cpu", resolve_configs(["eager"], "cpu"))
    assert "[1]['module']['buffers']['count']" in _paths(verdict)


def test_module_globals_that_the_program_changes_are_compared():
    verdict = check_program(Program(GLOBAL_LIST), "cpu", resolve_configs(["eager"], "cpu"))
    assert "globals['SEEN']" in _paths(verdict)


@pytest.mark.parametrize("source", [INTEGER_VIEW, OUTPUT_VIEWS])
def test_storage_shared_among_outputs_and_inputs_is_compared_for_every_dtype(source):
    verdict = check_program(Program(source), "cpu", resolve_configs(["eager"], "cpu"))
    assert any(p.startswith("[1]['probe']['storage']") for p in _paths(verdict)), verdict.findings


def test_copy_in_place_of_a_view_without_elements_is_no_difference():
    verdict = check_program(Program(EMPTY_VIEW), "cpu", resolve_configs(["eager"], "cpu"))
    assert verdict.status == "ok", verdict.findings


def test_returned_generator_does_not_make_the_verdict_depend_on_an_address():
    assert check_program(Program(GENERATOR_OUT), "cpu", resolve_configs(["eager"], "cpu")).status == "ok"
    verdict = check_program(Program(GENERATOR_OUT), "cpu", [Config("scaled", backend=scaled_backend)])
    assert _paths(verdict) == ["[0]['out'][0]"]


def test_another_exception_of_the_compiled_run_is_flagged():
    assert check_program(Program(RAISES), "cpu", resolve_configs(["eager"], "cpu")).status == "invalid"
    verdict = check_program(Program(RAISES), "cpu", [Config("raising", backend=type_error_backend)])
    assert verdict.status == "mismatch"
    mismatch = verdict.findings[0]["mismatches"][0]
    assert mismatch["kind"] == "exception" and "TypeError" in mismatch["detail"]
    assert mismatch["count"] is None and mismatch["allowed"] is None


EXITS = """
import sys

def fn(x):
    y = x + 1
    if y.sum() < 100:
        sys.exit(3)
    return y

def inputs(T):
    return (T.randn(3),)
"""


def test_a_program_that_calls_sys_exit_is_invalid_and_leaves_the_process_alive():
    verdict = check_program(Program(EXITS), "cpu", resolve_configs(["eager"], "cpu"))
    assert verdict.status == "invalid"
    assert "SystemExit: 3" in verdict.eager_error


EAGER_ONLY_RAISE = """
import torch

def fn(x):
    y = x + 1
    if not torch.compiler.is_compiling():
        raise TypeError("uncompiled rejects this input")
    return y

def inputs(T):
    return (T.randn(3),)
"""


def test_compiled_run_that_returns_where_the_uncompiled_run_raises_any_error_is_flagged_on_request():
    configs = resolve_configs(["eager"], "cpu")
    assert check_program(Program(EAGER_ONLY_RAISE), "cpu", configs).status == "invalid"
    verdict = check_program(Program(EAGER_ONLY_RAISE), "cpu", configs, invalid_inputs=True)
    assert verdict.findings[0]["kind"] == "accepts-invalid"


NO_TENSOR_OPERATION = """
def fn(x, n):
    return format(n, "b")

def inputs(T):
    return T.randn(3), 10
"""


def test_verdict_tells_what_each_configuration_compiled():
    verdict = check_program(Program(VIEWS), "cpu", resolve_configs(["eager"], "cpu"))
    assert verdict.status == "ok" and verdict.compiled["eager"]["graphs"] >= 1


def test_program_whose_function_was_not_compiled_gets_its_own_outcome():
    verdict = check_program(Program(NO_TENSOR_OPERATION), "cpu", resolve_configs(["eager"], "cpu"))
    assert verdict.status == "not-compiled"
    assert verdict.to_dict()["compiled"] == {"eager": {"graphs": 0, "graph_breaks": 0}}


GRAPH_BREAK = """
import torch

def fn(x):
    y = x + 1
    print("between graphs")
    return y * 2

def inputs(T):
    return (T.randn(3),)
"""


def test_compiled_autograd_configuration_compiles_the_backward_pass():
    plain = check_program(Program(GRAD), "cpu", [Config("plain", backend="aot_eager")])
    captured = check_program(Program(GRAD), "cpu", [Config("captured", backend="aot_eager", compiled_autograd=True)])
    assert plain.status == captured.status == "ok"
    assert captured.compiled["captured"]["graphs"] > plain.compiled["plain"]["graphs"]


def test_fullgraph_configuration_skips_a_program_with_a_graph_break():
    assert check_program(Program(GRAPH_BREAK), "cpu", [Config("plain", backend="eager")]).status == "ok"
    verdict = check_program(Program(GRAPH_BREAK), "cpu", [Config("whole", backend="eager", fullgraph=True)])
    assert verdict.status == "not-compiled" and not verdict.findings
    assert [s["config"] for s in verdict.skipped] == ["whole"]


GLOBAL_HANDLE = """
import time

class Handle:
    def __init__(self):
        self.opened = time.perf_counter_ns()

    def __repr__(self):
        return f"<Handle handle={self.opened:#x}>"

HANDLE = Handle()

def fn(x):
    return x + 1

def inputs(T):
    return (T.randn(3),)
"""


def test_a_global_object_that_is_not_plain_data_is_not_compared():
    assert check_program(Program(GLOBAL_HANDLE), "cpu", [Config("eager", backend="eager")]).status == "ok"


def test_program_without_a_difference_skips_the_repeat_of_the_uncompiled_run(monkeypatch):
    kinds = []
    real = checking.run_program

    def counted(program, device, config=None, reference=False, **kwargs):
        kinds.append("float64" if reference else "compiled" if config is not None else "uncompiled")
        return real(program, device, config=config, reference=reference, **kwargs)

    monkeypatch.setattr(checking, "run_program", counted)
    assert check_program(Program(VIEWS), "cpu", resolve_configs(["eager"], "cpu")).status == "ok"
    assert kinds == ["uncompiled", "float64", "compiled"]


@pytest.mark.parametrize(("name", "tensors"), [("torchtpu", "tpu"), ("torchax", "cpu")])
def test_a_check_on_a_tpu_places_its_tensors_where_the_library_takes_them(monkeypatch, name, tensors):
    runs = []
    real = checking.run_program

    def recorded(program, device, config=None, reference=False, **kwargs):
        runs.append((device, config.name if config is not None else "float64" if reference else "uncompiled"))
        config = CONFIGS["eager"] if config is not None else None
        return real(program, "cpu", config=config, reference=reference, **kwargs)

    monkeypatch.setattr(checking, "run_program", recorded)
    assert check_program(Program(VIEWS), "tpu", resolve_configs([name], "tpu")).status == "ok"
    assert runs == [(tensors, "uncompiled"), ("cpu", "float64"), (tensors, name)]


RANDOM_NUMBER = """
import torch

def fn(x):
    return x + 1, torch.rand(3).sum().item(), int(torch.randint(0, 10**6, (1,)))

def inputs(T):
    return (T.randn(3),)
"""


def redrawing_backend(gm, example_inputs):
    def run(*args):
        torch.rand(5)
        return gm(*args)

    return run


def test_numbers_drawn_by_a_compiler_with_its_own_random_numbers_are_not_compared():
    drawn = Config("own", backend=redrawing_backend, own_random=True)
    assert check_program(Program(RANDOM_NUMBER), "cpu", [drawn]).status == "ok"


RANDOM_FORMAT = """
import torch

def fn(x):
    return x + torch.rand(3), torch.compiler.is_compiling()

def inputs(T):
    return (T.randn(3),)
"""


def test_a_random_program_runs_under_the_stages_that_draw_as_the_uncompiled_run_does():
    names = ["eager", "aot_eager", "aot_eager_decomp_partition"]
    verdict = check_program(Program(RANDOM_FORMAT), "cpu", resolve_configs(names, "cpu"))
    assert [(f["config"], f["mismatches"][0]["path"]) for f in verdict.findings] == [
        ("eager", "[0]['out'][1]"),
        ("aot_eager", "[0]['out'][1]"),
    ]
    assert [s["config"] for s in verdict.skipped] == ["aot_eager_decomp_partition"]


WRITES_TO_A_LEAF = """
import torch

def fn(x):
    x.add_(1)
    return x * 2

def inputs(T):
    return (T.randn(3, requires_grad=True),)
"""


def test_a_program_that_raises_only_with_grad_is_no_finding_of_an_inference_configuration():
    without_grad = Config("frozen", backend="eager", inference=True)
    verdict = check_program(Program(WRITES_TO_A_LEAF), "cpu", [without_grad], invalid_inputs=True)
    assert verdict.status == "invalid" and not verdict.findings
    assert [s["config"] for s in verdict.skipped] == ["frozen"]


INDEX_ERROR = """
import torch

def fn(x):
    y = x + 1
    return y[7]

def inputs(T):
    return (T.randn(3),)
"""


def test_the_trace_that_dynamo_appends_to_a_message_is_no_other_exception():
    assert check_program(Program(INDEX_ERROR), "cpu", resolve_configs(["eager"], "cpu")).status == "invalid"


UNINITIALIZED = """
import torch

def fn(x):
    return x + 1, torch.empty(9_000_000)[:3] + 0

def inputs(T):
    return (T.randn(3),)
"""


def nine_backend(gm, example_inputs):
    def run(*args):
        first, second = gm(*args)
        return [first, torch.full_like(second, 9.0)]

    return run


TIED_PICKS = """
import torch

def fn(x):
    low = torch.relu(x)
    values, places = torch.topk(low, 3, largest=False)
    return values, places, torch.sort(low, stable=True).indices, x * 2

def inputs(T):
    return (T.tensor([-1.0, 2.0, -3.0, -4.0, -5.0, 6.0]),)
"""


def reversed_ties_backend(gm, example_inputs):
    def run(*args):
        with ReversedTies():
            return gm(*args)

    return run


def test_the_order_of_equal_values_in_topk_is_no_finding():
    verdict = check_program(Program(TIED_PICKS), "cpu", [Config("ties", backend=reversed_ties_backend)])
    assert verdict.status == "ok", verdict.findings


def test_a_wrong_value_beside_equal_values_in_topk_stays_a_finding():
    def wrong_backend(gm, example_inputs):
        def run(*args):
            with ReversedTies():
                values, places, stable, doubled = gm(*args)
            return values, places, stable.flip(0), doubled + 1

        return run

    verdict = check_program(Program(TIED_PICKS), "cpu", [Config("wrong", backend=wrong_backend)])
    assert _paths(verdict) == ["[0]['out'][2]", "[0]['out'][3]"]


def test_a_program_that_returns_uninitialized_memory_is_nondeterministic():
    # The system hands out blocks of this size filled with zeros, therefore two plain runs agree.
    verdict = check_program(Program(UNINITIALIZED), "cpu", [Config("nine", backend=nine_backend)])
    assert verdict.status == "nondeterministic", verdict.findings


CANCELLED_FLOAT64 = """
import torch

def fn(x):
    y = (x - x.mean()).sum()
    small = x * 1e-30
    return y, y.item(), small

def inputs(T):
    return (T.randn(1000, dtype=torch.float64),)
"""


def reordering_backend(scale):
    def backend(gm, example_inputs):
        def run(*args):
            outs = gm(*(a.flip(0) for a in args))
            return [o.flip(0) * (1 + scale) if o.dim() else o + scale for o in outs]

        return run

    return backend


def test_a_float64_sum_in_another_order_passes_within_the_noise_of_nudged_inputs():
    for scale, status in ((0.0, "ok"), (1e-9, "mismatch")):
        config = Config("reordered", backend=reordering_backend(scale))
        verdict = check_program(Program(CANCELLED_FLOAT64), "cpu", [config])
        assert verdict.status == status, (scale, verdict.findings)
    assert _paths(verdict) == ["[0]['out'][0]", "[0]['out'][1]", "[0]['out'][2]"]


AMPLIFIED = """
import torch

def fn(x):
    return torch.exp(x.sum(1) * 4)

def inputs(T):
    return (T.randn(64, 960) * 0.1,)
"""


def summed_in_another_order(gm, example_inputs):
    def run(*args):
        return gm(*(a.sort(dim=1).values for a in args))

    return run


def wrong_by_a_thousandth(gm, example_inputs):
    return lambda *args: [o * 1.001 for o in gm(*args)]


def test_an_amplified_rounding_error_passes_where_a_wrong_value_does_not():
    for backend, status in ((summed_in_another_order, "ok"), (wrong_by_a_thousandth, "mismatch")):
        verdict = check_program(Program(AMPLIFIED), "cpu", [Config("damaged", backend=backend)])
        assert verdict.status == status, verdict.findings


SUBNORMAL = """
import torch

def fn(x):
    return x * 0.5

def inputs(T):
    return (T.tensor([3e-39, 2.0], dtype=torch.float32),)
"""


def flushing_backend(scale):
    def backend(gm, example_inputs):
        def run(*args):
            torch.set_flush_denormal(True)
            try:
                return [o * scale for o in gm(*args)]
            finally:
                torch.set_flush_denormal(False)

        return run

    return backend


@pytest.mark.parametrize(
    ("scale", "flushes", "status"), [(1, True, "ok"), (1, False, "mismatch"), (1.1, True, "mismatch")]
)
def test_a_flushed_subnormal_number_is_no_difference_where_the_compiler_flushes(scale, flushes, status):
    config = Config("flushing", backend=flushing_backend(scale), flushes_subnormals=flushes)
    verdict = check_program(Program(SUBNORMAL), "cpu", [config])
    assert verdict.status == status, verdict.findings
    if scale != 1:
        (difference,) = verdict.findings[0]["mismatches"]
        assert difference["index"] == [1] and difference["count"] == 1


def test_a_deque_of_tensors_is_compared_by_its_elements():
    source = (
        "import collections\nimport torch\n\n\ndef fn(x):\n    return collections.deque([x.sin(), x * 2])\n\n\n"
        "def inputs(T):\n    return (T.randn(4, requires_grad=True),)\n"
    )
    verdict = check_program(Program(source), "cpu", resolve_configs(["aot_eager"], "cpu"))
    assert verdict.status == "ok", verdict.findings
    wrong = check_program(Program(source), "cpu", [Config("scaled", backend=scaled_backend)])
    assert [(m["kind"], m["path"]) for m in wrong.findings[0]["mismatches"]][0] == ("value", "[0]['out'][0]")
