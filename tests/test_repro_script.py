import runpy
import subprocess
import sys

import pytest
import torch
from test_check_program import (
    BUFFER,
    EMPTY_VIEW,
    GLOBAL_LIST,
    NON_LEAF_GRAD,
    OUTPUT_VIEWS,
    PARAMETER_GRAD,
    grad_scaled_backend,
)
from test_reduce import use_backend
from test_triage import detaches
from torch._dynamo import register_backend

from torchparity.check_program import check_program, seed_everything
from torchparity.compile_configs import CONFIGS, Config, resolve_configs
from torchparity.program_loader import Program, load_module
from torchparity.repro_script import compile_call, render_repro
from torchparity.tensor_inputs import TensorFactory
from torchparity.validation import fixed_issue_programs

PROGRAM = """import torch

GRAD = True
CALLS = 2

def fn(a0, a1):
    v0 = a0.t() * a1
    return (v0.sum(0),)

def inputs(T):
    a0 = T.randn(3, 4, requires_grad=True)
    a1 = T.special(4, 1)
    return (a0, a1)
"""

SCENARIO = """import torch

SCALE = 2

def fn(x, data):
    data.append(len(data))
    return x * SCALE, list(data)

def scenario(f, T):
    global SCALE
    data = []
    first = T.snap(f(T.randn(2), data))
    SCALE = 3
    return [first, T.snap(f(T.randn(2), data))]
"""


DRAWS = """import torch

def fn(x):
    return x

def scenario(f, T):
    draws = [T.randn(3), T.rand(2), T.randint(0, 9, 3), T.perm(4), T.mask(3), T.special(6), T.tensor([1.0, 2.0])]
    draws.append(T.like(draws[0]))
    return [d.tolist() for d in draws]
"""

BUILD = """import torch

def build():
    return torch.nn.Linear(2, 2)

def scenario(f, T):
    return [T.snap(f(T.randn(3, 2)))]
"""

VIEWS = """import torch

def fn(a0):
    return (a0[:2] * 1, a0[1:])

def inputs(T):
    return (T.randn(3, requires_grad=True),)
"""

VARIANT = """import torch

VARIANTS = ["inputs_resized"]

def fn(a0):
    return (a0 * 1,)

def inputs(T):
    return (T.randn(3),)

def inputs_resized(T):
    return (T.randn(5),)
"""


@register_backend
def scales_gradients(gm, example_inputs):
    scaled = grad_scaled_backend(gm, example_inputs)

    def run(*args):
        return tuple(scaled(*args))

    return run


GRAD_MODES = []


@register_backend
def records_grad_mode(gm, example_inputs):
    GRAD_MODES.append(torch.is_grad_enabled())
    return gm


CYCLE = """import torch

def fn(x, nums):
    nums.append(nums)
    if torch.compiler.is_compiling():
        nums.append(1)
    return x + 1

def scenario(f, T):
    nums = [1]
    f(T.randn(1), nums)
    return [T.snap(nums)]
"""


GLOBAL_LIST_SCENARIO = GLOBAL_LIST.split("def inputs")[0] + "def scenario(f, T):\n    f(T.randn(3))\n    return [1]\n"


def run_script(text, tmp_path):
    path = tmp_path / "repro.py"
    path.write_text(text)
    return subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300)


def run_in_process(text, tmp_path, capsys) -> tuple[dict, str]:
    path = tmp_path / "repro.py"
    path.write_text(text)
    capsys.readouterr()
    try:
        namespace = runpy.run_path(str(path), run_name="__main__")
    except SystemExit as exc:
        namespace = {"exit": exc.code}
    return namespace, capsys.readouterr().out


def printed_runs(stdout: str) -> tuple[str, str]:
    """Return the printed uncompiled and compiled values, each of which may span several lines."""
    blocks = {"uncompiled": [], "compiled": []}
    current = None
    for line in stdout.splitlines():
        if line.startswith(("uncompiled", "compiled")):
            current = line.split()[0]
            line = line.split(":", 1)[1]
        elif line.startswith("largest difference"):
            current = None
        if current:
            blocks[current].append(line.strip())
    return "\n".join(blocks["uncompiled"]), "\n".join(blocks["compiled"])


def difference_path(source: str, config: str) -> str:
    verdict = check_program(Program(source), "cpu", resolve_configs([config], "cpu"))
    return verdict.findings[0]["mismatches"][0]["path"]


def test_rendered_default_program_runs_without_the_tensor_factory(tmp_path):
    script = render_repro(PROGRAM, "aot_eager", "cpu", "[0]['out'][0]", "value")
    assert "T." not in script and "def inputs():" in script
    done = run_script(script, tmp_path)
    assert done.returncode == 0, done.stderr[-500:]
    uncompiled, compiled = printed_runs(done.stdout)
    assert uncompiled == compiled


def test_a_rendered_tpu_finding_keeps_its_tensors_on_the_cpu_and_runs_torchax_on_the_tpu():
    script = render_repro(PROGRAM, "torchax", "tpu", "[0]['out'][0]", "value")
    call = "torch.compile(fn, backend='torchparity_torchax', dynamic=False, options={'platform': 'tpu'})"
    assert call in script and script.count("'tpu'") == 1


def test_a_rendered_finding_of_torchtpu_runs_both_ways_on_the_tpu_with_products_in_float32(tmp_path):
    script = render_repro(PROGRAM, "torchtpu", "tpu", "[0]['out'][0]", "value")
    assert "torch.compile(fn, backend='tpu', dynamic=False)" in script and ".to('tpu')" in script
    on_cpu = script.replace("backend='tpu'", "backend='eager'").replace("'tpu'", "'cpu'")
    done = run_script(on_cpu + "print(torch.get_float32_matmul_precision())\n", tmp_path)
    assert done.returncode == 0 and done.stdout.splitlines()[-1] == "highest", done.stderr[-500:]


ONE_INPUT = """import torch
{setting}
def fn(x):
    return x * 2

def inputs(T):
    return T.randn(3, requires_grad=True)
"""


@pytest.mark.parametrize(("setting", "path"), [("", "[0]['out']"), ("CALLS = 2", ""), ("GRAD = True", "[1]['grads']")])
def test_a_rendered_program_passes_a_single_returned_input_as_one_argument(setting, path, tmp_path):
    done = run_script(render_repro(ONE_INPUT.format(setting=setting), "eager", "cpu", path, "value"), tmp_path)
    assert done.returncode == 0, done.stderr[-500:]


def test_a_rendered_error_of_the_backward_pass_runs_that_pass(tmp_path):
    source = ONE_INPUT.format(setting="GRAD = True")
    script = render_repro(source, "aot_eager", "cpu", "[1]['grads']", "error:RuntimeError: no backward")
    done = run_script(script, tmp_path)
    assert done.returncode == 0 and "torch.autograd.backward" in script, done.stderr[-500:]


def test_rendered_scenario_program_with_module_state_runs_each_run_in_a_fresh_module(tmp_path):
    script = render_repro(SCENARIO, "eager", "cpu", "[1][1]", "python")
    assert "runpy.run_path(__file__" in script and "SOURCE" not in script
    done = run_script(script, tmp_path)
    assert done.returncode == 0, done.stderr[-500:]
    assert printed_runs(done.stdout) == ("[0, 1]", "[0, 1]")


def test_rendered_scenario_draws_the_inputs_that_torchparity_draws(tmp_path):
    done = run_script(render_repro(DRAWS, "eager", "cpu"), tmp_path)
    assert done.returncode == 0, done.stderr[-500:]
    module = load_module(Program(DRAWS))
    seed_everything(0)
    expected = module.scenario(module.fn, TensorFactory("cpu"))
    assert printed_runs(done.stdout)[0] == str(expected)


def test_rendered_scenario_compiles_what_build_returns(tmp_path):
    done = run_script(render_repro(BUILD, "eager", "cpu", "[0]"), tmp_path)
    assert done.returncode == 0, done.stderr[-500:]
    uncompiled, compiled = printed_runs(done.stdout)
    assert uncompiled.split("grad_fn")[0] == compiled.split("grad_fn")[0]


def test_rendered_script_prints_a_self_referential_value_without_crashing(tmp_path):
    path = difference_path(CYCLE, "eager")
    done = run_script(render_repro(CYCLE, "eager", "cpu", path, "structure"), tmp_path)
    assert done.returncode == 1, done.stderr[-500:]
    uncompiled, compiled = printed_runs(done.stdout)
    assert "<cycle>" in uncompiled and uncompiled != compiled


def test_rendered_default_program_shows_alias_and_requires_grad_differences(monkeypatch, tmp_path, capsys):
    for name in ("sin_wrong", "detaches"):
        use_backend(monkeypatch, name)
    for backend in ("sin_wrong", detaches.__name__):
        path = difference_path(VIEWS, backend)
        namespace, out = run_in_process(render_repro(VIEWS, backend, "cpu", path), tmp_path, capsys)
        uncompiled, compiled = printed_runs(out)
        assert uncompiled != compiled and namespace["exit"] == 1


def test_rendered_variants_draw_the_inputs_that_torchparity_checks(tmp_path, capsys):
    namespace, _ = run_in_process(render_repro(VARIANT, "eager", "cpu", "[1]['out'][0]"), tmp_path, capsys)
    torch.manual_seed(0)
    drawn = [namespace["inputs"]()[0], namespace["inputs_resized"]()[0]]
    seed_everything(0)
    T = TensorFactory("cpu")
    expected = [T.randn(3), T.randn(5)]
    assert all(torch.equal(a, b) for a, b in zip(drawn, expected, strict=True))


def test_compile_call_names_only_the_settings_that_differ():
    assert compile_call(CONFIGS["inductor"]) == "torch.compile(fn)"
    assert compile_call(CONFIGS["inductor-dynamic"]) == "torch.compile(fn, dynamic=True)"
    assert "backend='aot_eager'" in compile_call(CONFIGS["aot_eager"])


def test_fixed_issue_programs_name_their_issue_device_and_configuration():
    programs = fixed_issue_programs()
    assert len(programs) == 20
    for _, facts in programs:
        assert isinstance(facts["issue"], int) and facts["device"] in ("cpu", "cuda")
        assert facts.get("config", "inductor") in CONFIGS


def test_rendered_default_program_shows_wrong_gradients_of_non_leaf_inputs(monkeypatch, tmp_path, capsys):
    use_backend(monkeypatch, "scales_gradients")
    source = NON_LEAF_GRAD.replace("{layout}", ".contiguous(memory_format=torch.channels_last)")
    path = difference_path(source, "scales_gradients")
    assert "['grads']" in path
    _, out = run_in_process(render_repro(source, "scales_gradients", "cpu", path), tmp_path, capsys)
    uncompiled, compiled = printed_runs(out)
    assert uncompiled != compiled


def test_rendered_inference_configuration_compiles_without_grad(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(CONFIGS, "records", Config("records", backend="records_grad_mode", inference=True))
    GRAD_MODES.clear()
    run_in_process(render_repro(VIEWS, "records", "cpu", "[0]['out'][0]"), tmp_path, capsys)
    assert GRAD_MODES == [False]
    assert torch.is_grad_enabled()


def test_rendered_script_compares_the_elements_of_a_returned_deque(tmp_path):
    source = (
        "import collections\nimport torch\n\ndef fn(x):\n    return collections.deque([x.sin()], maxlen=2)\n\n"
        "def inputs(T):\n    return (T.randn(4, requires_grad=True),)\n"
    )
    done = run_script(render_repro(source, "aot_eager", "cpu", "[0]['out']", "python"), tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr[-500:]


@pytest.mark.parametrize("source", [PARAMETER_GRAD, BUFFER, GLOBAL_LIST, GLOBAL_LIST_SCENARIO, OUTPUT_VIEWS])
def test_rendered_script_shows_a_difference_in_module_state_globals_and_shared_storage(source, tmp_path):
    verdict = check_program(Program(source), "cpu", resolve_configs(["eager"], "cpu"))
    difference = verdict.findings[0]["mismatches"][0]
    done = run_script(render_repro(source, "eager", "cpu", difference["path"], difference["kind"]), tmp_path)
    assert done.returncode == 1, done.stderr[-500:]
    uncompiled, compiled = printed_runs(done.stdout)
    assert uncompiled != compiled, done.stdout


def test_rendered_script_ends_with_0_for_a_copy_of_a_view_without_elements(tmp_path):
    done = run_script(render_repro(EMPTY_VIEW, "eager", "cpu", "[1]['probe']['storage'][1]", "type"), tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr[-500:]


PROFILES_OF_SPECIAL = """import torch

def fn(x):
    return x

def scenario(f, T):
    drawn = [T.special(9, profile=p) for p in ("special", "subnormal", "limits", "negative_zero")]
    drawn += [T.special(9, dtype=torch.int8), T.special(9, dtype=torch.float16, p=0.9, profile="limits")]
    return [torch.nan_to_num(d.double(), nan=0.5).tolist() for d in drawn]
"""


def test_rendered_script_draws_the_values_of_every_special_profile(tmp_path, capsys):
    namespace, _ = run_in_process(render_repro(PROFILES_OF_SPECIAL, "eager", "cpu"), tmp_path, capsys)
    module = load_module(Program(PROFILES_OF_SPECIAL))
    seed_everything(0)
    expected = module.scenario(module.fn, TensorFactory("cpu"))
    assert namespace["run"](False) == expected


def test_compile_call_of_other_compilers_can_run():
    assert compile_call(CONFIGS["openvino"]) == (
        "torch.compile(fn, backend='openvino', "
        "options={'device': 'CPU', 'config': {'INFERENCE_PRECISION_HINT': 'f32'}})"
    )
    assert compile_call(CONFIGS["onnxruntime"]) == "torch.compile(fn, backend=onnxruntime_backend, dynamic=False)"
    assert compile_call(CONFIGS["inductor-fullgraph"]) == "torch.compile(fn, fullgraph=True)"


def test_rendered_onnxruntime_script_imports_its_backend_and_runs(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    done = run_script(render_repro(VIEWS, "onnxruntime", "cpu", "[0]['out'][0]", "value"), tmp_path)
    assert done.returncode == 0, done.stderr[-500:]


def test_rendered_compiled_autograd_script_compiles_the_backward_pass(tmp_path, capsys):
    path = "[1]['grads'][0]"
    text = render_repro(VIEWS, "inductor-compiled-autograd", "cpu", path, "value")
    assert "compiled_autograd._enable(torch.compile)" in text
    _, out = run_in_process(text, tmp_path, capsys)
    uncompiled, compiled = printed_runs(out)
    assert uncompiled == compiled


def test_rendered_script_of_a_random_program_draws_the_same_numbers_in_each_run(tmp_path, capsys):
    source = (
        "import torch\n\ndef fn(x):\n    return x + torch.rand_like(x)\n\ndef inputs(T):\n    return (T.randn(3),)\n"
    )
    text = render_repro(source, "inductor", "cpu", "[0]['out']", "value", random=True)
    _, out = run_in_process(text, tmp_path, capsys)
    uncompiled, compiled = printed_runs(out)
    assert uncompiled == compiled


RAISES_IN_BOTH_RUNS = "import torch\n\ndef fn(x):\n    return x @ x\n\ndef inputs(T):\n    return (T.randn(2, 3),)\n"


def test_rendered_script_of_an_accepted_invalid_input_exits_with_0_once_the_compiled_run_raises_too(tmp_path):
    done = run_script(render_repro(RAISES_IN_BOTH_RUNS, "eager", "cpu", "", "accepts-invalid"), tmp_path)
    assert done.returncode == 0, done.stderr[-500:]
    assert "uncompiled run raised RuntimeError" in done.stdout and "compiled run raised RuntimeError" in done.stdout


def test_rendered_script_exits_with_0_when_the_runs_differ_only_in_rounding_or_grad_fn(tmp_path, capsys):
    namespace, _ = run_in_process(render_repro(PROGRAM, "aot_eager", "cpu", "[0]['out'][0]", "value"), tmp_path, capsys)
    assert "exit" not in namespace
    assert not namespace["differs"](torch.ones(3, requires_grad=True) * 2, torch.ones(3, requires_grad=True) + 1)
    assert namespace["differs"](torch.tensor([0.0]), torch.tensor([1e-3])) and namespace["differs"](0.0, -0.0)


SCENARIO_READS_CALLS = """import torch
CALLS = 2

def fn(a0):
    return (a0.sin(),)

def inputs(T):
    return (T.tensor([0.5, 1.0]),)

def scenario(f, T):
    args = inputs(T)
    return [T.snap(f(*args)) for _ in range(CALLS)]
"""

VARIANT_RETURNS_A_NUMBER = """import torch
VARIANTS = ["inputs_resized"]

def fn(x):
    return x.shape[0] + 1

def inputs(T):
    return (T.randn(3),)

def inputs_resized(T):
    return (T.randn(5),)
"""


@pytest.mark.parametrize(
    ("source", "path", "kind"),
    [(SCENARIO_READS_CALLS, "[1][0]", "value"), (VARIANT_RETURNS_A_NUMBER, "[1]['out']", "python")],
)
def test_rendered_script_keeps_the_constants_imports_and_calls_that_its_program_needs(source, path, kind, tmp_path):
    script = render_repro(source, "eager", "cpu", path, kind)
    assert "import copy" in script
    done = run_script(script, tmp_path)
    assert done.returncode == 0, done.stderr[-500:]
    assert "uncompiled result" in done.stdout


COMPILING = "torch.compiler.is_compiling()"
DAMAGED = """import torch

class Box:
    def __init__(self, value):
        self.value = value

def fn(x):
    y = x * 1.1
    return {returned}

def inputs(T):
    return (T.tensor({values}),)
"""


@pytest.mark.parametrize(
    ("returned", "values", "path", "kind", "allowed"),
    [
        # A float64 error that the default tolerance of torch.testing would accept.
        ("y * (1 + 1e-9 * BUG)", "[1.0, 2.0], dtype=torch.float64", "[0]['out']", "value", 4e-15),
        ("y * (1 + 3e-6 * BUG)", "[1.0, 2.0]", "[0]['out']", "value", 2e-6),
        ("(y, torch.tensor(2) if BUG else 4294967298)", "[1.0]", "[0]['out'][1]", "value", None),
        ("(y, Box(3 + BUG))", "[1.0]", "[0]['out'][1]", "python", None),
        ("(y, {2, 1 + BUG})", "[1.0]", "[0]['out'][1]", "python", None),
        ("(y, 1.5 + BUG)", "[1.0]", "[0]['out'][1]", "python", 1e-9),
        ("y * 0.0 * (1 - 2 * BUG)", "[1.0]", "[0]['out']", "signed-zero", None),
    ],
)
def test_rendered_script_exits_with_1_while_the_bug_shows_and_with_0_without_it(
    returned, values, path, kind, allowed, tmp_path
):
    for bug, code in ((COMPILING, 1), ("False", 0)):
        source = DAMAGED.format(returned=returned.replace("BUG", bug), values=values)
        done = run_script(render_repro(source, "eager", "cpu", path, kind, allowed=allowed), tmp_path)
        assert done.returncode == code and "Traceback" not in done.stderr, (bug, done.stdout, done.stderr[-500:])


RAISING = """import torch

def fn(x):
    y = x + 1
    return y[7]

def inputs(T):
    return (T.randn(3),)
"""


RAISES_ANOTHER = """import torch

def fn(x):
    compiling = torch.compiler.is_compiling()
    y = x + 1
    torch._dynamo.graph_break()
    raise (TypeError if compiling else ValueError)("no")

def inputs(T):
    return (T.randn(3),)
"""


def test_rendered_script_of_another_exception_exits_with_0_once_both_runs_raise_the_same(tmp_path):
    done = run_script(render_repro(RAISING, "eager", "cpu", "", "exception"), tmp_path)
    assert done.returncode == 0 and done.stdout.count("run raised ('IndexError'") == 2, done.stderr[-500:]
    done = run_script(render_repro(RAISES_ANOTHER, "eager", "cpu", "", "exception"), tmp_path)
    assert done.returncode == 1 and "compiled run raised ('TypeError', 'no')" in done.stdout, done.stdout


def test_rendered_script_agrees_within_the_allowed_error_and_ignores_the_printed_digits(tmp_path, capsys):
    text = render_repro(PROGRAM, "aot_eager", "cpu", "[0]['out'][0]", "value", allowed=1e-3)
    namespace, _ = run_in_process(text, tmp_path, capsys)
    differs = namespace["differs"]
    assert not differs(torch.tensor([0.12345]), torch.tensor([0.12355]))
    assert differs(torch.tensor([0.12345]), torch.tensor([0.12445]))
    assert differs(torch.tensor([float("inf")]), torch.tensor([1.0]))
    assert not differs({"a": [float("nan")]}, {"a": [float("nan")]})


def test_rendered_compiled_autograd_script_of_an_accepted_invalid_input_ends_without_an_error(tmp_path):
    text = render_repro(RAISES_IN_BOTH_RUNS, "inductor-compiled-autograd", "cpu", "", "accepts-invalid")
    done = run_script(text, tmp_path)
    assert done.returncode == 0, done.stderr[-500:]
