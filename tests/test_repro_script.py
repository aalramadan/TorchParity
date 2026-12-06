import subprocess
import sys

import torch
from test_check_program import NON_LEAF_GRAD, grad_scaled_backend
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

NEAR = """import torch

def fn(a0, a1):
    return (a0 * 1e-3 + a1.detach().sum(),)

def inputs(T):
    return (T.randn(3, requires_grad=True), T.randn(2, requires_grad=True))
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
def nudges(gm, example_inputs):
    def run(*args):
        zero = sum(0 * a.sum() for a in args if isinstance(a, torch.Tensor) and a.requires_grad)
        return tuple(o * (1 + 2.5e-7) + zero if isinstance(o, torch.Tensor) else o for o in gm(*args))

    return run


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


def run_script(text, tmp_path):
    path = tmp_path / "repro.py"
    path.write_text(text)
    return subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300)


def printed_runs(stdout: str) -> tuple[str, str]:
    uncompiled, compiled = stdout.removeprefix("uncompiled:").split("\ncompiled:")
    return uncompiled.strip(), compiled.strip()


def test_rendered_default_program_runs_without_the_tensor_factory(tmp_path):
    script = render_repro(PROGRAM, "aot_eager", "cpu")
    assert "T." not in script.split("def run")[0].split("def make_inputs")[1]
    done = run_script(script, tmp_path)
    assert done.returncode == 0, done.stderr[-500:]
    assert done.stdout.strip() == ""


def test_rendered_scenario_program_prints_both_runs(tmp_path):
    done = run_script(render_repro(SCENARIO, "eager", "cpu"), tmp_path)
    assert done.returncode == 0, done.stderr[-500:]
    labels = [line.split(":")[0] for line in done.stdout.splitlines()]
    assert labels == ["uncompiled", "compiled"]
    uncompiled, compiled = printed_runs(done.stdout)
    assert uncompiled == compiled


def test_rendered_scenario_draws_the_inputs_that_torchparity_draws(tmp_path):
    done = run_script(render_repro(DRAWS, "eager", "cpu"), tmp_path)
    assert done.returncode == 0, done.stderr[-500:]
    module = load_module(Program(DRAWS))
    seed_everything(0)
    expected = module.scenario(module.fn, TensorFactory("cpu"))
    assert printed_runs(done.stdout)[0] == str(expected)


def test_rendered_scenario_compiles_what_build_returns(tmp_path):
    done = run_script(render_repro(BUILD, "eager", "cpu"), tmp_path)
    assert done.returncode == 0, done.stderr[-500:]
    eager, compiled = printed_runs(done.stdout)
    assert eager == compiled


def run_in_process(script: str) -> dict:
    namespace = {"__name__": "__main__"}
    exec(compile(script, "repro.py", "exec"), namespace)
    return namespace


def test_rendered_default_program_shows_alias_and_requires_grad_differences(monkeypatch, capsys):
    for name in ("sin_wrong", "detaches"):
        use_backend(monkeypatch, name)
    run_in_process(render_repro(VIEWS, "sin_wrong", "cpu"))
    assert "['probe']" in capsys.readouterr().out
    run_in_process(render_repro(VIEWS, detaches.__name__, "cpu"))
    assert "requires_grad" in capsys.readouterr().out


def test_rendered_default_program_ignores_differences_that_torchparity_accepts(monkeypatch, capsys):
    use_backend(monkeypatch, "nudges")
    assert check_program(Program(NEAR), "cpu", resolve_configs(["nudges"], "cpu")).status == "ok"
    run_in_process(render_repro(NEAR, "nudges", "cpu"))
    assert capsys.readouterr().out == ""


def test_rendered_variants_draw_the_inputs_that_torchparity_checks():
    namespace = run_in_process(render_repro(VARIANT, "eager", "cpu"))
    torch.manual_seed(0)
    drawn = [namespace["make_inputs"]()[0], namespace["make_inputs_resized"]()[0]]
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


def test_rendered_default_program_shows_wrong_gradients_of_non_leaf_inputs(monkeypatch, capsys):
    use_backend(monkeypatch, "scales_gradients")
    source = NON_LEAF_GRAD.replace("{layout}", ".contiguous(memory_format=torch.channels_last)")
    run_in_process(render_repro(source, "scales_gradients", "cpu"))
    assert "['grads']" in capsys.readouterr().out


def test_rendered_inference_configuration_compiles_without_grad(monkeypatch):
    monkeypatch.setitem(CONFIGS, "records", Config("records", backend="records_grad_mode", inference=True))
    GRAD_MODES.clear()
    run_in_process(render_repro(VIEWS, "records", "cpu"))
    assert GRAD_MODES == [False]
    assert torch.is_grad_enabled()
