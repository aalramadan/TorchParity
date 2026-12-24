import importlib.util
import pkgutil
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from simulated_tpu import simulate_tpu

from torchparity import compile_configs, preflight
from torchparity.check_program import check_program
from torchparity.cli import main
from torchparity.compile_configs import CONFIGS, ON_TPU, resolve_configs
from torchparity.program_loader import Program
from torchparity.run_folder import read_results
from torchparity.worker import run_job

torchax_backend = pytest.importorskip("torchparity.torchax_backend", reason="the torchax extra is not installed")
jax = pytest.importorskip("jax")
needs_libtpu = pytest.mark.skipif(importlib.util.find_spec("libtpu") is None, reason="libtpu is not installed")
PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"


def compiled(fn, *args, **options):
    torch._dynamo.reset()
    with torch.no_grad():
        return torch.compile(fn, backend=torchax_backend.torchax_backend, dynamic=False, options=options)(*args)


def test_values_and_dtypes_match_pytorch_with_int64_and_float64_kept():
    def fn(x, i, d):
        y = torch.nn.functional.layer_norm(x @ x.t(), (3,))
        return y.sum(0), i.sum(), (i * 3).cumsum(0), d.exp(), y > 0

    args = (torch.randn(3, 3), torch.arange(5) * 2**40, torch.randn(3, dtype=torch.float64))
    expected = fn(*args)
    found = compiled(fn, *args)

    assert [t.dtype for t in found] == [t.dtype for t in expected]
    assert all(type(t) is torch.Tensor and t.device.type == "cpu" for t in found)
    assert torch.equal(found[1], expected[1]) and torch.equal(found[2], expected[2])
    assert torch.allclose(found[0], expected[0], atol=1e-6) and torch.allclose(found[3], expected[3])


def test_input_mutations_and_views_of_inputs_survive_the_jax_run():
    def fn(x):
        x.add_(1)
        return x.t(), x * 2

    eager_x = torch.randn(2, 3)
    compiled_x = eager_x.clone()
    expected = fn(eager_x)
    found = compiled(fn, compiled_x)

    assert torch.equal(compiled_x, eager_x)
    assert found[0]._base is compiled_x and torch.equal(found[1], expected[1])


def test_an_update_without_grad_reaches_a_view_of_a_leaf_that_requires_it():
    def fn(x):
        with torch.no_grad():
            x.mul_(7)
        return x + 1

    eager_leaf, compiled_leaf = torch.ones(4, 2, requires_grad=True), torch.ones(4, 2, requires_grad=True)
    expected = fn(eager_leaf[1:])
    torch._dynamo.reset()
    found = torch.compile(fn, backend=torchax_backend.torchax_backend, dynamic=False)(compiled_leaf[1:])
    found.sum().backward()

    assert torch.equal(found, expected) and torch.equal(compiled_leaf, eager_leaf)
    assert torch.equal(compiled_leaf.grad[:, 0], torch.tensor([0.0, 1.0, 1.0, 1.0]))


def test_updates_of_several_inputs_without_an_output_reach_each_input():
    def fn(x, y):
        x.add_(1)
        y.copy_(x[0])

    x, y = torch.zeros(2, 2), torch.zeros(2)
    compiled(fn, x, y)
    assert torch.equal(x, torch.ones(2, 2)) and torch.equal(y, torch.ones(2))


def test_an_output_that_views_another_output_shares_its_storage():
    def fn(a):
        v0 = torch.outer(a, a)
        return v0.t().unbind(0)[0], v0, v0 + 1

    a = torch.randn(4)
    found = compiled(fn, a)

    storages = [out.untyped_storage().data_ptr() for out in found]
    assert storages[0] == storages[1] != storages[2]
    assert all(got.stride() == want.stride() and torch.equal(got, want) for got, want in zip(found, fn(a), strict=True))


def test_a_part_of_an_input_that_requires_grad_stays_a_view_of_that_input():
    torch._dynamo.reset()
    fn = torch.compile(lambda x: x.split(2, -1)[-1], backend=torchax_backend.torchax_backend, dynamic=False)
    for x in (torch.zeros(3, 4), torch.zeros(5, 4)[2:]):
        x.requires_grad_()
        part = fn(x)
        part.sum().backward()
        with torch.no_grad():
            part.detach().add_(1)

        assert torch.equal(x.detach(), torch.tensor([0.0, 0.0, 1.0, 1.0]).expand(3, 4))
        assert torch.equal(x.grad, torch.tensor([0.0, 0.0, 1.0, 1.0]).expand(3, 4))


def test_outputs_own_writable_memory():
    found = compiled(lambda x: x.exp(), torch.zeros(4))
    found.add_(1)
    assert torch.equal(found, torch.full((4,), 2.0))


def test_tensor_constants_of_a_graph_reach_jax():
    def fn(x):
        return x * torch.tensor([1.0, 2.0, 3.0]) + torch.tensor(5, dtype=torch.int64)

    x = torch.randn(3)
    assert torch.allclose(compiled(fn, x), fn(x))


def test_gradients_flow_through_jax_to_the_inputs_that_require_them():
    def fn(x, w):
        return (x.to(torch.float16).to(torch.float32) @ w).relu().sum()

    x, w = torch.randn(3, 3), torch.randn(3, 2, requires_grad=True)
    fn(x, w).backward()
    expected, w.grad = w.grad, None
    torch._dynamo.reset()
    torch.compile(fn, backend=torchax_backend.torchax_backend, dynamic=False)(x, w).backward()

    assert torch.allclose(w.grad, expected, atol=1e-6)


def test_tensors_that_a_graph_creates_on_the_cpu_stay_in_jax():
    def fn(x):
        return x.to(device="cpu", dtype=torch.float64, copy=True) + torch.full((3,), 2.0, device=x.device)

    x = torch.randn(3)
    assert torch.equal(compiled(fn, x), fn(x))


def test_random_operators_run_again_without_leaking_jax_tracers():
    def fn(x):
        return x + torch.rand(4)

    first, second = compiled(fn, torch.zeros(4)), compiled(fn, torch.zeros(4))
    assert all(((t >= 0) & (t < 1)).all() for t in (first, second))


def test_an_update_that_dynamo_writes_as_a_prim_of_inductor_runs_in_jax():
    def fn(p, step):
        p.addcdiv_(step, step.abs() + 1, value=-0.5)
        p.addcmul_(step, step, value=0.25)
        return p

    p, step = torch.randn(4), torch.randn(4)
    assert torch.allclose(compiled(fn, p.clone(), step), fn(p.clone(), step), atol=1e-6)


def test_a_subnormal_number_that_xla_flushes_to_zero_is_no_difference():
    source = (
        "import torch\n\n\ndef fn(x, y):\n    return x * y\n\n\n"
        "def inputs(T):\n    return T.tensor([3e-39, 2.0]), T.tensor([0.5, 0.5])\n"
    )
    verdict = check_program(Program(source), "cpu", [CONFIGS["torchax"]])
    assert verdict.status == "ok", verdict.findings


def test_a_value_of_another_dtype_than_its_trace_fails_with_the_two_dtypes():
    graph = torch.fx.symbolic_trace(lambda x: (x + 1,))
    run = torchax_backend.torchax_backend(graph, [torch.ones(2, dtype=torch.float16)])
    with pytest.raises(TypeError, match="input 0 of the graph is torch.float32, compiled for torch.float16"):
        run(torch.ones(2))


def test_an_operator_without_a_jax_lowering_fails_with_its_name():
    with pytest.raises(Exception, match="aten::special_airy_ai"):
        compiled(torch.special.airy_ai, torch.randn(3))


def test_loading_the_backend_keeps_torch_compile_and_the_attention_fast_path_of_pytorch():
    assert torch.backends.mha.get_fastpath_enabled()
    torch._dynamo.reset()
    assert torch.equal(torch.compile(torch.sin, backend="aot_eager")(torch.ones(2)), torch.ones(2).sin())


def test_products_and_convolutions_ask_a_tpu_for_the_full_precision_of_float32(monkeypatch):
    def fn(x, weights):
        return x @ x.t(), torch.nn.functional.conv1d(x[None], weights)

    lowered = []
    compile_lowered = jax.stages.Lowered.compile

    def record(self):
        lowered.append(self.as_text())
        return compile_lowered(self)

    monkeypatch.setattr(jax.stages.Lowered, "compile", record)
    compiled(fn, torch.randn(3, 3), torch.randn(2, 3, 2))

    contractions = [line for line in lowered[0].splitlines() if "dot_general" in line or "convolution" in line]
    assert len(contractions) == 2 and all("HIGHEST" in line for line in contractions)


@needs_libtpu
def test_the_topology_option_compiles_each_graph_for_the_tpu_and_takes_values_from_the_jax_cpu(monkeypatch):
    topologies = []
    describe = torchax_backend.topologies.get_topology_desc
    monkeypatch.setattr(
        torchax_backend.topologies, "get_topology_desc", lambda **k: topologies.append(k) or describe(**k)
    )
    torchax_backend.tpu_chip.cache_clear()
    x = torch.randn(4, 4)

    found = compiled(lambda x: (x @ x).relu(), x, topology="v5e:1x1")

    assert topologies == [{"topology_name": "v5e:1x1", "platform": "tpu"}]
    assert torch.allclose(found, (x @ x).relu(), atol=1e-6)


@needs_libtpu
def test_a_topology_that_the_tpu_compiler_rejects_fails_with_the_topology():
    torchax_backend.tpu_chip.cache_clear()
    with pytest.raises(Exception, match="TpuCompileFailed: the TPU compile for v9z:1x1 failed"):
        compiled(torch.sin, torch.randn(3), topology="v9z:1x1")


@needs_libtpu
def test_an_operator_without_a_jax_lowering_is_no_failure_of_the_tpu_compiler():
    with pytest.raises(Exception, match="aten::special_airy_ai") as failure:
        compiled(torch.special.airy_ai, torch.randn(3), topology="v5e:1x1")
    assert "TPU compile" not in str(failure.value)


def test_the_tpu_platform_fails_where_jax_sees_no_tpu():
    try:
        torchax_backend.jax.devices("tpu")
    except RuntimeError:
        pass
    else:
        pytest.skip("JAX sees a TPU")
    with pytest.raises(Exception, match="tpu"):
        compiled(torch.sin, torch.randn(3), platform="tpu")


def test_a_tpu_job_compares_torchax_on_the_device_with_the_uncompiled_run_on_the_cpu(tmp_path, monkeypatch):
    platforms = []
    devices = torchax_backend.jax.devices
    # The JAX CPU stands in for the TPU, which this check of the whole job does not need.
    monkeypatch.setattr(torchax_backend.jax, "devices", lambda name=None: platforms.append(name) or devices("cpu"))
    config = replace(ON_TPU["torchax"], backend=torchax_backend.torchax_backend)
    monkeypatch.setitem(compile_configs.ON_TPU, "torchax", config)

    result = run_job({"id": 0, "family": "tensor", "seed": 3, "device": "tpu"}, tmp_path / "program.py")

    assert result["device"] == "tpu" and result["verdict"]["status"] == "ok", result["verdict"]
    assert platforms and set(platforms) == {"tpu"}


FLOAT64 = """
import torch

def fn(x):
    return x.exp(), x * SCALE

def inputs(T):
    return (T.randn(5, dtype=torch.float64),)
"""


@pytest.mark.parametrize(
    ("scale", "error", "status"), [(3, 2.0**-46, "ok"), (3, 2.0**-40, "mismatch"), (1e200, 1.0, "ok")]
)
def test_float64_on_a_tpu_is_judged_by_the_bits_and_the_range_that_it_keeps(monkeypatch, scale, error, status):
    devices, to_torch = torchax_backend.jax.devices, torchax_backend.mappings.j2t
    monkeypatch.setattr(torchax_backend.jax, "devices", lambda name=None: devices("cpu"))
    monkeypatch.setattr(torchax_backend.mappings, "j2t", lambda out, **kwargs: to_torch(out, **kwargs) * (1 + error))
    program = Program(FLOAT64.replace("SCALE", str(scale)))

    assert check_program(program, "tpu", resolve_configs(["torchax"], "tpu")).status == status
    assert check_program(program, "cpu", resolve_configs(["torchax"], "cpu")).status == "mismatch"


@needs_libtpu
def test_a_campaign_on_a_tpu_opens_the_chip_in_one_process_at_a_time(tmp_path, monkeypatch, capsys):
    simulate_tpu(tmp_path / "tpu", monkeypatch)
    preflight.tpu_problem.cache_clear()
    try:
        assert main(["fuzz", "--out", str(tmp_path / "run"), "--devices", "tpu", "--max-programs", "6"]) == 0
    finally:
        preflight.tpu_problem.cache_clear()
    records = read_results(tmp_path / "run")
    assert len(records) == 6 and {r["device"] for r in records} == {"tpu"}
    assert not [r for r in records if r["status"] in ("environment", "error")], capsys.readouterr().out


def test_the_entry_point_of_the_package_names_the_backend_of_the_torchax_configurations():
    backends = tomllib.loads(PYPROJECT.read_text())["project"]["entry-points"]["torch_dynamo_backends"]
    names = {CONFIGS["torchax"].backend, CONFIGS["torchax-tpu"].backend}

    assert len(names) == 1
    assert pkgutil.resolve_name(backends[names.pop()]) is torchax_backend.torchax_backend
