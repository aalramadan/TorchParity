import pytest
import torch

from torchparity.compile_configs import CONFIGS, resolve_configs, sampled_configs


def test_only_freezing_and_the_compilers_for_deployment_run_without_grad():
    assert [c.name for c in CONFIGS.values() if c.inference] == [
        "inductor-freezing",
        "openvino",
        "onnxruntime",
        "export",
        "aotinductor",
        "tvm",
        "iree",
    ]


@pytest.mark.parametrize("name", ["openvino", "onnxruntime", "tvm", "iree"])
def test_other_compilers_run_on_the_cpu_only(name):
    assert [c.name for c in resolve_configs([name], "cpu")] == [name]
    assert resolve_configs([name], "cuda") == []


def test_openvino_compiles_with_float32_precision_on_the_cpu(monkeypatch):
    seen = {}
    monkeypatch.setattr(torch, "compile", lambda target, **kwargs: seen.update(kwargs) or target)

    CONFIGS["openvino"].compile(abs)

    assert seen == {
        "backend": "openvino",
        "options": {"device": "CPU", "config": {"INFERENCE_PRECISION_HINT": "f32"}},
    }


def test_onnxruntime_keeps_input_mutations_and_output_views():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")

    def fn(x, mask):
        total = x.sum(1)
        doubled = total * 2
        total.masked_fill_(mask, 1.0)
        x.add_(1)
        return doubled, x.t(), torch.nn.functional.gelu(total)

    x = torch.arange(6.0).reshape(3, 2)
    mask = torch.tensor([True, False, True])
    with torch.no_grad():
        eager_x, compiled_x = x.clone(), x.clone()
        expected = fn(eager_x, mask)
        torch._dynamo.reset()
        found = CONFIGS["onnxruntime"].compile(fn)(compiled_x, mask)

    assert all(torch.allclose(a, b) for a, b in zip(expected, found, strict=True))
    assert torch.equal(eager_x, compiled_x)
    assert found[1]._base is compiled_x


def test_export_runs_the_decomposed_program_and_keeps_mutations_views_and_detached_inputs(monkeypatch):
    exported = []
    export = torch.export.export
    monkeypatch.setattr(torch.export, "export", lambda *a, **k: exported.append(1) or export(*a, **k))

    def fn(x, w):
        total = torch.nn.functional.softmax(x, dim=1).sum(1)
        x.add_(1)
        return total, x * 2, x.t(), w.detach()

    x = torch.arange(6.0).reshape(3, 2)
    w = torch.randn(3, requires_grad=True)
    with torch.no_grad():
        eager_x, compiled_x = x.clone(), x.clone()
        expected = fn(eager_x, w)
        torch._dynamo.reset()
        found = CONFIGS["export"].compile(fn)(compiled_x, w)

    assert exported
    assert all(torch.allclose(a, b) for a, b in zip(expected, found, strict=True))
    assert torch.equal(eager_x, compiled_x)
    assert found[2]._base is compiled_x
    assert not found[3].requires_grad


def test_aotinductor_runs_each_graph_from_a_compiled_package(monkeypatch):
    packaged = []
    package = torch._inductor.aoti_compile_and_package
    monkeypatch.setattr(
        torch._inductor, "aoti_compile_and_package", lambda *a, **k: packaged.append(1) or package(*a, **k)
    )

    def fn(x, y):
        y.mul_(2)
        return torch.relu(x @ y.T), (x.sin() + y).sum(0)

    x, y = torch.randn(4, 3), torch.randn(4, 3)
    with torch.no_grad():
        eager_y, compiled_y = y.clone(), y.clone()
        expected = fn(x, eager_y)
        torch._dynamo.reset()
        found = CONFIGS["aotinductor"].compile(fn)(x, compiled_y)

    assert packaged
    assert all(torch.allclose(a, b) for a, b in zip(expected, found, strict=True))
    assert torch.equal(eager_y, compiled_y)


def test_aotinductor_compiles_a_graph_that_creates_a_tensor_constant():
    def fn(values, indices):
        return values.index_put((indices,), torch.tensor(3, dtype=values.dtype), accumulate=True)

    values, indices = torch.randn(1), torch.tensor([0])
    with torch.no_grad():
        expected = fn(values, indices)
        torch._dynamo.reset()
        found = CONFIGS["aotinductor"].compile(fn)(values, indices)

    assert torch.allclose(expected, found)


@pytest.mark.parametrize(("name", "package"), [("tvm", "tvm"), ("iree", "iree.turbine")])
def test_tvm_and_iree_compile_a_function_without_grad(name, package):
    pytest.importorskip(package)

    def fn(x, y):
        return torch.sigmoid(x) * y + torch.tanh(x - y)

    x, y = torch.randn(4, 3), torch.randn(4, 3)
    with torch.no_grad():
        torch._dynamo.reset()
        found = CONFIGS[name].compile(fn)(x, y)

    assert torch.allclose(found, fn(x, y), atol=1e-6)


def test_halide_generates_the_kernels_of_inductor():
    config = CONFIGS["inductor-halide"]

    assert config.backend == "inductor"
    assert dict(config.options) == {"cpu_backend": "halide", "cuda_backend": "halide"}


def test_fuzzing_adds_compiled_autograd_to_a_small_share_of_programs():
    names = ["aot_eager", "inductor"]
    added = [seed for seed in range(4000) if sampled_configs(names, seed) != names]
    assert 120 < len(added) < 280
    assert sampled_configs(names, added[0]) == [*names, "inductor-compiled-autograd"]
    assert all(
        sampled_configs(["inductor-fallback-random"], seed) == ["inductor-fallback-random"] for seed in range(500)
    )


def test_new_configurations_are_known_by_name():
    assert CONFIGS["inductor-fullgraph"].fullgraph
    assert CONFIGS["inductor-compiled-autograd"].compiled_autograd
