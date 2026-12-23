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
    ]


@pytest.mark.parametrize("name", ["openvino", "onnxruntime"])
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


def test_export_runs_the_decomposed_program_and_keeps_input_mutations(monkeypatch):
    exported = []
    export = torch.export.export
    monkeypatch.setattr(torch.export, "export", lambda *a, **k: exported.append(1) or export(*a, **k))

    def fn(x):
        total = torch.nn.functional.softmax(x, dim=1).sum(1)
        x.add_(1)
        return total, x * 2

    x = torch.arange(6.0).reshape(3, 2)
    with torch.no_grad():
        eager_x, compiled_x = x.clone(), x.clone()
        expected = fn(eager_x)
        torch._dynamo.reset()
        found = CONFIGS["export"].compile(fn)(compiled_x)

    assert exported
    assert all(torch.allclose(a, b) for a, b in zip(expected, found, strict=True))
    assert torch.equal(eager_x, compiled_x)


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
