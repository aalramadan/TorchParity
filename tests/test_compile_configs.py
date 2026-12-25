import os
import subprocess
import sys

import pytest
import torch

from torchparity.check_program import check_program
from torchparity.compile_configs import (
    CONFIGS,
    TPU_TOPOLOGY_VARIABLE,
    config_on,
    find_config,
    resolve_configs,
    sampled_configs,
)
from torchparity.program_loader import Program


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


def test_a_subnormal_number_that_iree_flushes_to_zero_is_no_difference():
    pytest.importorskip("iree.turbine")
    source = (
        "import torch\n\n\ndef fn(x, y):\n    return x * y, x > 0\n\n\n"
        "def inputs(T):\n    return T.tensor([3e-39, 2.0]), T.tensor([0.5, 0.5])\n"
    )

    verdict = check_program(Program(source), "cpu", [CONFIGS["iree"]])

    assert verdict.status == "ok", verdict.findings


def test_halide_generates_the_kernels_of_inductor():
    config = CONFIGS["inductor-halide"]

    assert config.backend == "inductor"
    assert dict(config.options) == {"cpu_backend": "halide", "cuda_backend": "halide"}


def test_inductor_learns_where_the_halide_package_keeps_its_schedulers(tmp_path):
    library = tmp_path / "halide" / "lib64"
    library.mkdir(parents=True)
    (tmp_path / "halide" / "__init__.py").touch()
    (library / "libautoschedule_adams2019.so").touch()
    code = "import os, torchparity.compile_configs; print(os.environ['HALIDE_LIB'])"
    paths = [str(tmp_path), *sys.path]
    for chosen, expected in ((None, str(library)), ("/opt/halide", "/opt/halide")):
        env = {k: v for k, v in os.environ.items() if k != "HALIDE_LIB"} | {"PYTHONPATH": os.pathsep.join(paths)}
        env |= {"HALIDE_LIB": chosen} if chosen else {}
        run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        assert run.stdout.strip() == expected, run.stderr


def test_fuzzing_adds_compiled_autograd_to_a_small_share_of_programs():
    names = ["aot_eager", "inductor"]
    added = [seed for seed in range(4000) if sampled_configs(names, seed) != names]
    assert 120 < len(added) < 280
    assert sampled_configs(names, added[0]) == [*names, "inductor-compiled-autograd"]
    assert all(
        sampled_configs(["inductor-fallback-random"], seed) == ["inductor-fallback-random"] for seed in range(500)
    )


def test_a_name_with_drawn_options_gives_inductor_with_these_options():
    name = "inductor-options:cpp.simdlen=1+use_dce=False"
    config = find_config(name)
    assert config is not None and config.name == name and config.backend == "inductor"
    assert config.compile_arguments()["options"] == {"cpp.simdlen": 1, "use_dce": False}
    assert resolve_configs([name], "cpu") == [config] == [config_on(name, "cuda")]
    assert find_config("inductor-options:use_dce") is None and find_config(None) is None
    with pytest.raises(ValueError, match="unknown configurations: inductor-options:use_dce;"):
        resolve_configs(["inductor-options:use_dce"], "cpu")


def test_new_configurations_are_known_by_name():
    assert CONFIGS["inductor-fullgraph"].fullgraph
    assert CONFIGS["inductor-compiled-autograd"].compiled_autograd


def test_torchax_runs_on_jax_with_static_shapes_and_its_own_random_numbers_on_the_cpu_only():
    for name in ("torchax", "torchax-tpu"):
        config = CONFIGS[name]
        assert config.backend == "torchparity_torchax" and config.dynamic is False and config.own_random
        assert resolve_configs([name], "cpu") == [config] and resolve_configs([name], "cuda") == []
    assert dict(CONFIGS["torchax"].options) == {}
    assert dict(CONFIGS["torchax-tpu"].options) == {"topology": "v5e:1x1"}


def test_the_tpu_topology_of_torchax_tpu_comes_from_its_environment_variable():
    script = "from torchparity.compile_configs import CONFIGS; print(dict(CONFIGS['torchax-tpu'].options))"
    environment = dict(os.environ, **{TPU_TOPOLOGY_VARIABLE: "v4:2x2x1"})
    done = subprocess.run([sys.executable, "-c", script], env=environment, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "{'topology': 'v4:2x2x1'}"


def test_a_check_on_a_tpu_runs_torchax_there_unless_it_names_torchtpu():
    (config,) = resolve_configs(["inductor", "openvino", "torchax-tpu"], "tpu")
    assert config.name == "torchax" and dict(config.options) == {"platform": "tpu"}
    assert resolve_configs(["inductor", "torchtpu"], "tpu") == [CONFIGS["torchtpu"]]
    with pytest.raises(ValueError, match="one at a time"):
        resolve_configs(["torchax", "torchtpu"], "tpu")
    with pytest.raises(ValueError, match="inductr"):
        resolve_configs(["inductr"], "tpu")


def test_torchtpu_runs_on_a_tpu_only():
    assert CONFIGS["torchtpu"].backend == "tpu" and CONFIGS["torchtpu"].own_random
    assert [c.name for d in ("cpu", "cuda") for c in resolve_configs(["eager", "torchtpu"], d)] == ["eager", "eager"]
