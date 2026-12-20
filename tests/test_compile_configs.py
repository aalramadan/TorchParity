import torch

from torchparity.compile_configs import CONFIGS, resolve_configs


def test_only_the_freezing_and_openvino_configurations_run_without_grad():
    assert [c.name for c in CONFIGS.values() if c.inference] == ["inductor-freezing", "openvino"]


def test_openvino_runs_on_the_cpu_only():
    assert [c.name for c in resolve_configs(["openvino"], "cpu")] == ["openvino"]
    assert resolve_configs(["openvino"], "cuda") == []


def test_openvino_compiles_with_float32_precision_on_the_cpu(monkeypatch):
    seen = {}
    monkeypatch.setattr(torch, "compile", lambda target, **kwargs: seen.update(kwargs) or target)

    CONFIGS["openvino"].compile(abs)

    assert seen == {
        "backend": "openvino",
        "options": {"device": "CPU", "config": {"INFERENCE_PRECISION_HINT": "f32"}},
    }
