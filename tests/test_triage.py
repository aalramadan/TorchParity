import tempfile
from pathlib import Path

import torch
from test_reduce import RAISES_EAGERLY, InlinePool, mismatch_target, use_backend
from torch._dynamo import register_backend

from torchparity import triage as triage_module
from torchparity.compile_configs import CONFIGS, Config
from torchparity.triage import check_with_build, primary_target, triage
from torchparity.worker import run_job

GRADIENT_SIN = """import torch

def fn(a0):
    return (a0.sin(),)

def inputs(T):
    return (T.randn(3, requires_grad=True),)
"""

PRINTS_A_DICT = """import torch

print({'start': 1})

def fn(a0):
    return (a0 + 1,)

def inputs(T):
    return (T.randn(3),)
"""


@register_backend
def detaches(gm, example_inputs):
    def run(*args):
        return tuple(o.detach() if isinstance(o, torch.Tensor) else o for o in gm(*args))

    return run


@register_backend
def refuses(gm, example_inputs):
    raise RuntimeError("the backend refuses every graph")


def test_triage_names_only_the_backends_that_show_the_target_kind(monkeypatch):
    for name in ("detaches", "sin_wrong"):
        use_backend(monkeypatch, name)
    monkeypatch.setattr(triage_module, "LOCALIZATION", ("detaches", "sin_wrong"))
    report = triage(GRADIENT_SIN, mismatch_target("sin_wrong"), InlinePool())
    assert report["reproduced"] == "3 of 3"
    assert report["backends"] == {"detaches": False, "sin_wrong": True}


def test_triage_localizes_a_compile_error_and_judges_the_job_of_the_other_device(monkeypatch):
    use_backend(monkeypatch, "refuses")
    monkeypatch.setattr(triage_module, "LOCALIZATION", ("eager", "refuses"))
    job = {"id": 0, "source": GRADIENT_SIN, "device": "cpu", "configs": ["refuses"]}
    target = primary_target(run_job(job, Path(tempfile.mkdtemp()) / "current.py")["verdict"])
    assert target is not None and target.kind.startswith("error:")
    pool = InlinePool()
    report = triage(GRADIENT_SIN, target, pool)
    assert report["reproduced"] == "3 of 3"
    assert report["backends"] == {"eager": False, "refuses": True}
    assert pool.devices.count("cuda") == 1 and report["other_device"]["device"] == "cuda"
    assert report["other_device"]["mismatch"]


def test_triage_repeats_an_accepts_invalid_target_in_invalid_input_mode(monkeypatch):
    monkeypatch.setattr(triage_module, "LOCALIZATION", ("eager",))
    report = triage(RAISES_EAGERLY, mismatch_target("eager", path="", kind="accepts-invalid"), InlinePool())
    assert report["reproduced"] == "3 of 3"
    assert report["backends"] == {"eager": True}


def test_check_with_build_reads_the_verdict_after_program_output():
    result = check_with_build(PRINTS_A_DICT, mismatch_target("eager"), "")
    assert result["status"] == "ok" and not result["mismatch"]


GRAD_MODES = []


@register_backend
def notes_grad_mode(gm, example_inputs):
    GRAD_MODES.append(torch.is_grad_enabled())
    return gm


def test_triage_localizes_an_inference_target_without_grad(monkeypatch):
    monkeypatch.setitem(CONFIGS, "frozen", Config("frozen", backend="notes_grad_mode", inference=True))
    use_backend(monkeypatch, "notes_grad_mode")
    monkeypatch.setattr(triage_module, "LOCALIZATION", ("notes_grad_mode",))
    GRAD_MODES.clear()
    triage(GRADIENT_SIN, mismatch_target("frozen"), InlinePool())
    assert GRAD_MODES and not any(GRAD_MODES)
