import json
from dataclasses import replace

import pytest
import torch
from test_reduce import RAISES_EAGERLY, InlinePool, mismatch_target, use_backend
from torch._dynamo import register_backend

from torchparity import findings
from torchparity import triage as triage_module
from torchparity.compile_configs import CONFIGS, Config
from torchparity.findings import triage_groups, triage_line
from torchparity.inductor_bisect import cause
from torchparity.triage import (
    check_with_build,
    localization_configs,
    localized_config,
    needed_options,
    primary_target,
    triage,
)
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


def test_triage_localizes_a_compile_error_and_judges_the_job_of_the_other_device(monkeypatch, tmp_path):
    use_backend(monkeypatch, "refuses")
    monkeypatch.setattr(triage_module, "LOCALIZATION", ("eager", "refuses"))
    job = {"id": 0, "source": GRADIENT_SIN, "device": "cpu", "configs": ["refuses"]}
    target = primary_target(run_job(job, tmp_path / "current.py")["verdict"])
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


def test_localized_config_keeps_dynamic_shapes_and_leaves_inductor_options_to_inductor():
    base = Config("inductor-dynamic-options", dynamic=True, options=(("freezing", True),))
    assert localized_config(base, "eager") == Config("eager", backend="eager", dynamic=True)
    assert localized_config(base, "inductor").options == (("freezing", True),)


def test_triage_line_says_plainly_when_a_group_no_longer_repeats():
    report = {"reproduced": "0 of 3", "component": None, "builds": {"nightly": {"torch": "2.17", "mismatch": False}}}
    line = triage_line(report)
    assert line.startswith("the difference no longer repeats on this build: 0 of 3")
    assert line.endswith("nightly (2.17): does not show it")


def test_triage_groups_checks_a_group_triaged_before_only_on_the_new_build(tmp_path, monkeypatch):
    folder = tmp_path / "findings" / "a"
    folder.mkdir(parents=True)
    (folder / "reduced.py").write_text(GRADIENT_SIN)
    saved = {"reproduced": "3 of 3", "component": "Dynamo", "builds": {"old": {"torch": "2.16", "mismatch": True}}}
    (folder / "triage.json").write_text(json.dumps(saved))
    group = {"folders": ["findings/a"], "stage": "Dynamo", "kind": "value", "count": 1}
    checked = []
    monkeypatch.setattr(findings, "group_findings", lambda run: [group])
    monkeypatch.setattr(findings, "target_of", lambda folder, verdict: mismatch_target("eager"))
    monkeypatch.setattr(findings, "verdict_of", lambda folder: {})
    monkeypatch.setattr(findings, "WorkerPool", lambda *args, **kwargs: InlinePool())
    monkeypatch.setattr(findings, "triage", lambda *args, **kwargs: pytest.fail("the group was triaged again"))
    monkeypatch.setattr(
        findings, "check_with_build", lambda source, target, path: checked.append(path) or {"torch": "2.17"}
    )
    triage_groups(tmp_path, 1, {"old": "/old", "new": "/new"})
    assert checked == ["/new"]
    assert set(json.loads((folder / "triage.json").read_text())["builds"]) == {"old", "new"}


def test_triage_of_another_compiler_ends_at_that_compiler_in_place_of_inductor(monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    report = triage(GRADIENT_SIN, mismatch_target("sin_wrong"), InlinePool(), repeats=1, devices=("cpu",))
    assert list(report["backends"]) == ["eager", "aot_eager", "aot_eager_decomp_partition", "sin_wrong"]
    assert report["backends"]["sin_wrong"] and report["component"] == "sin_wrong"


def test_localization_keeps_inductor_for_its_variants_and_replaces_it_for_other_compilers():
    assert localization_configs("inductor-dynamic")[-1] == "inductor"
    assert localization_configs("openvino")[-1] == "openvino" and "inductor" not in localization_configs("openvino")
    assert localization_configs("onnxruntime")[-1] == "onnxruntime"


def test_triage_marks_the_other_device_not_applicable_where_the_configuration_cannot_run(monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    monkeypatch.setitem(CONFIGS, "cuda_wrong", Config("cuda_wrong", backend="sin_wrong", cuda_only=True))
    pool = InlinePool()
    report = triage(GRADIENT_SIN, replace(mismatch_target("cuda_wrong"), device="cuda"), pool)
    assert "cpu" not in pool.devices
    assert report["other_device"] == {"device": "cpu", "mismatch": None, "status": "not applicable"}


def test_triage_of_a_tpu_finding_runs_the_stages_and_the_other_device_on_the_cpu(monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    pool = InlinePool()
    report = triage(GRADIENT_SIN, replace(mismatch_target("sin_wrong"), device="tpu"), pool, repeats=1)
    assert pool.devices == ["tpu", "cpu", "cpu", "cpu", "tpu", "cpu"]
    assert report["component"] == "sin_wrong"
    assert report["other_device"] == {"device": "cpu", "mismatch": True, "status": "mismatch"}


def test_triage_frees_the_tpu_before_other_builds_check_a_finding_there(monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    events = []

    class NotingPool(InlinePool):
        def run(self, jobs, on_result):
            super().run(jobs, on_result)
            events.append("checked")

        def free_tpu(self):
            events.append("freed")

    monkeypatch.setattr(triage_module, "check_with_build", lambda source, target, path: events.append(path) or {})
    target = replace(mismatch_target("sin_wrong"), device="tpu")
    triage(GRADIENT_SIN, target, NotingPool(), {"old": "/old", "new": "/new"}, repeats=1)
    assert events == ["checked", "freed", "/old", "/new"]


def test_triage_bisects_a_finding_that_inductor_shows_first(monkeypatch):
    bisected = []

    def bisect(source, target, config, backend):
        bisected.append((target.config, config.options, backend))
        return cause("lowerings", 0, "sin")

    monkeypatch.setattr(triage_module, "bisect_in_child", bisect)
    options = (("pattern_matcher", False),)
    monkeypatch.setitem(CONFIGS, "sin_wrong", Config("sin_wrong", backend="inductor", options=options))
    target = mismatch_target("sin_wrong")
    clean = dict.fromkeys(("eager", "aot_eager", "aot_eager_decomp_partition"), False)
    assert triage_module.bisect_finding(GRADIENT_SIN, target, {**clean, "inductor": True}) == cause(
        "lowerings", 0, "sin"
    )
    assert triage_module.bisect_finding(GRADIENT_SIN, target, {**clean, "eager": True, "inductor": True}) is None
    assert triage_module.bisect_finding(GRADIENT_SIN, target, {**clean, "openvino": True}) is None
    assert bisected == [("sin_wrong", options, "inductor")]


def test_triage_line_names_the_cause_inside_inductor():
    report = {"reproduced": "3 of 3", "component": "Inductor", "builds": {}}
    named = cause("lowerings", 1, "sin", "emulate_precision_casts=True")
    assert triage_line({**report, "inductor_cause": named}) == (
        "repeats 3 of 3, first shown by Inductor; caused in Inductor by the lowering of sin (number 1 of lowerings), "
        "and the option emulate_precision_casts=True removes the difference"
    )
    assert triage_line({**report, "inductor_cause": None}) == "repeats 3 of 3, first shown by Inductor"


def test_triage_groups_bisects_a_group_whose_saved_triage_lacks_the_cause(tmp_path, monkeypatch):
    folder = tmp_path / "findings" / "a"
    folder.mkdir(parents=True)
    (folder / "reduced.py").write_text(GRADIENT_SIN)
    saved = {"reproduced": "3 of 3", "component": "Inductor", "builds": {}, "backends": {"inductor": True}}
    (folder / "triage.json").write_text(json.dumps(saved))
    group = {"folders": ["findings/a"], "stage": "Inductor", "kind": "value", "count": 1}
    bisected = []
    monkeypatch.setattr(findings, "group_findings", lambda run: [group])
    monkeypatch.setattr(findings, "target_of", lambda folder, verdict: mismatch_target("inductor"))
    monkeypatch.setattr(findings, "verdict_of", lambda folder: {})
    monkeypatch.setattr(findings, "WorkerPool", lambda *args, **kwargs: InlinePool())
    monkeypatch.setattr(
        findings, "bisect_finding", lambda *args: bisected.append(args[2]) or cause("lowerings", 0, "sin")
    )
    for _ in range(2):
        triage_groups(tmp_path, 1, {})
    assert bisected == [{"inductor": True}]
    assert json.loads((folder / "triage.json").read_text())["inductor_cause"]["text"] == "sin"


DRAWN = (("cpp.simdlen", 1), ("pick_loop_orders", False), ("use_dce", False))


@pytest.mark.parametrize("needed", [(), DRAWN[1:], DRAWN[:1], DRAWN], ids=len)
def test_triage_keeps_only_the_drawn_options_that_the_difference_needs(monkeypatch, needed):
    mismatch = {"path": "[0]['out'][0]", "kind": "value", "severity": "gross", "detail": "differs", "dtype": "float32"}
    flagged = {"config": "drawn", "kind": "mismatch", "severity": "gross", "mismatches": [mismatch]}

    def check(items):
        shows = {name for name, _ in needed} <= {name for name, _ in items[0]["config"]["options"]}
        return {}, [{"status": "ok", "verdict": {"status": "mismatch" if shows else "ok", "findings": [flagged]}}]

    monkeypatch.setattr(triage_module, "check_in_child", check)
    assert needed_options(GRADIENT_SIN, mismatch_target("drawn"), Config("drawn", options=DRAWN)) == needed


def test_triage_line_names_the_drawn_options_that_the_difference_needs():
    report = {"reproduced": "3 of 3", "component": "Inductor", "builds": {}}
    assert triage_line({**report, "options_needed": ["use_dce=False", "cpp.simdlen=1"]}).endswith(
        "first shown by Inductor; the difference needs the options use_dce=False, cpp.simdlen=1"
    )
    assert triage_line({**report, "options_needed": []}).endswith(
        "; Inductor shows the difference without the drawn options too"
    )
