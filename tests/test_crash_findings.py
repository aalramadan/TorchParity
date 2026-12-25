import pytest
from test_reduce import SEGFAULTS

from torchparity import crash_findings
from torchparity.crash_findings import crash_configs, crash_record, crash_target, localize_crash
from torchparity.finding_causes import cause_key
from torchparity.findings import PER_GROUP, reduce_plan
from torchparity.run_folder import write_json


def test_localize_crash_names_the_first_configuration_that_dies_with_its_signal_and_frames(monkeypatch):
    monkeypatch.setattr(crash_findings, "CRASH_CONFIGS", ("eager", "aot_eager"))
    record = localize_crash(SEGFAULTS, "cpu")
    assert record["runs"]["uncompiled"]["status"] == "ok"
    assert record["config"] == "eager" and record["signal"] == "SIGSEGV"
    assert record["frames"] and record["runs"]["aot_eager"]["status"] == "crash"
    target = crash_target(record, "cpu")
    assert target is not None and (target.config, target.kind) == ("eager", "crash:SIGSEGV")


def test_crash_of_the_uncompiled_run_is_reduced_under_the_eager_backend():
    record = {"config": "uncompiled", "signal": "SIGABRT", "exit": -6, "frames": []}
    target = crash_target(record, "cpu")
    assert target is not None and (target.config, target.kind) == ("eager", "crash:SIGABRT")


def test_a_crash_counts_only_when_a_fresh_child_dies_with_the_same_signal(monkeypatch):
    abort = {"status": "crash", "signal": "SIGABRT", "exit": -6, "frames": ["a.py:f"]}
    monkeypatch.setattr(crash_findings, "CRASH_CONFIGS", ("eager",))
    monkeypatch.setattr(crash_findings, "check_in_child", lambda items: ({"torch": "x"}, [{"status": "ok"}, abort]))
    assert localize_crash("", "cpu", expected_exit=-11)["config"] is None
    assert localize_crash("", "cpu", expected_exit=-6)["config"] == "eager"


@pytest.mark.parametrize(("stage", "tensors"), [("torchtpu", "tpu"), ("torchax", "cpu")])
def test_the_uncompiled_run_of_a_crash_on_a_tpu_keeps_the_device_of_its_tensors(monkeypatch, stage, tensors):
    given = []

    def recorded(items):
        given.extend((item["config"], item["device"]) for item in items)
        return {}, [{"status": "ok"} for _ in items]

    monkeypatch.setattr(crash_findings, "check_in_child", recorded)
    localize_crash("", "tpu", stage=stage)
    assert given[0] == (None, tensors) and (stage, "tpu") in given


def test_a_worker_killed_by_sigkill_is_no_crash_finding(tmp_path):
    folder = tmp_path / "crashes" / "tensor-cpu-5"
    folder.mkdir(parents=True)
    (folder / "program.py").write_text("")
    record = crash_record(folder, "cpu", "worker exit code -9")
    assert record["killed"] and crash_target(record, "cpu") is None


def fpe_under(config):
    def check(items):
        fpe = {"status": "crash", "signal": "SIGFPE", "exit": -8, "frames": ["a.py:f"]}
        return {"torch": "x"}, [fpe if item["config"] == config else {"status": "ok"} for item in items]

    return check


def test_a_crash_under_a_configuration_outside_the_crash_list_is_localized_under_it(tmp_path, monkeypatch):
    folder = tmp_path / "crashes" / "tensor-cpu-5"
    folder.mkdir(parents=True)
    (folder / "program.py").write_text("")
    verdict = {
        "status": "crash",
        "device": "cpu",
        "findings": [],
        "eager_error": "worker exit code -8",
        "stage": "iree",
    }
    write_json(folder / "verdict.json", verdict)
    # A crash.json saved before the stage of the crash was rerun lacks the run of that configuration.
    write_json(folder / "crash.json", {"runs": {"uncompiled": {"status": "ok"}}, "config": None})
    monkeypatch.setattr(crash_findings, "check_in_child", fpe_under("iree"))
    chosen, _ = reduce_plan(tmp_path, None, PER_GROUP)
    assert [(f, t.config, t.kind) for f, t in chosen] == [(folder, "iree", "crash:SIGFPE")]


def test_a_crash_of_the_uncompiled_run_groups_under_the_stage_uncompiled():
    record = {"config": "uncompiled", "signal": "SIGSEGV", "exit": -11, "frames": ["a.py:f"]}
    target = crash_target(record, "cpu")
    assert cause_key({"status": "crash"}, target, record, "")[0] == "uncompiled"


def test_a_crash_under_drawn_options_is_rerun_under_the_same_options():
    name = "inductor-options:use_dce=False"
    assert crash_configs("cpu", name)[-1] == name
    assert "float64" not in crash_configs("cpu", "float64")
