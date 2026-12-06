from test_reduce import SEGFAULTS

from torchparity import crash_findings
from torchparity.crash_findings import crash_record, crash_target, localize_crash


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


def test_a_worker_killed_by_sigkill_is_no_crash_finding(tmp_path):
    folder = tmp_path / "crashes" / "tensor-cpu-5"
    folder.mkdir(parents=True)
    (folder / "program.py").write_text("")
    record = crash_record(folder, "cpu", "worker exit code -9")
    assert record["killed"] and crash_target(record, "cpu") is None
