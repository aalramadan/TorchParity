import json
import os
import signal
import threading
import time

import pytest
from test_reduce import SEGFAULTS, CrashingPool, InlinePool, use_backend

from torchparity import findings
from torchparity.findings import (
    NOT_REPEATED,
    PER_GROUP,
    SAME_GROUP,
    cluster_key,
    complete_reductions,
    finding_folders,
    group_findings,
    reduce_plan,
    reduce_run,
    triage_groups,
)

SIN = "import torch\n\ndef fn(a0):\n    v0 = a0.sin()\n    return (v0,)\n\ndef inputs(T):\n    return (T.randn(3),)\n"
COS = SIN.replace("sin", "cos")
RMSE = "RMSE against float64: compiled 0.5, eager 1e-07; largest compiled error 0.4 of the largest magnitude"


def mismatch(path: str, kind: str = "value", detail: str = RMSE, severity: str = "gross") -> dict:
    return {"path": path, "kind": kind, "severity": severity, "detail": detail, "dtype": "float32"}


def verdict(*found: tuple[str, dict]) -> dict:
    return {
        "status": "mismatch",
        "device": "cpu",
        "findings": [
            {"config": config, "kind": "mismatch", "severity": m["severity"], "mismatches": [m]} for config, m in found
        ],
    }


def add_finding(run, name: str, source: str, config: str = "sin_wrong"):
    folder = run / "findings" / name
    folder.mkdir(parents=True)
    (folder / "program.py").write_text(source)
    (folder / "verdict.json").write_text(json.dumps(verdict((config, mismatch("[0]['out'][0]")))))
    return folder


class SerialInlinePool(InlinePool):
    """Runs the checks of parallel reductions one at a time, as the separate worker processes of a run would.

    Checks in one process share the seed of torch and the caches of Dynamo.
    """

    lock = threading.Lock()

    def run(self, jobs, on_result):
        with self.lock:
            super().run(jobs, on_result)


def inline_pool(monkeypatch) -> None:
    monkeypatch.setattr(findings, "WorkerPool", lambda *args, **kwargs: SerialInlinePool())


def test_cluster_key_separates_differences_in_different_sections():
    out = verdict(("inductor", mismatch("[0]['out'][0]")))
    args = verdict(("inductor", mismatch("[0]['args'][1]")))
    assert cluster_key(out) != cluster_key(args)


def test_cluster_key_separates_python_values_of_different_types():
    ints = verdict(("eager", mismatch("[0][1]", "python", "eager 1, compiled 2")))
    floats = verdict(("eager", mismatch("[0][1]", "python", "eager 1.5, compiled 2.5")))
    assert cluster_key(ints) != cluster_key(floats)


def test_cluster_key_follows_the_difference_that_the_reducer_targets():
    precision = mismatch("[0]['out'][0]", severity="precision")
    nonfinite = mismatch("[0]['out'][0]", "nonfinite", "1 of 3 elements differ in NaN or infinity")
    key = cluster_key(verdict(("aot_eager", precision), ("inductor", nonfinite)))
    assert key is not None and key[:2] == ("inductor", "nonfinite")


def test_reduce_run_spends_the_group_budget_only_on_reproduced_findings(tmp_path, monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    add_finding(tmp_path, "a-flaky", COS)
    real = add_finding(tmp_path, "b-real", SIN)
    reduce_run(tmp_path, workers=1, per_group=1)
    assert json.loads((real / "reduced.json").read_text())["reproduced"]


def test_reduce_run_limit_counts_new_reductions(tmp_path, monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    for name in ("a", "b"):
        add_finding(tmp_path, name, SIN)
    assert [d["folder"] for d in reduce_run(tmp_path, workers=1, limit=1)] == ["a"]
    assert [d["folder"] for d in reduce_run(tmp_path, workers=1, limit=1)] == ["b"]


def test_reduce_run_writes_a_standalone_script_beside_each_reduced_program(tmp_path, monkeypatch, capsys):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    folder = add_finding(tmp_path, "a", SIN)
    reduce_run(tmp_path, workers=1)
    capsys.readouterr()
    with pytest.raises(SystemExit) as exit_info:
        exec(compile((folder / "repro.py").read_text(), "repro.py", "exec"), {"__name__": "__main__"})
    assert exit_info.value.code == 1
    printed = capsys.readouterr().out
    assert "uncompiled result[0]:" in printed and "largest difference: 1.0" in printed


def test_group_findings_merge_reductions_that_kept_different_incidental_statements(tmp_path):
    for name, extra in (("a", ""), ("b", "    v1 = a0 + 2\n")):
        folder = add_finding(tmp_path, name, SIN)
        reduced = SIN.replace("    return", extra + "    return")
        (folder / "reduced.py").write_text(reduced)
        record = {"reproduced": True, "config": "sin_wrong", "kind": "value"}
        (folder / "reduced.json").write_text(json.dumps(record))
    assert [g["count"] for g in group_findings(tmp_path)] == [2]


def test_group_findings_merge_compile_errors_with_the_same_message_whatever_fn_calls(tmp_path):
    error = "InternalTorchDynamoError: ValueError: Unknown format code 'f' for object of type 'str' (at lazy.py:706)"
    for name, source in (("a", SIN), ("b", COS)):
        folder = tmp_path / "errors" / name
        folder.mkdir(parents=True)
        (folder / "program.py").write_text(source)
        (folder / "reduced.py").write_text(source)
        failed = {
            "status": "error",
            "device": "cpu",
            "findings": [{"config": "eager", "kind": "error", "error": error}],
        }
        (folder / "verdict.json").write_text(json.dumps(failed))
        (folder / "reduced.json").write_text(json.dumps({"reproduced": True}))
    found = group_findings(tmp_path)
    assert [g["count"] for g in found] == [2]
    assert found[0]["stage"] == "Dynamo" and "Unknown format code" in found[0]["cause"]


def test_finding_folders_skip_a_damaged_verdict_and_name_it(tmp_path, capsys):
    add_finding(tmp_path, "a", SIN)
    damaged = add_finding(tmp_path, "b", SIN)
    (damaged / "verdict.json").write_text('{"status": "mism')
    assert [f.name for f in finding_folders(tmp_path)] == ["a"]
    assert str(damaged / "verdict.json") in capsys.readouterr().err


def test_a_folder_without_its_program_is_skipped_and_named(tmp_path, monkeypatch, capsys):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    add_finding(tmp_path, "a", SIN)
    emptied = add_finding(tmp_path, "b", SIN)
    (emptied / "program.py").unlink()
    assert [d["folder"] for d in reduce_run(tmp_path, workers=1)] == ["a"]
    assert f"skipped {emptied}: the folder holds no program.py" in capsys.readouterr().out


def test_a_reduction_whose_program_is_missing_leaves_the_groups_and_runs_again(tmp_path, monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    folder = add_finding(tmp_path, "a", SIN)
    reduce_run(tmp_path, workers=1)
    (folder / "reduced.py").unlink()
    assert group_findings(tmp_path) == [] and complete_reductions(tmp_path) == 0
    assert [d["folder"] for d in reduce_run(tmp_path, workers=1)] == ["a"] and (folder / "reduced.py").exists()


def test_reduce_run_reduces_a_saved_crash_and_groups_it_by_its_innermost_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(findings, "WorkerPool", lambda *args, **kwargs: CrashingPool())
    monkeypatch.setattr(findings, "crash_frames", lambda source, target: ["_ops.py:__call__", "wrappers.py:forward"])
    folder = tmp_path / "crashes" / "tensor-cpu-198"
    folder.mkdir(parents=True)
    (folder / "program.py").write_text(SEGFAULTS)
    crashed = {"status": "crash", "device": "cpu", "findings": [], "eager_error": "worker exit code -11"}
    (folder / "verdict.json").write_text(json.dumps(crashed))
    record = {"config": "aot_eager", "signal": "SIGSEGV", "exit": -11, "frames": ["_ops.py:__call__"], "runs": {}}
    (folder / "crash.json").write_text(json.dumps(record))
    assert [d["folder"] for d in reduce_run(tmp_path, workers=1)] == ["tensor-cpu-198"]
    assert "a1 * 2" not in (folder / "reduced.py").read_text()
    [group] = group_findings(tmp_path)
    assert group["kind"] == "crash:SIGSEGV" and group["folders"] == ["crashes/tensor-cpu-198"]
    assert group["cause"].startswith("_ops.py:__call__")


def test_group_findings_list_new_groups_first_and_name_bugs_found_before(tmp_path):
    format_spec = "import torch\n\ndef fn(x, n):\n    return (x + 1, format(n, 'b'))\n"
    for name, source, detail in (("a", format_spec, "uncompiled '1010', compiled '10'"), ("b", SIN, RMSE)):
        folder = add_finding(tmp_path, name, source)
        kind = "python" if "format" in source else "value"
        found = verdict(("eager", mismatch("[0]['out'][1]", kind, detail)))
        (folder / "verdict.json").write_text(json.dumps(found))
        (folder / "reduced.py").write_text(source)
        (folder / "reduced.json").write_text(json.dumps({"reproduced": True}))
    groups = group_findings(tmp_path)
    assert [g["bug"] for g in groups] == [None, "format-spec"]
    assert groups[1]["title"].startswith("format(value, spec)")


def test_a_bug_found_before_does_not_hide_another_finding_with_the_same_cause(tmp_path):
    template = "import torch\n\ndef fn(x, n):\n    return (x + 1, list({}))\n"
    for name, made in (("a", "format(n, 'b')"), ("b", "reversed(n)")):
        folder = add_finding(tmp_path, name, template.format(made))
        found = verdict(("eager", mismatch("[0]['out'][1]", "python", "uncompiled '1010', compiled '10'")))
        (folder / "verdict.json").write_text(json.dumps(found))
        (folder / "reduced.py").write_text(template.format(made))
        (folder / "reduced.json").write_text(json.dumps({"reproduced": True}))
    groups = group_findings(tmp_path)
    assert [(g["cause"], g["bug"], g["folders"]) for g in groups] == [
        ("list", None, ["findings/b"]),
        ("list", "format-spec", ["findings/a"]),
    ]


def test_reduce_run_keeps_a_finding_whose_first_check_fails_and_retries_it_once_in_the_next_run(tmp_path, monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    folder = add_finding(tmp_path, "flaky", COS)
    reduce_run(tmp_path, workers=1)
    first = json.loads((folder / "reduced.json").read_text())
    assert first["reason"] == NOT_REPEATED and first["retry"]
    reduce_run(tmp_path, workers=1)
    assert not json.loads((folder / "reduced.json").read_text())["retry"]
    assert reduce_plan(tmp_path, None, PER_GROUP) == ([], [])


def test_reduce_run_marks_findings_beyond_the_group_budget_and_all_reduces_them(tmp_path, monkeypatch, capsys):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    for name in ("a", "b", "c"):
        add_finding(tmp_path, name, SIN)
    assert len(reduce_run(tmp_path, workers=2)) == 2
    assert json.loads((tmp_path / "findings" / "c" / "reduced.json").read_text())["reason"] == SAME_GROUP
    out = capsys.readouterr().out
    assert "reducing 2 findings with 2 workers" in out
    assert "left 1 finding of the same groups unreduced (c); --all reduces them" in out
    assert [d["folder"] for d in reduce_run(tmp_path, workers=2, per_group=None)] == ["c"]


class SteppingClock:
    """A clock that moves one second each time it is read."""

    def __init__(self):
        self.now = 0.0

    def time(self):
        self.now += 1.0
        return self.now


def test_reduce_run_prints_a_progress_line_during_a_reduction(tmp_path, monkeypatch, capsys):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    monkeypatch.setattr(findings, "PROGRESS_SECONDS", 0.0)
    add_finding(tmp_path, "a", SIN)
    reduce_run(tmp_path, workers=1)
    assert any(
        line.startswith("reducing a: ") and line.endswith(" lines left")
        for line in capsys.readouterr().out.splitlines()
    )


def test_reduce_run_stops_at_its_time_limit_and_leaves_the_findings_it_did_not_start(tmp_path, monkeypatch, capsys):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    monkeypatch.setattr(findings, "time", SteppingClock())
    run = tmp_path / "a run"
    first, second = add_finding(run, "a", SIN), add_finding(run, "b", SIN)
    done = reduce_run(run, workers=1, per_group=None, minutes=0.1)
    record = json.loads((first / "reduced.json").read_text())
    assert [d["folder"] for d in done] == ["a"] and record["reproduced"] and record["stopped_at_limit"]
    assert (first / "reduced.py").exists() and not (second / "reduced.json").exists()
    out = capsys.readouterr().out
    assert f"stopped at the limit of 0.1 minutes; torchparity reduce '{run}' reduces the 1 finding left" in out


def test_reduce_run_counts_one_finding_and_one_worker_in_the_singular(tmp_path, monkeypatch, capsys):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    add_finding(tmp_path, "a", SIN)
    reduce_run(tmp_path, workers=1)
    assert "reducing 1 finding with 1 worker, " in capsys.readouterr().out


def test_ctrl_c_during_reduce_stops_the_reduction_in_progress_and_saves_nothing_for_it(tmp_path, monkeypatch, capsys):
    sent = []

    class InterruptingPool(SerialInlinePool):
        def run(self, jobs, on_result):
            def counted():
                for job in jobs:
                    sent.append(job["id"])
                    if len(sent) == 1:
                        os.kill(os.getpid(), signal.SIGINT)
                        time.sleep(0.5)
                    yield job

            super().run(counted(), on_result)

    use_backend(monkeypatch, "sin_wrong")
    monkeypatch.setattr(findings, "WorkerPool", lambda *args, **kwargs: InterruptingPool())
    folder = add_finding(tmp_path, "a", SIN)
    # A shell that starts pytest in the background, as a supervisor does, passes SIGINT on as ignored.
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            reduce_run(tmp_path, workers=1)
    finally:
        signal.signal(signal.SIGINT, previous)
    for thread in threading.enumerate():
        if thread is not threading.main_thread():
            thread.join(120)
    assert len(sent) <= 2 and not (folder / "reduced.json").exists()
    assert "stopping the reductions in progress\n" in capsys.readouterr().out


def add_timeout(run, name: str = "tensor-cpu-4"):
    folder = run / "crashes" / name
    folder.mkdir(parents=True)
    (folder / "program.py").write_text(SIN)
    verdict = {"status": "timeout", "family": "tensor", "seed": 4, "device": "cpu", "findings": [], "stage": "inductor"}
    (folder / "verdict.json").write_text(json.dumps(verdict))
    return folder


def test_reduce_names_the_timeouts_it_leaves_and_the_command_that_rechecks_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(findings, "WorkerPool", lambda *args, **kwargs: InlinePool())
    folder = add_timeout(tmp_path)
    reduce_run(tmp_path, workers=1)
    out = capsys.readouterr().out
    assert "1 timeout" in out and folder.name in out
    assert f"torchparity check {folder / 'program.py'} --device cpu --configs inductor --timeout" in out


def test_the_findings_of_a_tpu_are_checked_by_one_process_at_a_time(tmp_path, monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    pools = []
    monkeypatch.setattr(findings, "WorkerPool", lambda *args, **kwargs: pools.append(args[0]) or SerialInlinePool())
    for run, device in (("cpu", "cpu"), ("tpu", "tpu")):
        for name in ("a", "b"):
            folder = add_finding(tmp_path / run, name, SIN)
            saved = json.loads((folder / "verdict.json").read_text())
            (folder / "verdict.json").write_text(json.dumps({**saved, "device": device}))
    reduce_run(tmp_path / "cpu", workers=4)
    assert pools == [1, 1]
    reduce_run(tmp_path / "tpu", workers=4)
    assert pools == [1, 1, 1]
    triage_groups(tmp_path / "cpu", 4, {})
    triage_groups(tmp_path / "tpu", 4, {})
    assert pools == [1, 1, 1, 4, 1]


def test_checks_in_children_put_every_item_of_a_tpu_into_one_child(monkeypatch):
    chunks = []
    monkeypatch.setattr(
        findings, "check_in_child", lambda items, path="": chunks.append(len(items)) or ({}, [{} for _ in items])
    )
    findings.checks_in_children([{"device": "cpu"}] * 4, 2)
    findings.checks_in_children([{"device": "tpu"}] * 4, 2)
    assert chunks == [2, 2, 4]


def test_findings_with_different_drawn_options_share_the_reduction_budget_of_one_group(tmp_path):
    for i, option in enumerate(("use_dce=False", "cpp.simdlen=1", "dce=True")):
        add_finding(tmp_path, f"f{i}", SIN, f"inductor-options:{option}")
    chosen, skipped = reduce_plan(tmp_path, None, 2)
    assert [target.config for _, target in chosen] == [
        "inductor-options:use_dce=False",
        "inductor-options:cpp.simdlen=1",
    ]
    assert [folder.name for folder in skipped] == ["f2"]
