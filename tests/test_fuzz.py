import itertools
import json
import os
from collections import deque

import pytest

import torchparity.fuzz as fuzz
from torchparity.found_bugs import FOUND_BUGS, TEMPLATES_VARIABLE
from torchparity.fuzz import campaign, campaign_jobs, family_devices, seeds_to_recheck
from torchparity.preflight import UNAVAILABLE_VARIABLE, PreflightFailed
from torchparity.run_folder import RunBusy, lock_run, read_json
from torchparity.run_folder import read_results as read_results_of

GROSS = {"config": "aot_eager", "kind": "mismatch", "severity": "gross", "mismatches": []}
PRECISION = {"config": "inductor", "kind": "mismatch", "severity": "precision", "mismatches": []}
COMPILE_ERROR = {"config": "inductor-cpp-wrapper", "kind": "error", "error": "RuntimeError: boom"}


BUILD = {"torch": "2.15.0", "git": "abc", "path": "/torch", "python": "3.14.0"}


@pytest.fixture(autouse=True)
def known_build(monkeypatch):
    monkeypatch.setattr(fuzz, "build_of", lambda python_path="": BUILD)
    monkeypatch.setattr(fuzz, "probe_states", lambda bugs, python_path="", workers=2: (BUILD, {}))
    monkeypatch.setattr(fuzz, "failed_pairs", lambda keys: {})


def fake_pool(findings, interrupt_after=None):
    class FakePool:
        seeds: list[int] = []
        pending: deque = deque()

        def __init__(self, size, folder, timeout, recycle=200, ahead=1):
            pass

        def run(self, jobs, on_result, until=None):
            for job in jobs:
                if interrupt_after is not None and len(FakePool.seeds) == interrupt_after:
                    raise KeyboardInterrupt
                FakePool.seeds.append(job["seed"])
                verdict = {"status": "mismatch", "device": job["device"], "findings": findings, "eager_error": None}
                on_result({**job, "source": "", "verdict": verdict, "seconds": 0.1})

        def close(self):
            pass

    return FakePool


def records(out):
    return [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]


def test_record_severity_is_gross_when_any_finding_is_gross(tmp_path, monkeypatch):
    monkeypatch.setattr(fuzz, "WorkerPool", fake_pool([GROSS, PRECISION]))
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=1)
    assert records(tmp_path)[0]["severity"] == "gross"


def test_record_configs_leave_out_configurations_that_failed_to_compile(tmp_path, monkeypatch):
    monkeypatch.setattr(fuzz, "WorkerPool", fake_pool([PRECISION, COMPILE_ERROR]))
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=1)
    assert records(tmp_path)[0]["configs"] == ["inductor"]
    assert records(tmp_path)[0]["severity"] == "precision"


def test_second_campaign_in_a_folder_continues_after_its_highest_seed(tmp_path, monkeypatch, capsys):
    pool = fake_pool([PRECISION])
    monkeypatch.setattr(fuzz, "WorkerPool", pool)
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=3)
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=2)
    assert "at seed 3" in capsys.readouterr().out
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",), first_seed=10, max_jobs=1)
    assert pool.seeds == [0, 1, 2, 3, 4, 10]
    assert [r["seed"] for r in records(tmp_path)] == [0, 1, 2, 3, 4, 10]


def test_family_devices_keep_only_devices_that_the_family_and_the_request_share():
    assert family_devices("python", ("cpu", "cuda")) == ("cpu",)
    assert family_devices("python", ("cuda",)) == ()
    assert family_devices("tensor", ("cuda",)) == ("cuda",)
    assert family_devices("tensor", ("cpu", "cuda")) == ("cpu", "cuda")


def test_campaign_jobs_split_seeds_between_devices_by_the_cuda_share():
    devices = [j["device"] for j in itertools.islice(campaign_jobs("tensor", ("cpu", "cuda"), 0, 0.6, 1.0), 1000)]
    assert devices.count("cuda") == 600
    assert {j["device"] for j in itertools.islice(campaign_jobs("python", ("cpu",), 0, 0.6, 1.0), 20)} == {"cpu"}


def test_campaign_jobs_carry_the_requested_configurations():
    jobs = list(itertools.islice(campaign_jobs("tensor", ("cpu",), 0, 0.6, 1.0, ("openvino",)), 3))
    assert [j["configs"] for j in jobs] == [["openvino"]] * 3
    assert "configs" not in next(campaign_jobs("tensor", ("cpu",), 0, 0.6, 1.0))


def test_resumed_campaign_first_checks_the_seeds_that_a_stopped_run_left_without_a_result(tmp_path, monkeypatch):
    pool = fake_pool([PRECISION])
    monkeypatch.setattr(fuzz, "WorkerPool", pool)
    lines = [json.dumps({"family": "tensor", "seed": s, "device": "cpu", "status": "ok"}) for s in (0, 1, 3, 5)]
    (tmp_path / "results.jsonl").write_text("\n".join(lines) + "\n")
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=3)
    assert pool.seeds == [2, 4, 6]


def test_seeds_to_recheck_leave_out_the_seeds_that_a_jump_of_the_first_seed_skipped():
    records = [{"seed": s} for s in (0, 1, 2, 10, 12)]
    assert seeds_to_recheck(records, [0, 10], []) == ([11], [])
    assert seeds_to_recheck(records, [0, 10], [11]) == ([], [11])


def test_resumed_campaign_skips_a_cut_line_of_results_and_appends_on_a_fresh_line(tmp_path, monkeypatch, capsys):
    pool = fake_pool([PRECISION])
    monkeypatch.setattr(fuzz, "WorkerPool", pool)
    whole = json.dumps({"family": "tensor", "seed": 0, "device": "cpu", "status": "ok"})
    (tmp_path / "results.jsonl").write_text(whole + '\n{"family": "tensor", "se')
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=1)
    assert "line 2" in capsys.readouterr().err
    assert pool.seeds == [1]
    assert json.loads((tmp_path / "results.jsonl").read_text().splitlines()[-1])["seed"] == 1


def test_campaign_refuses_a_folder_that_another_command_writes_to(tmp_path, monkeypatch):
    monkeypatch.setattr(fuzz, "WorkerPool", fake_pool([PRECISION]))
    held = lock_run(tmp_path, "fuzz")
    with pytest.raises(RunBusy):
        campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=1)
    held.close()
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=1)


def test_interrupted_campaign_prints_its_totals_and_passes_the_interruption_on(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fuzz, "WorkerPool", fake_pool([PRECISION], interrupt_after=2))
    with pytest.raises(KeyboardInterrupt):
        campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=5)
    assert "interrupted after 2 programs: mismatch 2" in capsys.readouterr().out
    assert len(records(tmp_path)) == 2


def test_campaign_records_the_pytorch_build_and_ends_with_the_next_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fuzz, "WorkerPool", fake_pool([GROSS]))
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=2)
    record = read_json(tmp_path / "run.json")
    assert record is not None and record["build"] == BUILD and record["campaigns"][0]["first_seed"] == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert "findings/" in last and f"torchparity reduce {tmp_path}" in last


def test_campaign_switches_on_only_the_templates_of_bugs_that_the_build_no_longer_has(tmp_path, monkeypatch):
    seen = {}

    def fake_probes(bugs, python_path="", workers=2):
        seen["probed"] = seen.get("probed", 0) + 1
        return BUILD, {bug.id: "gone" if bug.id == "float-mod-discard" else "present" for bug in bugs}

    class EnvironmentPool(fake_pool([PRECISION])):
        def run(self, jobs, on_result, until=None):
            seen["templates"] = os.environ.get(TEMPLATES_VARIABLE)
            super().run(jobs, on_result, until)

    monkeypatch.setattr(fuzz, "probe_states", fake_probes)
    monkeypatch.setattr(fuzz, "WorkerPool", EnvironmentPool)
    campaign("python", tmp_path, 1, 1.0, ("cpu",), max_jobs=1)
    assert seen["templates"] == "float-mod-discard"
    campaign("python", tmp_path, 1, 1.0, ("cpu",), max_jobs=1)
    assert seen["probed"] == 1
    campaign("python", tmp_path, 1, 1.0, ("cpu",), max_jobs=1, all_templates=True)
    assert set(seen["templates"].split(",")) == {b.id for b in FOUND_BUGS if b.family == "python"}
    assert TEMPLATES_VARIABLE not in os.environ


def test_a_check_that_the_machine_failed_is_recorded_and_saves_no_finding(tmp_path, monkeypatch):
    pool = fake_pool([])

    class KilledPool(pool):
        def run(self, jobs, on_result, until=None):
            for job in jobs:
                verdict = {
                    "status": "environment",
                    "device": job["device"],
                    "findings": [],
                    "eager_error": "the machine killed the check process twice",
                }
                on_result({**job, "source": "", "verdict": verdict, "seconds": 0.1})

    monkeypatch.setattr(fuzz, "WorkerPool", KilledPool)
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=1)
    assert records(tmp_path)[0]["status"] == "environment" and not (tmp_path / "crashes").exists()


def test_seeds_to_recheck_include_the_seeds_that_the_machine_failed():
    records = [{"seed": 0, "status": "ok"}, {"seed": 1, "status": "environment"}, {"seed": 2, "status": "ok"}]
    assert seeds_to_recheck(records, [0], []) == ([1], [])
    assert seeds_to_recheck(records, [0], [1]) == ([], [1])


def test_campaign_stops_before_any_check_when_the_machine_cannot_compile_a_required_configuration(
    tmp_path, monkeypatch
):
    pool = fake_pool([PRECISION])
    pool.seeds = []
    monkeypatch.setattr(fuzz, "WorkerPool", pool)
    monkeypatch.setattr(fuzz, "failed_pairs", lambda keys: {k: "fatal error: Python.h: No such file" for k in keys})
    with pytest.raises(PreflightFailed, match="inductor cannot compile on cpu; this machine lacks .*Python.h"):
        campaign("python", tmp_path, 1, 1.0, ("cpu",), max_jobs=3)
    assert pool.seeds == [] and not (tmp_path / "results.jsonl").exists()


def test_campaign_leaves_out_the_optional_configurations_that_fail_the_preflight(tmp_path, monkeypatch, capsys):
    seen = {}

    class EnvironmentPool(fake_pool([PRECISION])):
        def run(self, jobs, on_result, until=None):
            seen["unavailable"] = os.environ.get(UNAVAILABLE_VARIABLE)
            super().run(jobs, on_result, until)

    asked = []

    def failing(keys):
        asked.extend(keys)
        return {"cuda:inductor-cpp-wrapper": "OSError: CUDA_HOME environment variable is not set"}

    monkeypatch.setattr(fuzz, "WorkerPool", EnvironmentPool)
    monkeypatch.setattr(fuzz, "failed_pairs", failing)
    campaign("tensor", tmp_path, 1, 1.0, ("cpu", "cuda"), max_jobs=1)
    assert set(asked) == {
        "cpu:inductor",
        "cuda:inductor",
        "cpu:inductor-cpp-wrapper",
        "cuda:inductor-cpp-wrapper",
        "cuda:inductor-max-autotune",
    }
    assert seen["unavailable"] == "cuda:inductor-cpp-wrapper"
    assert "left out inductor-cpp-wrapper on cuda" in capsys.readouterr().out
    assert UNAVAILABLE_VARIABLE not in os.environ


def test_campaign_checks_only_the_requested_configurations_and_caches_the_passed_ones(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(fuzz, "WorkerPool", fake_pool([PRECISION]))
    monkeypatch.setattr(fuzz, "failed_pairs", lambda keys: asked.append(list(keys)) or {})
    for cpath in ("", "", "/elsewhere"):
        monkeypatch.setenv("CPATH", cpath)
        campaign("tensor", tmp_path, 1, 1.0, ("cpu", "cuda"), max_jobs=1, configs=("openvino", "aot_eager"))
    assert [keys for keys in asked if keys] == [["cpu:openvino"], ["cpu:openvino"]]


def test_campaign_gives_its_timeout_to_the_pool_and_to_each_job(tmp_path, monkeypatch):
    seen = []

    class TimedPool(fake_pool([PRECISION])):
        def __init__(self, size, folder, timeout, recycle=200, ahead=1):
            seen.append(timeout)

        def run(self, jobs, on_result, until=None):
            seen.extend(job["timeout"] for job in jobs)

    monkeypatch.setattr(fuzz, "WorkerPool", TimedPool)
    campaign("python", tmp_path, 1, 1.0, ("cpu",), max_jobs=2, timeout=30.0)
    campaign("python", tmp_path / "default", 1, 1.0, ("cpu",), max_jobs=1)
    assert seen == [30.0, 30.0, 30.0, fuzz.FAMILY_TIMEOUT["python"], fuzz.FAMILY_TIMEOUT["python"]]


def test_a_campaign_on_a_tpu_takes_one_worker_and_says_why(tmp_path, monkeypatch, capsys):
    sizes = []

    class SizedPool(fake_pool([PRECISION])):
        def __init__(self, size, folder, timeout, recycle=200, ahead=1):
            sizes.append(size)

    monkeypatch.setattr(fuzz, "WorkerPool", SizedPool)
    campaign("tensor", tmp_path / "cpu", 4, 1.0, ("cpu",), max_jobs=1)
    assert "one worker" not in capsys.readouterr().out
    campaign("tensor", tmp_path / "tpu", 4, 1.0, ("tpu",), max_jobs=1)
    assert sizes == [4, 1]
    assert "with one worker, since a TPU serves one process at a time" in capsys.readouterr().out


def test_only_a_campaign_on_two_devices_takes_jobs_ahead_for_each_device(tmp_path, monkeypatch):
    taken = []

    class NotingPool(fake_pool([PRECISION])):
        def __init__(self, size, folder, timeout, recycle=200, ahead=1):
            taken.append(ahead)

    monkeypatch.setattr(fuzz, "WorkerPool", NotingPool)
    campaign("tensor", tmp_path / "cpu", 1, 1.0, ("cpu",), max_jobs=1)
    campaign("tensor", tmp_path / "both", 1, 1.0, ("cpu", "cuda"), max_jobs=1)
    assert taken == [1, fuzz.JOBS_AHEAD]


def test_campaign_jobs_run_only_on_devices_where_a_requested_configuration_applies():
    jobs = list(itertools.islice(campaign_jobs("tensor", ("cpu", "cuda"), 0, 0.6, 600.0, ("openvino",)), 20))
    assert {job["device"] for job in jobs} == {"cpu"}


def stopped_run(out):
    lines = [json.dumps({"family": "tensor", "seed": s, "device": "cpu", "status": "ok"}) for s in (0, 5)]
    (out / "results.jsonl").write_text("\n".join(lines) + "\n")


def test_a_campaign_stopped_after_one_recheck_keeps_the_seeds_it_never_sent_for_the_next_run(tmp_path, monkeypatch):
    class LookaheadPool(fake_pool([PRECISION])):
        def run(self, jobs, on_result, until=None):
            taken = [next(jobs) for _ in range(3)]
            self.pending = deque(taken[1:])
            super().run(iter(taken[:1]), on_result, until)

    stopped_run(tmp_path)
    monkeypatch.setattr(fuzz, "WorkerPool", LookaheadPool)
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",))
    record = read_json(tmp_path / "run.json")
    assert record is not None and record["rechecked"] == []
    assert seeds_to_recheck(read_results_of(tmp_path), [0, 6], record["rechecked"]) == ([2, 3, 4], [])


def test_a_recheck_seed_sent_to_a_worker_without_a_result_counts_as_checked_again(tmp_path, monkeypatch):
    class InterruptedPool(fake_pool([PRECISION])):
        def run(self, jobs, on_result, until=None):
            next(jobs)
            self.pending = deque()
            raise KeyboardInterrupt

    stopped_run(tmp_path)
    monkeypatch.setattr(fuzz, "WorkerPool", InterruptedPool)
    with pytest.raises(KeyboardInterrupt):
        campaign("tensor", tmp_path, 1, 1.0, ("cpu",))
    record = read_json(tmp_path / "run.json")
    assert record is not None and record["rechecked"] == [1]


def test_a_campaign_continues_a_folder_that_check_out_also_wrote_to(tmp_path, monkeypatch):
    pool = fake_pool([PRECISION])
    pool.seeds = []
    monkeypatch.setattr(fuzz, "WorkerPool", pool)
    lines = [
        {"family": "tensor", "seed": 0, "device": "cpu", "status": "ok"},
        {"family": "check", "seed": "program-1a2b3c4d", "device": "cpu", "status": "mismatch"},
        {"family": "tensor", "seed": 2, "device": "cpu", "status": "ok"},
    ]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    campaign("tensor", tmp_path, 1, 1.0, ("cpu",), max_jobs=2)
    assert pool.seeds == [1, 3]


def test_seeds_to_recheck_include_the_seeds_in_flight_below_the_first_saved_seed():
    records = [{"seed": 3}, {"seed": 4}]
    assert seeds_to_recheck(records, [0], []) == ([0, 1, 2], [])
    assert seeds_to_recheck(records, [], []) == ([], [])


def test_campaign_counts_one_bug_and_one_seed_in_the_singular(tmp_path, monkeypatch, capsys):
    bug = next(b for b in FOUND_BUGS if b.family == "python")
    monkeypatch.setattr(fuzz, "FOUND_BUGS", [bug])
    monkeypatch.setattr(fuzz, "probe_states", lambda bugs, python_path="", workers=2: (BUILD, {bug.id: "present"}))
    monkeypatch.setattr(fuzz, "WorkerPool", fake_pool([PRECISION]))
    lines = [json.dumps({"family": "python", "seed": s, "device": "cpu", "status": "ok"}) for s in (0, 2)]
    (tmp_path / "results.jsonl").write_text("\n".join(lines) + "\n")
    campaign("python", tmp_path, 1, 1.0, ("cpu",), max_jobs=1)
    out = capsys.readouterr().out
    assert "probing 1 bug found before" in out and "left out the templates of 1 bug that" in out
    assert "checking again 1 seed that a stopped run left without a result" in out


def test_a_run_with_only_timeouts_ends_with_the_command_that_rechecks_one_and_not_with_reduce(tmp_path):
    folder = tmp_path / "crashes" / "tensor-cpu-4"
    folder.mkdir(parents=True)
    (folder / "program.py").write_text("")
    verdict = {"status": "timeout", "family": "tensor", "device": "cpu", "findings": [], "stage": "uncompiled"}
    (folder / "verdict.json").write_text(json.dumps(verdict))
    line = fuzz.closing_line(tmp_path)
    assert "torchparity reduce" not in line
    assert f"torchparity check {folder / 'program.py'} --device cpu --timeout" in line


def test_the_recheck_of_a_timeout_under_drawn_options_names_them(tmp_path):
    name = "inductor-options:cpp.simdlen=1+use_dce=False"
    (tmp_path / "verdict.json").write_text(json.dumps({"device": "cpu", "stage": name}))
    assert f" --configs {name} " in fuzz.recheck_command(tmp_path)
