import itertools
import json

import torchparity.fuzz as fuzz
from torchparity.fuzz import campaign, campaign_jobs, family_devices

GROSS = {"config": "aot_eager", "kind": "mismatch", "severity": "gross", "mismatches": []}
PRECISION = {"config": "inductor", "kind": "mismatch", "severity": "precision", "mismatches": []}
COMPILE_ERROR = {"config": "inductor-cpp-wrapper", "kind": "error", "error": "RuntimeError: boom"}


def fake_pool(findings):
    class FakePool:
        seeds: list[int] = []

        def __init__(self, size, folder, timeout, recycle=200):
            pass

        def run(self, jobs, on_result, until=None):
            for job in jobs:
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
