import multiprocessing
from collections import Counter

import pytest

import torchparity.worker_pool as pool_module
from torchparity.fuzz import JOBS_AHEAD, campaign_jobs
from torchparity.worker_pool import WorkerPool

starts: Counter = Counter()


class _Answers:
    """A connection to a worker that answers each job at once."""

    def __init__(self):
        self.receiver, self.sender = multiprocessing.Pipe(duplex=False)
        self.fileno, self.poll, self.recv = self.receiver.fileno, self.receiver.poll, self.receiver.recv

    def send(self, job):
        self.sender.send({**job, "verdict": {"status": "ok"}})


class _Running:
    def is_alive(self):
        return True


class _InstantWorker(pool_module._Worker):
    process = _Running()

    def start(self):
        starts[self.role] += 1
        self.conn, self.job, self.done = _Answers(), None, 0

    def stop(self):
        self.conn = None

    def retire(self):
        self.stop()


@pytest.fixture
def pool(tmp_path, monkeypatch):
    monkeypatch.setattr(pool_module, "_Worker", _InstantWorker)
    starts.clear()
    pool = WorkerPool(4, tmp_path, timeout=60, recycle=10**6, ahead=JOBS_AHEAD)
    yield pool
    pool.close()


def mixed_jobs(count, cuda_share=0.6):
    jobs = campaign_jobs("tensor", ("cpu", "cuda"), 0, cuda_share, 60.0)
    return [next(jobs) for _ in range(count)]


def test_a_worker_rarely_restarts_for_the_other_device_in_a_mixed_run(pool):
    results = []
    pool.run(iter(mixed_jobs(2000)), results.append)
    assert sorted(r["seed"] for r in results) == list(range(2000))
    # Four starts of the pool and two for the GPU leave at most eight switches among 2,000 programs.
    assert starts.total() <= 14, starts


def test_the_workers_start_with_the_devices_of_the_waiting_jobs_in_proportion(pool):
    seen = []
    pool.run(iter(mixed_jobs(64)), lambda result: seen.append(sorted(w.role for w in pool.workers)))
    assert seen[0] == ["cpu", "cpu", "cuda", "cuda"]


@pytest.mark.parametrize(("devices", "restarts"), [(["cuda"], 1), (["cuda"] * 9, 4), (["cpu"] * 9, 0)])
def test_only_as_many_workers_change_their_device_as_the_jobs_need(pool, devices, restarts):
    jobs = [{"id": i, "device": device} for i, device in enumerate(devices)]
    pool.run(iter(jobs), lambda result: None)
    assert starts.total() == 4 + restarts
    pool.run(iter(jobs), lambda result: None)
    assert starts.total() == 4 + restarts


def test_a_search_that_ends_at_its_first_hit_runs_only_the_jobs_already_sent(pool):
    seen = []

    def until_hit():
        for i in range(40):
            if 9 in seen:
                return
            yield {"id": i, "device": "cpu"}

    pool.ahead = 1
    pool.run(until_hit(), lambda result: seen.append(result["id"]))
    assert max(seen) < 9 + 2 * len(pool.workers)
