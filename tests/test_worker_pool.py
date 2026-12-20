import time

import pytest
import torch

import torchparity.worker_pool as pool_module
from torchparity.worker_pool import WorkerPool

OK = "import torch\n\ndef fn(x):\n    return x + 1\n\ndef inputs(T):\n    return T.randn(3)\n"
CRASH = "import os\nimport torch\n\ndef fn(x):\n    return x + 1\n\ndef inputs(T):\n    os._exit(3)\n"
HANG = "import time\nimport torch\n\ndef fn(x):\n    return x + 1\n\ndef inputs(T):\n    time.sleep(60)\n"


def run(pool, sources, timeout=120):
    results = {}
    jobs = [
        {"id": i, "source": s, "device": "cpu", "configs": ["eager"], "timeout": timeout} for i, s in enumerate(sources)
    ]
    pool.run(iter(jobs), lambda r: results.__setitem__(r["id"], r))
    return [results[i]["verdict"]["status"] for i in range(len(sources))]


def test_pool_reports_crashes_and_timeouts_and_keeps_working(tmp_path):
    pool = WorkerPool(2, tmp_path, timeout=120)
    try:
        assert run(pool, [OK, CRASH]) == ["ok", "crash"]
        assert run(pool, [HANG], timeout=5) == ["timeout"]
        assert run(pool, [OK]) == ["ok"]
    finally:
        pool.close()


def test_crash_result_keeps_the_program_source(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120)
    results = []
    try:
        pool.run(iter([{"id": 0, "source": CRASH, "device": "cpu", "configs": ["eager"]}]), results.append)
    finally:
        pool.close()
    assert results[0]["source"] == CRASH


SLOW = """import time
import torch

def fn(x):
    return x + 2

def inputs(T):
    time.sleep(1)
    return T.randn(3)
"""
CUDA_ASSERT = """import torch

def fn(x):
    return x + 1

def inputs(T):
    return T.randn(3)

def scenario(f, T):
    x = T.randn(3)
    out = f(x)
    if hasattr(f, "_torchdynamo_orig_callable"):
        x[torch.tensor([10], device=x.device)]
        torch.cuda.synchronize()
    return [T.snap(out)]
"""


def test_result_of_a_worker_that_exits_after_sending_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHPARITY_MAX_RESIDENT_MB", "0")
    pool = WorkerPool(2, tmp_path, timeout=120)
    results = []

    def on_result(result):
        if not results:
            other = pool.workers[1].process
            deadline = time.time() + 60
            while other.is_alive() and time.time() < deadline:
                time.sleep(0.1)
        results.append(result)

    jobs = [
        {"id": i, "source": s, "device": "cpu", "configs": ["eager"], "repeat_eager": False}
        for i, s in enumerate([OK, SLOW])
    ]
    try:
        pool.run(iter(jobs), on_result)
    finally:
        pool.close()
    assert sorted((r["id"], r["verdict"]["status"]) for r in results) == [(0, "ok"), (1, "ok")]


def test_workers_recycled_by_count_or_killed_leave_no_temporary_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path / "system-tmp"))
    (tmp_path / "system-tmp").mkdir()
    pool = WorkerPool(1, tmp_path / "pool", timeout=120, recycle=1)
    try:
        assert run(pool, [OK, OK]) == ["ok", "ok"]
        assert run(pool, [HANG], timeout=5) == ["timeout"]
    finally:
        pool.close()
    assert list(tmp_path.rglob("torchparity-*")) == []


def test_running_jobs_stop_soon_after_the_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(pool_module, "DEADLINE_GRACE", 2.0)
    pool = WorkerPool(1, tmp_path, timeout=30)
    results = []
    started = time.time()
    try:
        pool.run(iter([{"id": 0, "source": HANG, "device": "cpu", "configs": ["eager"]}]), results.append, started + 1)
    finally:
        pool.close()
    assert results == []
    assert time.time() - started < 25


def test_crash_verdict_names_the_family_and_seed_of_the_job(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120)
    results = []
    job = {"id": 0, "family": "tensor", "seed": 7, "source": CRASH, "device": "cpu", "configs": ["eager"]}
    try:
        pool.run(iter([job]), results.append)
    finally:
        pool.close()
    verdict = results[0]["verdict"]
    assert (verdict["status"], verdict["family"], verdict["seed"], verdict["device"]) == ("crash", "tensor", 7, "cpu")


def test_worker_writes_the_running_program_where_the_pool_reads_it(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120)
    try:
        assert run(pool, [CRASH]) == ["crash"]
        assert pool.workers[0].current.read_text() == CRASH
    finally:
        pool.close()


def test_job_sent_to_a_dead_idle_worker_goes_to_a_new_worker(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120)
    try:
        pool.workers[0].process.kill()
        pool.workers[0].process.join(5)
        assert run(pool, [OK]) == ["ok"]
    finally:
        pool.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_job_after_a_compiled_cuda_error_runs_on_a_healthy_worker(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=300)
    results = {}
    jobs = [{"id": i, "source": s, "device": "cuda", "configs": ["eager"]} for i, s in enumerate([CUDA_ASSERT, OK])]
    try:
        pool.run(iter(jobs), lambda r: results.__setitem__(r["id"], r))
    finally:
        pool.close()
    assert results[0]["verdict"]["status"] == "error"
    assert results[1]["verdict"]["status"] == "ok"


def test_pool_replaces_a_recycled_worker_without_waiting_for_its_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHPARITY_MAX_RESIDENT_MB", "0")
    waits = []
    monkeypatch.setattr(pool_module._Worker, "retire", lambda worker: waits.append(worker) or worker.stop())
    pool = WorkerPool(1, tmp_path, timeout=120)
    try:
        assert run(pool, [OK, OK, OK]) == ["ok", "ok", "ok"]
        assert waits == []
    finally:
        pool.close()


PROGRESS_BAR = (
    "import os\nimport torch\nfrom tqdm import tqdm\n\ndef fn(x):\n    return x + 1\n\n"
    "def inputs(T):\n    before = set(os.listdir('/dev/shm'))\n    tqdm(total=1, disable=True)\n"
    "    assert not [n for n in set(os.listdir('/dev/shm')) - before if n.startswith('sem.mp-')]\n"
    "    return T.randn(3)\n"
)


def test_progress_bars_in_workers_create_no_semaphore_that_a_kill_would_leak(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120)
    try:
        assert run(pool, [PROGRESS_BAR]) == ["ok"]
    finally:
        pool.close()
