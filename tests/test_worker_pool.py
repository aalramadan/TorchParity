import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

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


def test_a_hang_running_past_the_deadline_ends_at_its_timeout_with_a_record(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pool_module, "DEADLINE_GRACE", 1.0)
    pool = WorkerPool(1, tmp_path, timeout=8)
    results = []
    started = time.time()
    try:
        pool.run(iter([{"id": 0, "source": HANG, "device": "cpu", "configs": ["eager"]}]), results.append, started + 1)
    finally:
        pool.close()
    assert [r["verdict"]["status"] for r in results] == ["timeout"]
    assert results[0]["source"] == HANG
    assert time.time() - started < 25
    assert "waiting for 1 check" in capsys.readouterr().out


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
    pytest.importorskip("tqdm")
    pool = WorkerPool(1, tmp_path, timeout=120)
    try:
        assert run(pool, [PROGRESS_BAR]) == ["ok"]
    finally:
        pool.close()


POLLUTER = """import torch

torch.set_default_dtype(torch.float64)
torch.use_deterministic_algorithms(True)
torch._dynamo.config.suppress_errors = True

def fn(x):
    return x + 1

def inputs(T):
    return T.randn(3)
"""
CLEAN_SETTINGS = """import torch

def fn(x):
    return x + 1

def inputs(T):
    assert torch.get_default_dtype() == torch.float32
    assert not torch.are_deterministic_algorithms_enabled()
    assert not torch._dynamo.config.suppress_errors
    return T.randn(3)
"""
CPU_ENVIRONMENT = """import os
import torch

def fn(x):
    return x + 1

def inputs(T):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"].startswith({folder!r})
    return T.randn(3)
"""
BROKEN_CACHE_ONCE = """import os
import torch

def fn(x):
    return x + 1

def inputs(T):
    return T.randn(3)

def scenario(f, T):
    marker = {marker!r}
    if hasattr(f, "_torchdynamo_orig_callable") and not os.path.exists(marker):
        open(marker, "w").close()
        raise ImportError("/cache/main.so: file too short")
    return [T.snap(f(T.randn(3)))]
"""


def test_a_program_cannot_change_the_settings_that_the_next_program_sees(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120)
    try:
        assert run(pool, [POLLUTER, CLEAN_SETTINGS]) == ["ok", "ok"]
    finally:
        pool.close()


def test_cpu_jobs_run_with_the_gpu_hidden_and_the_cache_of_the_pool(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120)
    try:
        assert run(pool, [CPU_ENVIRONMENT.replace("{folder!r}", repr(str(tmp_path)))]) == ["ok"]
    finally:
        pool.close()


JAX_ENVIRONMENT = """import os
import torch

def fn(x):
    return x + 1

def inputs(T):
    assert os.environ["JAX_PLATFORMS"] == {platforms!r}
    return T.randn(3)
"""


def test_only_the_worker_of_a_tpu_job_lets_jax_open_the_tpu(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120)
    sources = {
        "cpu": JAX_ENVIRONMENT.replace("{platforms!r}", "'cpu'"),
        "tpu": JAX_ENVIRONMENT.replace("{platforms!r}", "'tpu,cpu'"),
    }
    results = []
    jobs = [{"id": i, "source": s, "device": d, "configs": ["eager"]} for i, (d, s) in enumerate(sources.items())]
    try:
        pool.run(iter(jobs), results.append)
    finally:
        pool.close()
    assert [r["verdict"]["eager_error"] for r in results] == [None, None]


def test_workers_started_by_several_threads_leave_the_environment_of_the_caller(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    entered = threading.Event()

    def start(seconds):
        with pool_module.device_environment("cpu"):
            entered.set()
            time.sleep(seconds)

    first, second = (threading.Thread(target=start, args=(seconds,)) for seconds in (0.2, 0.4))
    first.start()
    entered.wait()
    second.start()
    first.join()
    second.join()
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_free_tpu_ends_only_the_workers_that_hold_the_tpu(tmp_path):
    pool = WorkerPool(2, tmp_path, timeout=120)
    try:
        pool.workers[1].role = "tpu"
        before = [w.process.pid for w in pool.workers]
        pool.free_tpu()
        after = [w.process.pid for w in pool.workers]
        assert after[0] == before[0] and after[1] != before[1]
        assert [w.role for w in pool.workers] == ["cpu", "cpu"]
    finally:
        pool.close()


def test_a_broken_cache_file_is_retried_once_and_never_reported(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120)
    results = []
    source = BROKEN_CACHE_ONCE.replace("{marker!r}", repr(str(tmp_path / "marker")))
    try:
        pool.run(iter([{"id": 0, "source": source, "device": "cpu", "configs": ["eager"]}]), results.append)
    finally:
        pool.close()
    assert [r["verdict"]["status"] for r in results] == ["ok"]


KILLED_ONCE = """import os
import signal
import torch

def fn(x):
    return x + 1

def inputs(T):
    marker = {marker!r}
    if not os.path.exists(marker):
        open(marker, "w").close()
        os.kill(os.getpid(), signal.SIGKILL)
    return T.randn(3)
"""
KILLED = (
    "import os\nimport signal\nimport torch\n\ndef fn(x):\n    return x + 1\n\n"
    "def inputs(T):\n    os.kill(os.getpid(), signal.SIGKILL)\n"
)


def test_a_worker_killed_by_the_machine_is_retried_and_never_reported_as_a_crash(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120)
    try:
        once = KILLED_ONCE.replace("{marker!r}", repr(str(tmp_path / "marker")))
        assert run(pool, [once, KILLED, OK]) == ["ok", "environment", "ok"]
    finally:
        pool.close()


def test_a_pool_leaves_the_compile_threads_of_inductor_to_the_command_line(tmp_path, monkeypatch):
    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    WorkerPool(1, tmp_path, timeout=120).close()
    assert "TORCHINDUCTOR_COMPILE_THREADS" not in os.environ


HANG_WITH_CHILD = """import subprocess
import time
import torch

def fn(x):
    return x + 1

def inputs(T):
    child = subprocess.Popen(["sleep", "120"])
    open({marker!r}, "w").write(str(child.pid))
    time.sleep(120)
"""


def gone(pid, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        # A killed child stays a zombie until its parent, init here, reaps it.
        if Path(f"/proc/{pid}/stat").read_text().split()[2] == "Z":
            return True
        time.sleep(0.2)
    return False


def test_a_hung_check_and_the_processes_it_started_end_with_its_timeout(tmp_path):
    marker = tmp_path / "child.pid"
    pool = WorkerPool(1, tmp_path / "pool", timeout=8)
    try:
        assert run(pool, [HANG_WITH_CHILD.replace("{marker!r}", repr(str(marker)))], timeout=8) == ["timeout"]
    finally:
        pool.close()
    assert gone(int(marker.read_text()))


def test_a_hung_worker_ends_when_the_process_of_the_pool_is_killed(tmp_path):
    pids = tmp_path / "pids"
    script = (
        "import sys\nfrom pathlib import Path\nfrom torchparity.worker_pool import WorkerPool\n"
        "pool = WorkerPool(1, Path(sys.argv[1]), timeout=120)\n"
        "Path(sys.argv[2]).write_text(str(pool.workers[0].process.pid))\n"
        "job = {'id': 0, 'source': sys.argv[3], 'device': 'cpu', 'configs': ['eager']}\n"
        "pool.run(iter([job]), print)\n"
    )
    owner = subprocess.Popen([sys.executable, "-c", script, str(tmp_path / "pool"), str(pids), HANG])
    try:
        end = time.time() + 60
        while not pids.exists() and time.time() < end:
            time.sleep(0.2)
        worker = int(pids.read_text())
        # The worker hangs in the job once it has loaded the program.
        while not (tmp_path / "pool" / "w0" / "current.py").exists() and time.time() < end:
            time.sleep(0.2)
    finally:
        owner.kill()
        owner.wait()
    assert gone(worker)


def test_the_pool_keeps_only_the_inductor_caches_of_its_workers_and_removes_them_at_the_end(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120, recycle=1)
    jobs = [{"id": i, "source": OK, "device": "cpu", "configs": ["inductor"]} for i in range(3)]
    results = []
    try:
        pool.run(iter(jobs), results.append)
        assert [r["verdict"]["status"] for r in results] == ["ok", "ok", "ok"]
        assert set((tmp_path / "inductor-cache").iterdir()) <= {pool.workers[0].cache}
    finally:
        pool.close()
    assert not (tmp_path / "inductor-cache").exists()


def test_ctrl_c_while_the_workers_start_prints_no_traceback_of_a_worker(tmp_path):
    script = (
        "import signal, sys, time\nfrom pathlib import Path\nfrom torchparity.worker_pool import WorkerPool\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        "pool = WorkerPool(3, Path(sys.argv[1]), timeout=120)\nprint('started', flush=True)\n"
        "try:\n    time.sleep(60)\nexcept KeyboardInterrupt:\n    time.sleep(4)\n    pool.close()\n"
    )
    owner = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert owner.stdout is not None and owner.stdout.readline() == "started\n"
    time.sleep(0.5)
    os.killpg(owner.pid, signal.SIGINT)
    assert owner.communicate(timeout=60)[1] == ""


def test_a_pool_starts_without_the_caches_and_temporary_folders_of_a_killed_run(tmp_path):
    left = [tmp_path / "inductor-cache" / "1" / "ab" / "broken.so", tmp_path / "w5" / "tmp" / "torchparity-x" / "p.py"]
    for path in left:
        path.parent.mkdir(parents=True)
        path.write_text("cut")
    log = tmp_path / "w5" / "log.txt"
    log.write_text("kept\n")
    pool = WorkerPool(1, tmp_path, timeout=120)
    try:
        assert not left[0].exists() and not (tmp_path / "w5" / "tmp").exists()
        assert log.read_text() == "kept\n"
    finally:
        pool.close()


def test_the_compilers_of_a_worker_write_their_temporary_files_into_its_own_folder(tmp_path):
    source = (
        "import os\nimport torch\n\ndef fn(x):\n    return x + 1\n\n"
        "def inputs(T):\n    raise ValueError(os.environ['TMPDIR'])\n"
    )
    results = []
    pool = WorkerPool(1, tmp_path, timeout=120)
    try:
        pool.run(iter([{"id": 0, "source": source, "device": "cpu", "configs": ["eager"]}]), results.append)
    finally:
        pool.close()
    assert str(tmp_path / "w0" / "tmp") in results[0]["verdict"]["eager_error"]


def test_a_program_that_leaves_its_folder_does_not_break_a_pool_with_a_relative_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    leaves = OK.replace("import torch\n", "import os\nimport torch\n\nos.chdir('/')\n", 1)
    pool = WorkerPool(1, Path("pool"), timeout=120)
    try:
        assert run(pool, [leaves, OK]) == ["ok", "ok"]
    finally:
        pool.close()


def test_a_process_that_a_program_forks_answers_no_job(tmp_path):
    forks = OK.replace("def inputs(T):\n", "def inputs(T):\n    import os\n    os.fork()\n")
    results = []
    pool = WorkerPool(1, tmp_path, timeout=120)
    jobs = [{"id": i, "source": s, "device": "cpu", "configs": ["eager"]} for i, s in enumerate([forks, OK, OK])]
    try:
        pool.run(iter(jobs), results.append)
    finally:
        pool.close()
    assert [r["id"] for r in results] == [0, 1, 2]


def test_a_worker_that_takes_seconds_to_end_is_reported_with_its_exit_code(tmp_path):
    # A worker that an exception ends closes its connection first and then takes the time to tear PyTorch down.
    ends = (
        "def inputs(T):\n    import gc, os, time\n"
        "    [c.close() for c in gc.get_objects() if type(c).__name__ == 'Connection']\n"
        "    time.sleep(4)\n    os._exit(3)\n"
    )
    results = []
    pool = WorkerPool(1, tmp_path, timeout=120)
    source = OK.replace("def inputs(T):\n", ends)
    try:
        pool.run(iter([{"id": 0, "source": source, "device": "cpu", "configs": ["eager"]}]), results.append)
    finally:
        pool.close()
    assert results[0]["verdict"]["eager_error"] == "worker exit code 3"
