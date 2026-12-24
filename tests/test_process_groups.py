import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import torchparity.child_check as child_check
from torchparity import process_groups
from torchparity.worker_pool import WorkerPool

HANG = "import time\nimport torch\n\ndef fn(x):\n    return x + 1\n\ndef inputs(T):\n    time.sleep(300)\n"


def wait_for(condition, seconds=90.0):
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, "the awaited state did not come"
        time.sleep(0.1)


def left_in(folder):
    return [path.name for path in folder.iterdir() if not path.name.startswith("torchinductor_")]


def members(group):
    found = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[2]) == group and fields[0] != "Z":
            found.append(int(stat.parent.name))
    return found


@pytest.mark.parametrize("number, times", [(signal.SIGTERM, 1), (signal.SIGHUP, 1), (signal.SIGINT, 2)])
def test_a_stopped_check_leaves_no_process_and_no_temporary_folder(number, times, tmp_path):
    program = tmp_path / "hang.py"
    program.write_text(HANG)
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    command = [sys.executable, "-m", "torchparity", "check", str(program), "--configs", "eager"]
    default = signal.default_int_handler if number == signal.SIGINT else signal.SIG_DFL
    process = subprocess.Popen(
        command,
        env=child_check.child_environment() | {"TMPDIR": str(temporary)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        preexec_fn=lambda: signal.signal(number, default),
    )
    try:
        wait_for(lambda: list(temporary.glob("torchparity-check-*/w0/stage.txt")))
        children = Path(f"/proc/{process.pid}/task/{process.pid}/children").read_text().split()
        workers = [int(pid) for pid in children if members(int(pid))]
        for _ in range(times):
            process.send_signal(number)
            time.sleep(0.1)
        output, _ = process.communicate(timeout=30)
    finally:
        process.kill()
    assert process.returncode == 128 + number
    assert "Traceback" not in output and "interrupted" in output
    assert left_in(temporary) == []
    assert workers and not any(members(pid) for pid in workers)


@pytest.fixture
def handlers():
    before = {number: signal.getsignal(number) for number in process_groups.STOP_SIGNALS}
    yield
    for number, handler in before.items():
        signal.signal(number, handler)
    process_groups._stopped.clear()


def test_a_stop_ends_the_checks_of_other_threads_with_their_processes(tmp_path, handlers):
    ended = []

    def in_pool():
        pool = WorkerPool(1, tmp_path / "pool", timeout=120)
        job = {"id": 0, "source": HANG, "device": "cpu", "configs": ["eager"]}
        try:
            pool.run(iter([job]), ended.append)
        except KeyboardInterrupt:
            ended.append("pool")
        finally:
            pool.close()

    def in_child():
        try:
            child_check.check_in_child([{"source": HANG, "device": "cpu", "config": None}] * 2)
        except KeyboardInterrupt:
            ended.append("child")

    threads = [threading.Thread(target=in_pool), threading.Thread(target=in_child)]
    with pytest.raises(KeyboardInterrupt), process_groups.stop_signals():
        for thread in threads:
            thread.start()
        wait_for(lambda: (tmp_path / "pool" / "w0" / "stage.txt").exists())
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    start = time.time()
    for thread in threads:
        thread.join(30)
    assert sorted(ended) == ["child", "pool"] and time.time() - start < 10


def test_stop_signals_leave_an_ignored_signal_ignored_and_restore_the_handlers():
    before = signal.getsignal(signal.SIGTERM)
    hangup = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with process_groups.stop_signals():
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            assert signal.getsignal(signal.SIGTERM) is not before
        assert signal.getsignal(signal.SIGTERM) is before
    finally:
        signal.signal(signal.SIGHUP, hangup)


def test_a_child_group_ends_with_the_processes_that_the_child_started():
    script = "import subprocess, sys\nsubprocess.Popen(['sleep', '300'])\nprint('started', flush=True)\n"
    with process_groups.child_group([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None and process.stdout.readline() == "started\n"
        process.wait(30)
        assert members(process.pid)
    wait_for(lambda: not members(process.pid), 5)
