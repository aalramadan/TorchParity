import fcntl
import json
import os
import subprocess
import sys
import threading

from torchparity.child_check import child_environment
from torchparity.gui.results_follower import ResultsFollower, writer_alive
from torchparity.run_folder import lock_run


def line(seed: int, status: str = "ok") -> str:
    return json.dumps({"family": "tensor", "seed": seed, "device": "cpu", "status": status}) + "\n"


def test_follower_reads_only_the_lines_added_since_its_last_read(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text(line(1) + line(2, "mismatch"))
    follower = ResultsFollower(tmp_path)
    assert follower.read_new() == 2
    first = follower.offset
    with results.open("a") as out:
        out.write(line(3, "error"))
    assert follower.read_new() == 1
    assert follower.offset == first + len(line(3, "error"))
    assert follower.counts() == {"ok": 1, "mismatch": 1, "error": 1}
    assert follower.read_new() == 0


def test_follower_waits_for_the_end_of_a_line_that_fuzz_is_still_writing(tmp_path):
    results = tmp_path / "results.jsonl"
    whole = line(1, "mismatch")
    results.write_text(line(0) + whole[:10])
    follower = ResultsFollower(tmp_path)
    assert follower.read_new() == 1
    with results.open("a") as out:
        out.write(whole[10:])
    assert follower.read_new() == 1
    assert follower.counts() == {"ok": 1, "mismatch": 1}


def test_follower_keeps_the_latest_outcome_of_a_rechecked_program(tmp_path):
    (tmp_path / "results.jsonl").write_text(line(1, "environment") + line(1, "ok"))
    follower = ResultsFollower(tmp_path)
    follower.read_new()
    assert follower.counts() == {"ok": 1}


def test_follower_counts_damaged_lines_and_skips_them(tmp_path):
    (tmp_path / "results.jsonl").write_text(line(1) + "{not json\n" + '{"seed": 2}\n' + "\n")
    follower = ResultsFollower(tmp_path)
    assert follower.read_new() == 1
    assert follower.damaged == 2


def test_follower_reads_a_replaced_or_shortened_file_from_its_start(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text(line(1) + line(2))
    follower = ResultsFollower(tmp_path)
    follower.read_new()
    replacement = tmp_path / "new.jsonl"
    replacement.write_text(line(7, "crash"))
    os.replace(replacement, results)
    follower.read_new()
    assert follower.counts() == {"crash": 1}
    results.write_text("")
    follower.read_new()
    assert follower.counts() == {}


def test_follower_of_a_missing_file_has_no_records(tmp_path):
    follower = ResultsFollower(tmp_path)
    assert follower.read_new() == 0 and follower.records() == []


def test_writer_alive_names_the_command_that_holds_the_lock_and_forgets_it_once_it_ends(tmp_path):
    script = "import sys, time\nfrom pathlib import Path\nfrom torchparity.run_folder import lock_run\n"
    script += "held = lock_run(Path(sys.argv[1]), 'fuzz')\nprint('locked', flush=True)\ntime.sleep(60)\n"
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)], env=child_environment(), stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout is not None and child.stdout.readline() == "locked\n"
        assert writer_alive(tmp_path) == f"fuzz {child.pid}"
    finally:
        child.kill()
        child.wait()
    assert writer_alive(tmp_path) is None


def test_writer_alive_ignores_the_process_id_of_an_ended_command_that_a_live_one_has_too(tmp_path):
    # Every command in a container has the process id 1.
    (tmp_path / ".lock").write_text(f"fuzz {os.getpid()}\n")
    assert writer_alive(tmp_path) is None
    assert writer_alive(tmp_path / "missing") is None


def test_a_command_takes_the_lock_that_a_reader_holds_for_a_moment(tmp_path):
    lock_run(tmp_path, "fuzz").close()
    with (tmp_path / ".lock").open() as reader:
        fcntl.flock(reader, fcntl.LOCK_SH)
        threading.Timer(0.2, fcntl.flock, (reader, fcntl.LOCK_UN)).start()
        lock_run(tmp_path, "reduce").close()
