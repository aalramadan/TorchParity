import json
import os
import tempfile
from dataclasses import replace

import pytest

import torchparity.child_check as child_check
from torchparity.child_check import check_in_child, fault_frames
from torchparity.compile_configs import CONFIGS

STDERR = """Fatal Python error: Segmentation fault

Current thread 0x00007f (most recent call first):
  File "/x/torch/_ops.py", line 841 in __call__
  File "/x/torch/_subclasses/runtime_wrappers.py", line 12 in __torch_dispatch__
  File "/tmp/torchparity_program_3.py", line 5 in fn
"""


def test_check_in_child_returns_one_result_per_item_when_the_child_dies_after_the_last_result(monkeypatch):
    died = {"status": "crash", "signal": "SIGSEGV"}
    monkeypatch.setattr(
        child_check, "_run_child", lambda items, path, timeout, module: ([{"torch": "x"}, {}, {}], died)
    )
    build, results = check_in_child([{}, {}], "")
    assert build == {"torch": "x"} and results == [{}, {}]


def test_check_in_child_restarts_after_a_crash_and_checks_the_rest(monkeypatch):
    died = {"status": "crash", "signal": "SIGSEGV"}
    runs = iter([([{"torch": "x"}], died), ([{"torch": "x"}, {"status": "ok"}], None)])
    monkeypatch.setattr(child_check, "_run_child", lambda items, path, timeout, module: next(runs))
    assert check_in_child([{}, {}], "")[1] == [died, {"status": "ok"}]


def test_fault_frames_list_the_innermost_frames_first_as_file_and_function():
    assert fault_frames(STDERR) == [
        "_ops.py:__call__",
        "runtime_wrappers.py:__torch_dispatch__",
        "torchparity_program_3.py:fn",
    ]


def test_child_environment_fixes_the_hash_seed_as_workers_do(monkeypatch):
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    assert child_check.child_environment()["PYTHONHASHSEED"] == "0"


def test_child_environment_keeps_the_python_path_of_the_caller_after_the_build(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/site/nightly")
    assert child_check.child_environment()["PYTHONPATH"].split(os.pathsep)[0] == "/site/nightly"
    paths = child_check.child_environment("/site/build")["PYTHONPATH"].split(os.pathsep)
    assert paths[:2] == ["/site/build", "/site/nightly"]


def test_a_child_killed_by_sigkill_is_reported_as_killed_and_its_item_is_retried_once(monkeypatch):
    killed = child_check.died(-9, "")
    assert killed["status"] == "killed" and killed["detail"] == "killed, likely out of memory"
    runs = iter([([{"torch": "x"}], killed), ([{"torch": "x"}, {"status": "ok"}], None)])
    monkeypatch.setattr(child_check, "_run_child", lambda items, path, timeout, module: next(runs))
    assert check_in_child([{}], "")[1] == [{"status": "ok"}]


def test_a_child_that_dies_leaves_no_temporary_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)
    source = "import os\n\n\ndef fn(x):\n    os.abort()\n\n\ndef inputs(T):\n    return (T.randn(3),)\n"
    [result] = check_in_child([{"source": source, "device": "cpu", "config": None}])[1]
    assert result["status"] == "crash"
    assert [path.name for path in tmp_path.iterdir() if not path.name.startswith("torchinductor_")] == []


def test_a_configuration_with_compiled_autograd_reaches_the_child_unchanged():
    config = replace(CONFIGS["inductor-compiled-autograd"], name="aot_eager", backend="aot_eager")
    item = json.loads(json.dumps({"config": child_check.config_fields(config), "device": "cpu"}))
    assert child_check.item_configs(item) == [config]


def test_only_a_child_that_checks_on_a_tpu_lets_jax_open_the_tpu(monkeypatch):
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    assert child_check.child_environment()["JAX_PLATFORMS"] == "cpu"
    assert child_check.child_environment(device="tpu")["JAX_PLATFORMS"] == "tpu,cpu"
    environments = []

    def start(command, env, **options):
        environments.append(env["JAX_PLATFORMS"])
        raise OSError("no process in this test")

    monkeypatch.setattr(child_check.subprocess, "Popen", start)
    for device in ("cpu", "cuda", "tpu"):
        with pytest.raises(OSError, match="no process"):
            check_in_child([{"source": "", "device": device, "config": "eager"}])
    assert environments == ["cpu", "cpu", "tpu,cpu"]
