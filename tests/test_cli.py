import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import torch

import torchparity
import torchparity.cli as cli
import torchparity.fuzz as fuzz
from torchparity import preflight
from torchparity.child_check import child_environment
from torchparity.cli import main
from torchparity.findings import finding_folders
from torchparity.found_bugs import FOUND_BUGS
from torchparity.generators import generate
from torchparity.preflight import PreflightFailed
from torchparity.run_folder import RunBusy, lock_run
from torchparity.triage import primary_target

PROGRAM = "import torch\n\ndef fn(x):\n    return x + 1\n\ndef inputs(T):\n    return T.randn(3)\n"


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "campaign", lambda *args: seen.append(("campaign", args)))
    monkeypatch.setattr(cli, "reduce_run", lambda *args, **kwargs: seen.append(("reduce", args)))
    monkeypatch.setattr(cli, "triage_groups", lambda *args, **kwargs: seen.append(("triage", args)))
    monkeypatch.setattr(cli, "group_findings", lambda run: seen.append(("groups", run)) or [])
    return seen


def usage_error(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("command", ["summary", "reduce", "groups", "triage"])
def test_run_commands_reject_a_folder_without_results(command, tmp_path, calls, capsys):
    (tmp_path / "empty").mkdir()
    for run in (tmp_path / "missing", tmp_path / "empty"):
        assert "results.jsonl" in usage_error([command, str(run)], capsys)
    assert calls == []
    assert not (tmp_path / "missing").exists()


def test_run_commands_accept_a_folder_with_results(tmp_path, calls):
    (tmp_path / "results.jsonl").write_text("")
    for command in ("summary", "reduce", "groups", "triage"):
        assert main([command, str(tmp_path)]) == 0
    assert [name for name, _ in calls] == ["reduce", "groups", "triage"]


def test_check_rejects_a_missing_program_file(tmp_path, capsys):
    assert "missing.py" in usage_error(["check", str(tmp_path / "missing.py")], capsys)


def test_check_rejects_an_unknown_configuration(tmp_path, capsys):
    program = tmp_path / "program.py"
    program.write_text(PROGRAM)
    assert "unknown configurations: inductr" in usage_error(["check", str(program), "--configs", "inductr"], capsys)


def test_triage_rejects_a_build_without_a_name(tmp_path, calls, capsys):
    (tmp_path / "results.jsonl").write_text("")
    assert "NAME=PATHS" in usage_error(["triage", str(tmp_path), "--build", "nightly"], capsys)
    assert calls == []


def test_fuzz_rejects_an_unknown_device(tmp_path, calls, capsys):
    assert "gpu" in usage_error(["fuzz", "--out", str(tmp_path), "--devices", "gpu"], capsys)
    assert calls == []


@pytest.mark.parametrize("command", ["fuzz", "run"])
def test_fuzz_and_run_reject_an_unknown_device_with_exit_code_2(command, tmp_path, calls, capsys):
    error = usage_error([command, "--out", str(tmp_path), "--devices", "npu"], capsys)
    assert "unknown devices: npu; known: cpu, cuda, tpu" in error
    assert calls == []


def test_triage_rejects_an_unknown_device_with_exit_code_2(tmp_path, calls, capsys):
    (tmp_path / "results.jsonl").write_text("")
    assert "unknown devices: npu" in usage_error(["triage", str(tmp_path), "--devices", "npu"], capsys)
    assert calls == []


@pytest.mark.parametrize(("gpu", "devices"), [(True, ("cpu", "cuda")), (False, ("cpu",))])
def test_triage_reruns_a_finding_on_the_devices_of_the_machine(tmp_path, monkeypatch, gpu, devices):
    seen = []
    monkeypatch.setattr(cli, "triage_groups", lambda *args, **kwargs: seen.append(kwargs["devices"]))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)
    (tmp_path / "results.jsonl").write_text("")
    assert main(["triage", str(tmp_path)]) == 0
    assert seen == [devices]


def test_run_rejects_a_gpu_that_pytorch_cannot_use(tmp_path, calls, capsys, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert "none of the requested devices is available" in usage_error(
        ["run", "--out", str(tmp_path), "--devices", "cuda"], capsys
    )
    assert calls == []


def test_run_on_a_tpu_that_nothing_sees_exits_with_2_and_names_what_is_missing(tmp_path, calls, capsys, monkeypatch):
    monkeypatch.setattr(preflight, "tpu_problem", lambda: "JAX: ModuleNotFoundError: No module named 'jax'")
    error = usage_error(["run", "--out", str(tmp_path), "--devices", "tpu"], capsys)
    assert "neither JAX nor TorchTPU sees a TPU (JAX: ModuleNotFoundError: No module named 'jax')" in error
    assert calls == []


def test_a_campaign_takes_a_tpu_without_other_devices(tmp_path, calls, capsys, monkeypatch):
    monkeypatch.setitem(preflight.DEVICES, "tpu", lambda: True)
    error = usage_error(["fuzz", "--out", str(tmp_path), "--devices", "cpu,tpu"], capsys)
    assert "--devices takes tpu alone, since a check on a TPU also runs the program on the CPU" in error
    assert calls == []


def test_a_campaign_on_a_tpu_takes_torchax_or_torchtpu(tmp_path, calls, capsys, monkeypatch):
    monkeypatch.setitem(preflight.DEVICES, "tpu", lambda: True)
    error = usage_error(["fuzz", "--out", str(tmp_path), "--devices", "tpu", "--configs", "torchax,torchtpu"], capsys)
    assert "a TPU serves torchax or torchtpu, one at a time" in error
    assert calls == []


def test_a_campaign_refuses_torchtpu_without_a_tpu(tmp_path, calls, capsys):
    error = usage_error(["fuzz", "--out", str(tmp_path), "--devices", "cpu", "--configs", "torchtpu"], capsys)
    assert "none of the configurations torchtpu runs on cpu" in error
    assert calls == []


def test_check_on_a_tpu_that_nothing_sees_names_what_is_missing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(preflight, "tpu_problem", lambda: "JAX: ModuleNotFoundError: No module named 'jax'")
    program = tmp_path / "program.py"
    program.write_text("def fn(x):\n    return x + 1\n\n\ndef inputs(T):\n    return T.randn(3)\n")
    error = usage_error(["check", str(program), "--device", "tpu"], capsys)
    assert "neither JAX nor TorchTPU sees a TPU (JAX: ModuleNotFoundError: No module named 'jax')" in error


def test_a_device_added_to_the_device_table_is_accepted_by_every_command(tmp_path, calls, monkeypatch):
    monkeypatch.setitem(preflight.DEVICES, "tpu", lambda: True)
    assert main(["fuzz", "--out", str(tmp_path / "fuzz"), "--devices", "tpu"]) == 0
    assert calls[0][1][4] == ("tpu",)
    (tmp_path / "results.jsonl").write_text("")
    assert main(["triage", str(tmp_path), "--devices", "cpu,tpu"]) == 0


def test_fuzz_rejects_devices_that_the_family_cannot_use(tmp_path, calls, capsys, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert "python" in usage_error(["fuzz", "--family", "python", "--out", str(tmp_path), "--devices", "cuda"], capsys)
    assert calls == []


def test_fuzz_passes_the_devices_that_the_family_can_use(tmp_path, calls, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert main(["fuzz", "--family", "python", "--out", str(tmp_path), "--devices", "cpu,cuda"]) == 0
    assert calls[0][1][4] == ("cpu",)


def test_fuzz_passes_the_requested_configurations(tmp_path, calls):
    assert main(["fuzz", "--out", str(tmp_path), "--devices", "cpu", "--configs", "openvino"]) == 0
    assert calls[0][1][9] == ("openvino",)


def test_fuzz_rejects_an_unknown_configuration(tmp_path, calls, capsys):
    assert "no-such-config" in usage_error(
        ["fuzz", "--out", str(tmp_path), "--devices", "cpu", "--configs", "no-such-config"], capsys
    )
    assert calls == []


def test_fuzz_rejects_configurations_that_no_requested_device_runs(tmp_path, calls, capsys, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    argv = ["fuzz", "--out", str(tmp_path), "--devices", "cuda", "--configs", "openvino"]
    assert "openvino" in usage_error(argv, capsys)
    assert calls == []


def test_groups_prints_the_stage_kind_and_cause_of_each_group(tmp_path, monkeypatch, capsys):
    group = {
        "stage": "Inductor",
        "config": "inductor-dynamic",
        "kind": "value args",
        "cause": "add_",
        "count": 2,
        "folders": ["findings/tensor-cpu-7", "findings/tensor-cpu-9"],
        "bug": None,
        "title": None,
    }
    monkeypatch.setattr(cli, "group_findings", lambda run: [group])
    (tmp_path / "results.jsonl").write_text("")
    assert main(["groups", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["2", "Inductor", "value", "args", "add_", "findings/tensor-cpu-7"]
    assert "0 groups of bugs found before, 1 new" in lines


def test_check_prints_each_skipped_configuration(capsys):
    cli.print_verdict(
        {
            "status": "ok",
            "device": "cpu",
            "seconds": 1.0,
            "findings": [],
            "eager_error": None,
            "skipped": [{"config": "inductor-freezing", "reason": "RuntimeError: no grad"}],
        }
    )
    assert "inductor-freezing" in capsys.readouterr().out


def test_program_prints_the_program_of_a_seed_and_how_to_check_it(capsys):
    assert main(["program", "--family", "tensor", "--seed", "3", "--device", "cuda"]) == 0
    out, err = capsys.readouterr()
    assert out == generate("tensor", 3, "cuda").source
    assert "torchparity check FILE --device cuda --configs " in err


def test_program_rejects_a_device_that_the_family_cannot_use(capsys):
    assert "python" in usage_error(["program", "--family", "python", "--seed", "3", "--device", "cuda"], capsys)


PRINTING = (
    "import torch\n\ndef fn(x):\n    print('value', x.shape)\n    return x + 1\n\n"
    "def inputs(T):\n    return T.randn(3)\n"
)
MISMATCH = (
    "import torch\n\ndef fn(x):\n    y = x + 1\n    if torch.compiler.is_compiling():\n        y = y * 2\n"
    "    return y\n\ndef inputs(T):\n    return T.randn(3)\n"
)
SEGFAULT = (
    "import os\nimport signal\n\ndef fn(x):\n    return x + 1\n\ndef inputs(T):\n    return T.randn(3)\n\n"
    "def scenario(f, T):\n    if hasattr(f, '_torchdynamo_orig_callable'):\n"
    "        os.kill(os.getpid(), signal.SIGSEGV)\n"
    "    return [f(T.randn(3))]\n"
)
RAISING = "def fn(x):\n    return x @ x\n\ndef inputs(T):\n    return T.randn(2, 3)\n"
NO_INPUTS = "def fn(x):\n    return x + 1\n"


def write(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source)
    return str(path)


def test_check_prints_valid_json_when_the_program_prints(tmp_path, capsys):
    assert main(["check", write(tmp_path, "printing.py", PRINTING), "--configs", "eager", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"


def test_check_exit_code_tells_the_outcome(tmp_path, capsys):
    assert main(["check", write(tmp_path, "mismatch.py", MISMATCH), "--configs", "eager"]) == 1
    assert main(["check", write(tmp_path, "raising.py", RAISING), "--configs", "eager"]) == 4
    assert "4  invalid" in cli.CHECK_EPILOG


def test_check_reports_a_crash_with_the_configuration_that_crashed(tmp_path, capsys):
    assert main(["check", write(tmp_path, "segfault.py", SEGFAULT), "--configs", "eager"]) == 5
    out = capsys.readouterr().out
    assert out.startswith("crash on cpu") and "during the eager run" in out


@pytest.mark.parametrize("configs", ["", ",", "inductor-cudagraphs"])
def test_check_rejects_configurations_that_leave_nothing_to_run(configs, tmp_path, capsys):
    error = usage_error(["check", write(tmp_path, "program.py", PROGRAM), "--configs", configs], capsys)
    assert "configuration" in error


def test_check_rejects_a_program_without_inputs(tmp_path, capsys):
    assert "defines no inputs(T)" in usage_error(["check", write(tmp_path, "program.py", NO_INPUTS)], capsys)


def test_check_saves_a_finding_that_reduce_reads(tmp_path, capsys):
    out = tmp_path / "run"
    assert main(["check", write(tmp_path, "mismatch.py", MISMATCH), "--configs", "eager", "--out", str(out)]) == 1
    folders = finding_folders(out)
    name = f"check-cpu-mismatch-{hashlib.sha256(MISMATCH.encode()).hexdigest()[:8]}"
    assert [f.name for f in folders] == [name]
    assert primary_target(json.loads((folders[0] / "verdict.json").read_text())) is not None
    assert json.loads((out / "results.jsonl").read_text())["folder"] == f"findings/{name}"
    assert "torchparity reduce" in capsys.readouterr().out


def test_summary_skips_a_damaged_line_and_lists_every_kind_of_finding_with_its_folder(tmp_path, capsys):
    lines = [
        {
            "family": "tensor",
            "seed": 1,
            "device": "cpu",
            "status": "mismatch",
            "configs": ["inductor"],
            "severity": "gross",
            "folder": "findings/tensor-cpu-1",
        },
        {
            "family": "tensor",
            "seed": 2,
            "device": "cpu",
            "status": "error",
            "configs": [],
            "severity": "",
            "folder": "errors/tensor-cpu-2",
        },
        {
            "family": "tensor",
            "seed": 3,
            "device": "cpu",
            "status": "crash",
            "configs": [],
            "severity": "",
            "folder": "crashes/tensor-cpu-3",
        },
    ]
    text = "\n".join(json.dumps(line) for line in lines) + '\n{"seed": 4, "sta'
    (tmp_path / "results.jsonl").write_text(text)
    assert main(["summary", str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert "line 4" in captured.err
    for folder in ("findings/tensor-cpu-1", "errors/tensor-cpu-2", "crashes/tensor-cpu-3"):
        assert folder in captured.out
    assert f"torchparity reduce {tmp_path}" in captured.out.strip().splitlines()[-1]


def test_run_commands_note_a_run_made_with_another_pytorch_build(tmp_path, calls, capsys):
    (tmp_path / "results.jsonl").write_text("")
    (tmp_path / "run.json").write_text(json.dumps({"build": {"torch": "1.0.0", "git": "x", "path": "/old"}}))
    assert main(["groups", str(tmp_path)]) == 0
    assert "made with PyTorch 1.0.0" in capsys.readouterr().out


def test_fuzz_into_a_folder_that_another_command_writes_to_ends_with_a_message(tmp_path, monkeypatch, capsys):
    def busy(*args, **kwargs):
        raise RunBusy(f"another torchparity command is writing to {tmp_path}")

    monkeypatch.setattr(cli, "campaign", busy)
    assert main(["fuzz", "--family", "python", "--out", str(tmp_path), "--devices", "cpu"]) == 1
    assert "another torchparity command" in capsys.readouterr().err


def test_an_interrupted_command_ends_with_a_message_and_no_traceback(tmp_path, monkeypatch, capsys):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "reduce_run", interrupted)
    (tmp_path / "results.jsonl").write_text("")
    assert main(["reduce", str(tmp_path)]) == 130
    assert "run the same command to continue" in capsys.readouterr().out


def test_bugs_prints_the_state_of_each_bug_on_the_running_build_and_counts_them(monkeypatch, capsys):
    states = {bug.id: "present" for bug in FOUND_BUGS}
    monkeypatch.setattr(cli, "probe_states", lambda python_path="", workers=2: ({"torch": "2.15.0"}, states))
    assert main(["bugs"]) == 1
    out = capsys.readouterr().out
    assert "format-spec" in out and f"{len(FOUND_BUGS)} of {len(FOUND_BUGS)} present on PyTorch 2.15.0" in out


def test_bugs_exits_with_0_when_no_bug_is_present_on_the_running_build(monkeypatch):
    states = {bug.id: "gone" for bug in FOUND_BUGS}
    monkeypatch.setattr(cli, "probe_states", lambda python_path="", workers=2: ({"torch": "2.17.0"}, states))
    assert main(["bugs"]) == 0


def test_bugs_refuses_a_build_folder_that_does_not_exist(tmp_path, capsys):
    assert "no such folder" in usage_error(["bugs", "--build", f"nightly={tmp_path / 'missing'}"], capsys)


def test_report_refuses_a_folder_that_holds_no_finding(tmp_path, capsys):
    assert "is no finding folder" in usage_error(["report", str(tmp_path)], capsys)


def test_report_refuses_a_finding_without_its_program(tmp_path, capsys):
    (tmp_path / "verdict.json").write_text(json.dumps({"status": "mismatch", "findings": []}))
    assert f"{tmp_path} holds no program.py" in usage_error(["report", str(tmp_path)], capsys)


def timeout_folder(run):
    folder = run / "crashes" / "tensor-cpu-4"
    folder.mkdir(parents=True)
    (folder / "program.py").write_text(PROGRAM)
    verdict = {"status": "timeout", "family": "tensor", "device": "cpu", "findings": [], "stage": "inductor"}
    (folder / "verdict.json").write_text(json.dumps(verdict))
    (run / "results.jsonl").write_text("")
    return folder


def test_report_of_a_timeout_names_the_command_that_rechecks_it(tmp_path, capsys):
    folder = timeout_folder(tmp_path)
    assert f"torchparity check {folder / 'program.py'}" in usage_error(["report", str(folder)], capsys)


def test_groups_name_the_timeouts_that_no_reduction_shrinks(tmp_path, capsys):
    folder = timeout_folder(tmp_path)
    assert main(["groups", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert f"torchparity check {folder / 'program.py'}" in out and "next: torchparity reduce" not in out


def test_report_names_the_saved_files_and_the_command_that_runs_the_script(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "findings" / "python-cpu-1"
    folder.mkdir(parents=True)
    (folder / "verdict.json").write_text("{}")
    monkeypatch.setattr(cli, "write_report", lambda finding, builds: finding / "report.md")
    assert main(["report", str(folder)]) == 0
    assert capsys.readouterr().out.strip().endswith(f"next: PYTHONHASHSEED=0 python {folder / 'repro.py'}")


def test_triage_refuses_a_build_that_gives_the_running_pytorch(tmp_path, calls, capsys):
    (tmp_path / "results.jsonl").write_text("")
    here = str(Path(torch.__file__).parent.parent)
    assert "gives the PyTorch that this command runs" in usage_error(
        ["triage", str(tmp_path), "--build", f"same={here}"], capsys
    )


def test_run_fuzzes_reduces_and_groups_then_names_the_report_command_of_each_new_group(
    tmp_path, calls, monkeypatch, capsys
):
    new = {"stage": "Dynamo", "kind": "python", "cause": "max", "count": 3, "folders": ["findings/p-1"], "bug": None}
    known = {**new, "bug": "format-spec", "folders": ["findings/p-2"]}
    monkeypatch.setattr(cli, "complete_reductions", lambda run, workers: calls.append(("complete", run)))
    monkeypatch.setattr(cli, "group_findings", lambda run: [new, known])
    assert main(["run", "--family", "python", "--out", str(tmp_path), "--minutes", "1", "--devices", "cpu"]) == 0
    assert [name for name, _ in calls] == ["campaign", "reduce", "complete"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[-3] == "1 new group; each command below writes the report of one:"
    assert lines[-1].strip() == f"torchparity report {tmp_path / 'findings/p-1'}"


def test_summary_counts_checks_that_the_machine_failed_and_names_the_recheck(tmp_path, capsys):
    record = {"family": "tensor", "seed": 1, "device": "cpu", "status": "environment"}
    (tmp_path / "results.jsonl").write_text(json.dumps(record) + "\n")
    assert main(["summary", str(tmp_path)]) == 0
    assert "such as a lack of memory: 1; the same fuzz command checks them again" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["fuzz", "run"])
def test_fuzz_and_run_end_with_exit_code_9_and_the_missing_piece_when_the_preflight_fails(
    command, tmp_path, calls, monkeypatch, capsys
):
    def failing(*args, **kwargs):
        raise PreflightFailed(
            "inductor cannot compile on cpu; this machine lacks the header files of Python (Python.h)"
        )

    monkeypatch.setattr(cli, "campaign", failing)
    assert main([command, "--out", str(tmp_path), "--devices", "cpu"]) == 9
    assert "Python.h" in capsys.readouterr().err
    assert calls == []


def compile_error_check(monkeypatch):
    verdict = {
        "status": "error",
        "device": "cpu",
        "seconds": 1.0,
        "findings": [
            {"config": "inductor", "kind": "error", "error": "InductorError: CppCompileError: C++ compile error"}
        ],
    }
    result = {"family": "check", "seed": "program", "device": "cpu", "source": PROGRAM, "verdict": verdict}
    monkeypatch.setattr(cli, "check_file", lambda *args: result)


def test_check_reports_a_compile_error_that_the_machine_causes_with_exit_code_9_and_saves_nothing(
    tmp_path, monkeypatch, capsys
):
    compile_error_check(monkeypatch)
    monkeypatch.setattr(cli, "failed_pairs", lambda keys: {k: "fatal error: Python.h: No such file" for k in keys})
    out = tmp_path / "run"
    assert main(["check", write(tmp_path, "program.py", PROGRAM), "--configs", "inductor", "--out", str(out)]) == 9
    assert "this machine lacks the header files of Python (Python.h)" in capsys.readouterr().err
    assert not (out / "results.jsonl").exists() and finding_folders(out) == []


def test_check_keeps_a_compile_error_that_the_preflight_does_not_explain(tmp_path, monkeypatch):
    compile_error_check(monkeypatch)
    monkeypatch.setattr(cli, "failed_pairs", lambda keys: {})
    assert main(["check", write(tmp_path, "program.py", PROGRAM), "--configs", "inductor"]) == 3


def test_check_out_keeps_two_different_programs_of_the_same_file_name_apart(tmp_path, capsys):
    out = tmp_path / "run"
    for folder, source in (("a", MISMATCH), ("b", MISMATCH.replace("x + 1", "x + 2"))):
        (tmp_path / folder).mkdir()
        assert (
            main(["check", write(tmp_path / folder, "program.py", source), "--configs", "eager", "--out", str(out)])
            == 1
        )
    folders = finding_folders(out)
    assert len(folders) == 2
    assert {(f / "program.py").read_text() for f in folders} == {MISMATCH, MISMATCH.replace("x + 1", "x + 2")}
    assert [r["folder"] for r in map(json.loads, (out / "results.jsonl").read_text().splitlines())] == [
        str(f.relative_to(out)) for f in folders
    ]


def test_ctrl_c_during_the_fuzz_phase_of_run_stops_run_with_exit_code_130(tmp_path, calls, monkeypatch, capsys):
    class InterruptedPool:
        pending = ()

        def __init__(self, *args, **kwargs):
            pass

        def run(self, jobs, on_result, until=None):
            raise KeyboardInterrupt

        def close(self):
            pass

    monkeypatch.setattr(cli, "campaign", fuzz.campaign)
    monkeypatch.setattr(fuzz, "WorkerPool", InterruptedPool)
    monkeypatch.setattr(fuzz, "build_of", lambda python_path="": {"torch": "2.16.0"})
    monkeypatch.setattr(fuzz, "probe_states", lambda bugs, python_path="", workers=2: ({}, {}))
    monkeypatch.setattr(fuzz, "failed_pairs", lambda keys: {})
    assert main(["run", "--family", "python", "--out", str(tmp_path), "--devices", "cpu"]) == 130
    assert calls == []
    assert "run the same command to continue" in capsys.readouterr().out


def test_run_passes_the_options_of_fuzz_to_the_campaign(tmp_path, calls):
    argv = ["run", "--out", str(tmp_path), "--devices", "cpu", "--configs", "openvino", "--seed", "5"]
    argv += ["--max-programs", "7", "--cuda-share", "0.3", "--all-templates", "--workers", "2", "--minutes", "1.5"]
    argv += ["--timeout", "45"]
    assert main(argv) == 0
    assert calls[0] == ("campaign", ("tensor", tmp_path, 2, 1.5, ("cpu",), 5, 0.3, 7, True, ("openvino",), 45.0))


def test_fuzz_and_run_offer_the_same_options_of_a_campaign():
    commands = cli.build_parser()._subparsers._group_actions[0].choices
    options = {name: {o for a in commands[name]._actions for o in a.option_strings} for name in ("fuzz", "run")}
    assert options["fuzz"] <= options["run"]


def test_version_prints_the_version_of_the_package(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"torchparity {torchparity.__version__}"


def test_version_of_the_package_matches_the_version_of_pyproject():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    assert torchparity.__version__ == project["version"]


def test_a_program_without_inputs_is_named_without_a_path_that_a_wheel_lacks(tmp_path):
    program = tmp_path / "program.py"
    program.write_text("def fn(x):\n    return x\n")
    message = cli.program_problem(program)
    assert message is not None and "inputs(T)" in message and "examples/" not in message


def test_every_option_of_every_command_has_a_help_text():
    commands = cli.build_parser()._subparsers._group_actions[0].choices
    missing = [
        f"{name} {action.dest}" for name, command in commands.items() for action in command._actions if not action.help
    ]
    assert missing == []


@pytest.mark.parametrize(
    "options",
    [
        ["--workers", "0"],
        ["--workers", "-2"],
        ["--minutes", "-1"],
        ["--minutes", "0"],
        ["--max-programs", "0"],
        ["--cuda-share", "1.5"],
        ["--seed", "-1"],
        ["--timeout", "0"],
    ],
)
@pytest.mark.parametrize("command", ["fuzz", "run"])
def test_fuzz_and_run_reject_values_that_would_check_nothing(command, options, tmp_path, calls, capsys):
    assert options[0] in usage_error([command, "--out", str(tmp_path), *options], capsys)
    assert calls == []


def test_fuzz_rejects_an_out_path_that_is_a_file(tmp_path, calls, capsys):
    (tmp_path / "file").write_text("")
    assert "not a folder" in usage_error(["fuzz", "--out", str(tmp_path / "file")], capsys)


@pytest.mark.parametrize("options", [["--workers", "0"], ["--limit", "0"]])
def test_reduce_rejects_values_that_are_not_positive(options, tmp_path, calls, capsys):
    (tmp_path / "results.jsonl").write_text("")
    assert options[0] in usage_error(["reduce", str(tmp_path), *options], capsys)
    assert calls == []


def test_check_rejects_a_timeout_that_is_not_positive(tmp_path, capsys):
    assert "--timeout" in usage_error(["check", write(tmp_path, "program.py", PROGRAM), "--timeout", "-5"], capsys)


@pytest.mark.parametrize("command", ["fuzz", "run", "reduce"])
def test_the_help_of_fuzz_run_and_reduce_lists_the_exit_codes(command, capsys):
    with pytest.raises(SystemExit):
        main([command, "--help"])
    out = capsys.readouterr().out
    assert all(f"\n  {code} " in out for code in (0, 1, 2, 130))


def test_run_passes_its_reduction_minutes_to_the_reduction(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "campaign", lambda *args: None)
    monkeypatch.setattr(cli, "reduce_run", lambda run, workers, **kwargs: seen.update(kwargs))
    monkeypatch.setattr(cli, "complete_reductions", lambda run, workers: None)
    monkeypatch.setattr(cli, "group_findings", lambda run: [])
    assert main(["run", "--out", str(tmp_path), "--devices", "cpu", "--reduce-minutes", "2"]) == 0
    assert seen == {"minutes": 2.0}


def test_fuzz_refuses_a_folder_that_holds_a_run_of_another_family(tmp_path, calls, capsys):
    (tmp_path / "run.json").write_text(json.dumps({"family": "tensor"}))
    error = usage_error(["fuzz", "--family", "python", "--out", str(tmp_path), "--devices", "cpu"], capsys)
    assert "holds a run of the tensor family" in error
    assert calls == []


def test_check_out_refuses_a_folder_that_fuzz_writes_to_before_it_checks(tmp_path, monkeypatch, capsys):
    out = tmp_path / "run"
    monkeypatch.setattr(cli, "check_file", lambda *args: pytest.fail("checked a program for a busy folder"))
    lock = lock_run(out, "fuzz")
    try:
        argv = ["check", write(tmp_path, "mismatch.py", MISMATCH), "--configs", "eager", "--out", str(out)]
        assert "another torchparity command is writing to" in usage_error(argv, capsys)
    finally:
        lock.close()
    assert not (out / "findings").exists()


def test_each_status_of_check_has_its_own_exit_code_and_a_line_in_the_help():
    assert len(set(cli.EXIT_CODES.values())) == len(cli.EXIT_CODES)
    for status, code in cli.EXIT_CODES.items():
        assert f"\n  {code:<3}{status}: " in cli.CHECK_EPILOG
    assert "SIGKILL" in cli.CHECK_EPILOG and "--invalid-inputs" in cli.CHECK_EPILOG


def test_check_prints_a_failure_of_the_machine_on_its_own_line(capsys):
    error = "the environment failed, not the program: the machine killed the check process twice with signal 9"
    cli.print_verdict({"status": "environment", "device": "cpu", "seconds": 1.0, "findings": [], "eager_error": error})
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == f"  {error}" and "raised" not in lines[1]


def test_validate_refuses_an_issue_number_without_a_program(capsys):
    assert "no program for issue 209999" in usage_error(["validate", "--issue", "185382", "--issue", "209999"], capsys)


@pytest.mark.parametrize(("flagged", "code"), [(True, 1), (False, 0), (None, 0)])
def test_validate_exits_with_1_when_it_flags_a_program_of_a_fixed_issue(flagged, code, monkeypatch, capsys):
    row = {"issue": 185382, "title": "t", "status": "ok", "flagged": flagged}
    monkeypatch.setattr(cli, "validate", lambda issues=None: {"torch": "2.16.0", "rows": [row]})
    assert main(["validate", "--issue", "185382"]) == code


def test_groups_counts_one_group_in_the_singular(tmp_path, monkeypatch, capsys):
    group = {"stage": "Inductor", "kind": "value", "cause": "sin", "count": 1, "folders": ["findings/a"]}
    monkeypatch.setattr(cli, "complete_reductions", lambda run: 0)
    monkeypatch.setattr(
        cli, "group_findings", lambda run: [{**group, "bug": "b", "title": "t"}, {**group, "bug": None}]
    )
    (tmp_path / "results.jsonl").write_text("")
    assert main(["groups", str(tmp_path)]) == 0
    assert "1 group of bugs found before, 1 new" in capsys.readouterr().out


def test_summary_names_reduce_while_a_finding_lacks_its_reduction_and_groups_after(tmp_path, capsys):
    record = {"family": "tensor", "seed": 1, "device": "cpu", "status": "mismatch", "folder": "findings/tensor-cpu-1"}
    (tmp_path / "results.jsonl").write_text(json.dumps(record) + "\n")
    folder = tmp_path / "findings" / "tensor-cpu-1"
    folder.mkdir(parents=True)
    (folder / "verdict.json").write_text(json.dumps({"status": "mismatch", "device": "cpu", "findings": []}))
    assert main(["summary", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == f"next: torchparity reduce {tmp_path}"
    (folder / "reduced.json").write_text(json.dumps({"reproduced": True}))
    (folder / "reduced.py").write_text(PROGRAM)
    assert main(["summary", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == f"next: torchparity groups {tmp_path}"


def test_a_verdict_on_random_numbers_speaks_of_a_skip_only_where_a_configuration_skips(capsys):
    verdict = {"status": "ok", "device": "cpu", "seconds": 1.0, "random": True, "findings": []}
    cli.print_verdict(verdict)
    assert "skip" not in capsys.readouterr().out
    cli.print_verdict({**verdict, "skipped": [{"config": "export", "reason": "another order"}]})
    assert "export       skipped  another order" in capsys.readouterr().out


def test_every_command_limits_inductor_to_one_compile_thread_in_its_children(tmp_path, monkeypatch):
    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    (tmp_path / "results.jsonl").write_text("")
    assert main(["summary", str(tmp_path)]) == 0
    assert os.environ["TORCHINDUCTOR_COMPILE_THREADS"] == "1"


def test_validate_passes_verbose_to_the_printout(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "validate", lambda issues=None: {"torch": "2.16.0", "rows": []})
    monkeypatch.setattr(cli, "print_validation", lambda result, out=None, verbose=False: seen.update(verbose=verbose))
    assert main(["validate", "--verbose"]) == 0
    assert seen == {"verbose": True}


@pytest.mark.parametrize("content, reason", [(b"\x97\xffPK", "is not a text file"), (None, "Permission denied")])
def test_check_names_a_program_file_that_it_cannot_read(content, reason, tmp_path, capsys, monkeypatch):
    program = tmp_path / "program.py"
    program.write_bytes(content or b"")
    if content is None:
        monkeypatch.setattr(Path, "read_text", refused)
    assert reason in usage_error(["check", str(program)], capsys)


def refused(path, *args, **kwargs):
    raise PermissionError(13, "Permission denied", str(path))


def test_a_run_folder_that_cannot_be_written_ends_with_one_line(tmp_path, capsys):
    program = tmp_path / "program.py"
    program.write_text(PROGRAM)
    for command in (["fuzz", "--family", "python", "--devices", "cpu"], ["check", str(program)]):
        assert main([*command, "--out", str(program / "run")]) == 1
        err = capsys.readouterr().err
        assert "Not a directory" in err and str(program / "run") in err and len(err.splitlines()) == 1


def test_the_commands_that_a_command_names_quote_a_folder_with_a_space(tmp_path, capsys):
    run = tmp_path / "my run"
    run.mkdir()
    (run / "results.jsonl").write_text("")
    assert main(["groups", str(run)]) == 0
    assert f"torchparity reduce '{run}'" in capsys.readouterr().out


def test_validate_refuses_a_json_file_in_a_missing_folder_before_it_checks(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "validate", lambda **kwargs: pytest.fail("checked"))
    assert "existing folder" in usage_error(["validate", "--json", str(tmp_path / "no" / "x.json")], capsys)


def test_check_prints_an_error_that_holds_half_of_a_surrogate_pair(tmp_path):
    program = tmp_path / "program.py"
    program.write_text("def fn(x):\n    raise ValueError('\\ud800')\n\n\ndef inputs(T):\n    return T.randn(3)\n")
    command = [sys.executable, "-m", "torchparity", "check", str(program), "--configs", "eager"]
    done = subprocess.run(command, env=child_environment(), capture_output=True, text=True, timeout=120)
    assert done.returncode == cli.EXIT_CODES["invalid"] and done.stderr == ""
    assert "ValueError: \\ud800" in done.stdout


def test_check_out_names_reduce_only_for_a_finding_that_reduce_shrinks(tmp_path, capsys):
    program = tmp_path / "program.py"
    program.write_text("def fn(x):\n    while True:\n        pass\n\n\ndef inputs(T):\n    return T.randn(3)\n")
    command = ["check", str(program), "--configs", "eager", "--timeout", "3", "--out", str(tmp_path / "run")]
    assert main(command) == cli.EXIT_CODES["timeout"]
    out = capsys.readouterr().out
    assert "torchparity reduce" not in out and "--timeout" in out


@pytest.mark.parametrize("option, value", [("--workers", "two"), ("--minutes", "ten"), ("--seed", "x")])
def test_an_option_that_takes_a_number_says_so(option, value, tmp_path, calls, capsys):
    err = usage_error(["fuzz", "--out", str(tmp_path), option, value], capsys)
    assert f"{value} is not a" in err and "number" in err


def test_check_out_names_the_folder_of_a_program_whose_name_holds_spaces_with_plain_characters(tmp_path, capsys):
    program = tmp_path / "my prog #1 ü.py"
    program.write_text("import os\n\n\ndef fn(x):\n    os._exit(3)\n\n\ndef inputs(T):\n    return T.randn(3)\n")
    assert main(["check", str(program), "--configs", "eager", "--out", str(tmp_path / "run")]) == 5
    [folder] = (tmp_path / "run" / "crashes").iterdir()
    assert re.fullmatch(r"check-cpu-my-prog-1--[0-9a-f]{8}", folder.name)


def test_summary_skips_a_line_that_is_no_text(tmp_path, capsys):
    with (tmp_path / "results.jsonl").open("wb") as results:
        results.write(b'\xff\xfe\x00\n{"family": "python", "seed": 1, "status": "ok"}\n')
    assert main(["summary", str(tmp_path)]) == 0
    printed = capsys.readouterr()
    assert "ok 1" in printed.out and "skipped line 1" in printed.err


def test_summary_names_no_reduce_for_a_run_whose_only_findings_are_timeouts(tmp_path, capsys):
    record = {"family": "python", "seed": 1, "device": "cpu", "status": "timeout", "folder": "crashes/python-cpu-1"}
    (tmp_path / "results.jsonl").write_text(json.dumps(record) + "\n")
    folder = tmp_path / "crashes" / "python-cpu-1"
    folder.mkdir(parents=True)
    (folder / "verdict.json").write_text(json.dumps({"status": "timeout", "device": "cpu"}))
    assert main(["summary", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "torchparity reduce" not in out and "recheck one with more time" in out


def test_run_counts_the_groups_of_bugs_found_before_beside_the_new_ones(tmp_path, calls, monkeypatch, capsys):
    new = {"count": 1, "stage": "Dynamo", "kind": "x", "cause": "c", "folders": ["findings/python-cpu-1"], "bug": None}
    known = new | {"folders": ["findings/python-cpu-2"], "bug": "format-spec"}
    monkeypatch.setattr(cli, "complete_reductions", lambda *args: 0)
    monkeypatch.setattr(cli, "group_findings", lambda run: [new, known])
    assert main(["run", "--family", "python", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "1 new group" in out and f"1 group of bugs found before; torchparity groups {tmp_path} lists" in out
