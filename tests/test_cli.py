import json

import pytest

import torchparity.cli as cli
from torchparity.cli import main
from torchparity.findings import finding_folders
from torchparity.generators import generate
from torchparity.triage import primary_target

PROGRAM = "import torch\n\ndef fn(x):\n    return x + 1\n\ndef inputs(T):\n    return T.randn(3)\n"


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "campaign", lambda *args: seen.append(("campaign", args)))
    monkeypatch.setattr(cli, "reduce_run", lambda *args, **kwargs: seen.append(("reduce", args)))
    monkeypatch.setattr(cli, "triage_groups", lambda *args: seen.append(("triage", args)))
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


def test_fuzz_rejects_devices_that_the_family_cannot_use(tmp_path, calls, capsys, monkeypatch):
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    assert "python" in usage_error(["fuzz", "--family", "python", "--out", str(tmp_path), "--devices", "cuda"], capsys)
    assert calls == []


def test_fuzz_passes_the_devices_that_the_family_can_use(tmp_path, calls, monkeypatch):
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    assert main(["fuzz", "--family", "python", "--out", str(tmp_path), "--devices", "cpu,cuda"]) == 0
    assert calls[0][1][4] == ("cpu",)


def test_fuzz_passes_the_requested_configurations(tmp_path, calls):
    assert main(["fuzz", "--out", str(tmp_path), "--devices", "cpu", "--configs", "openvino"]) == 0
    assert calls[0][1][-1] == ("openvino",)


def test_fuzz_rejects_an_unknown_configuration(tmp_path, calls, capsys):
    assert "tvm" in usage_error(["fuzz", "--out", str(tmp_path), "--devices", "cpu", "--configs", "tvm"], capsys)
    assert calls == []


def test_fuzz_rejects_configurations_that_no_requested_device_runs(tmp_path, calls, capsys, monkeypatch):
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    argv = ["fuzz", "--out", str(tmp_path), "--devices", "cuda", "--configs", "openvino"]
    assert "openvino" in usage_error(argv, capsys)
    assert calls == []


def test_groups_prints_the_configuration_and_section_of_each_group(tmp_path, monkeypatch, capsys):
    group = {
        "backend": "inductor",
        "config": "inductor-dynamic",
        "kind": "value",
        "section": "args",
        "signature": "add_",
        "count": 2,
        "folders": ["findings/tensor-cpu-7", "findings/tensor-cpu-9"],
    }
    monkeypatch.setattr(cli, "group_findings", lambda run: [group])
    (tmp_path / "results.jsonl").write_text("")
    assert main(["groups", str(tmp_path)]) == 0
    first = capsys.readouterr().out.splitlines()[0].split()
    assert first == ["2", "inductor-dynamic", "value", "args", "findings/tensor-cpu-7"]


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
    assert [f.name for f in folders] == ["check-cpu-mismatch"]
    assert primary_target(json.loads((folders[0] / "verdict.json").read_text())) is not None
    assert json.loads((out / "results.jsonl").read_text())["folder"] == "findings/check-cpu-mismatch"
    assert "torchparity reduce" in capsys.readouterr().out
