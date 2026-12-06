import json
from pathlib import Path

import pytest
import torch

import torchparity.cli as cli
from torchparity.cli import main
from torchparity.found_bugs import FOUND_BUGS
from torchparity.run_folder import RunBusy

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


def test_fuzz_rejects_devices_that_the_family_cannot_use(tmp_path, calls, capsys, monkeypatch):
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    assert "python" in usage_error(["fuzz", "--family", "python", "--out", str(tmp_path), "--devices", "cuda"], capsys)
    assert calls == []


def test_fuzz_passes_the_devices_that_the_family_can_use(tmp_path, calls, monkeypatch):
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    assert main(["fuzz", "--family", "python", "--out", str(tmp_path), "--devices", "cpu,cuda"]) == 0
    assert calls[0][1][4] == ("cpu",)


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
    assert main(["bugs"]) == 0
    out = capsys.readouterr().out
    assert "format-spec" in out and f"{len(FOUND_BUGS)} of {len(FOUND_BUGS)} present on PyTorch 2.15.0" in out


def test_bugs_refuses_a_build_folder_that_does_not_exist(tmp_path, capsys):
    assert "no such folder" in usage_error(["bugs", "--build", f"nightly={tmp_path / 'missing'}"], capsys)


def test_report_refuses_a_folder_that_holds_no_finding(tmp_path, capsys):
    assert "is no finding folder" in usage_error(["report", str(tmp_path)], capsys)


def test_report_names_the_saved_files_and_the_command_that_runs_the_script(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "findings" / "python-cpu-1"
    folder.mkdir(parents=True)
    (folder / "verdict.json").write_text("{}")
    monkeypatch.setattr(cli, "write_report", lambda finding, builds: finding / "report.md")
    assert main(["report", str(folder)]) == 0
    assert capsys.readouterr().out.strip().endswith(f"next: python {folder / 'repro.py'}")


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
    assert lines[-3] == "1 new groups; each command below writes the report of one:"
    assert lines[-1].strip() == f"torchparity report {tmp_path / 'findings/p-1'}"


def test_summary_counts_killed_workers_apart_and_names_the_recheck(tmp_path, capsys):
    record = {"family": "tensor", "seed": 1, "device": "cpu", "status": "killed"}
    (tmp_path / "results.jsonl").write_text(json.dumps(record) + "\n")
    assert main(["summary", str(tmp_path)]) == 0
    assert "killed, likely out of memory: 1; the same fuzz command checks them again" in capsys.readouterr().out
