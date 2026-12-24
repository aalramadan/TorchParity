import pytest

import torchparity.gui.gui_command as gui_command
from torchparity.cli import main


def test_gui_serves_the_named_runs_on_the_loopback_address_by_default(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(gui_command, "serve", lambda *args: seen.append(args))
    assert main(["gui", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    assert seen == [([tmp_path / "a", tmp_path / "b"], "127.0.0.1", 8766, [], False)]


def test_gui_passes_its_options_to_the_server(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(gui_command, "serve", lambda *args: seen.append(args))
    argv = ["gui", str(tmp_path), "--host", "0.0.0.0", "--port", "0", "--allow-host", "box", "--open"]
    assert main(argv) == 0
    assert seen == [([tmp_path], "0.0.0.0", 0, ["box"], True)]


def test_gui_refuses_a_folder_without_results(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["gui", str(tmp_path)])
    assert exit_info.value.code == 2
    assert "no run folder with results.jsonl" in capsys.readouterr().err


def test_gui_needs_at_least_one_run():
    with pytest.raises(SystemExit) as exit_info:
        main(["gui"])
    assert exit_info.value.code == 2


@pytest.mark.parametrize("port", ["-1", "65536", "http"])
def test_gui_refuses_a_port_that_does_not_exist(port, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["gui", str(tmp_path), "--port", port])
    assert exit_info.value.code == 2
    assert f"{port} is not a port" in capsys.readouterr().err


def test_gui_names_an_address_that_this_machine_does_not_have(tmp_path, capsys):
    (tmp_path / "results.jsonl").write_text("")
    with pytest.raises(SystemExit) as exit_info:
        main(["gui", str(tmp_path), "--host", "192.0.2.1", "--port", "0"])
    assert exit_info.value.code == 2
    assert "cannot listen on 192.0.2.1" in capsys.readouterr().err


def test_gui_names_an_export_folder_that_it_cannot_make(tmp_path, capsys):
    (tmp_path / "results.jsonl").write_text("")
    with pytest.raises(SystemExit) as exit_info:
        main(["gui", str(tmp_path), "--export", str(tmp_path / "results.jsonl" / "site")])
    assert exit_info.value.code == 2
    assert "cannot write" in capsys.readouterr().err
