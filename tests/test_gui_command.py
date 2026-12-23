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
