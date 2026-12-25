import importlib

from torchparity import start


def test_an_interrupt_while_pytorch_loads_ends_with_the_status_of_ctrl_c(monkeypatch):
    def interrupted(name):
        raise KeyboardInterrupt

    monkeypatch.setattr(importlib, "import_module", interrupted)
    assert start.main() == 130


def test_the_command_line_runs_once_pytorch_has_loaded(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["torchparity", "--version"])
    try:
        start.main()
    except SystemExit as stop:
        assert stop.code == 0
    assert capsys.readouterr().out.startswith("torchparity ")
