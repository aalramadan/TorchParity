import json
from pathlib import Path

import pytest
from test_gui_server import IREE, NIGHTLY, VALUE_FINDING

from torchparity.cli import main
from torchparity.gui.server import STATIC
from torchparity.gui.static_export import STATIC_MARK, export_pages

SAMPLE_RUNS = sorted((Path(__file__).parent.parent / "examples" / "sample_runs").iterdir())


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("site") / "pages"
    count = export_pages([IREE, NIGHTLY], out)
    return out, count


def test_export_writes_one_json_file_per_answer_of_the_api(exported):
    out, count = exported
    files = sorted(str(p.relative_to(out / "data")) for p in (out / "data").rglob("*.json"))
    assert len(files) == count == 2 + 2 + 2 * (6 + 3)
    assert {"runs.json", "builds.json", "groups/iree-cpu.json", "groups/python-nightly.json"} <= set(files)
    assert f"finding/iree-cpu/{VALUE_FINDING}.json" in files
    assert "report/python-nightly/crashes/python-cpu-8804.json" in files
    finding = json.loads((out / "data" / f"finding/iree-cpu/{VALUE_FINDING}.json").read_text())
    assert finding["differences"][0]["mismatches"][0]["float64"] == "-31.9778339"


def test_export_marks_its_page_as_static_and_copies_every_static_file(exported):
    out, _ = exported
    assert STATIC_MARK in (out / "index.html").read_text()
    assert {"app.js", "api.js", "style.css", "icon.svg", "finding.js"} <= {p.name for p in (out / "static").iterdir()}


def test_exported_page_says_what_it_shows_and_links_to_the_project(exported):
    out, _ = exported
    page = (out / "index.html").read_text()
    assert page.count('<footer class="about">') == 1
    assert "Saved runs of" in page and 'href="https://github.com/aalramadan/TorchParity"' in page
    assert "about" not in (STATIC / "index.html").read_text()


def test_export_names_each_run_by_its_folder_name_in_place_of_its_absolute_path(exported):
    out, _ = exported
    for path in (out / "data").rglob("*.json"):
        text = path.read_text()
        assert str(IREE.resolve()) not in text and str(NIGHTLY.resolve()) not in text, path
    report = json.loads((out / "data/report/python-nightly/crashes/python-cpu-8804.json").read_text())
    assert report["command"] == "torchparity report python-nightly/crashes/python-cpu-8804"


def test_export_refuses_a_folder_that_holds_files(tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(ValueError, match="not an empty folder"):
        export_pages([IREE], tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["keep.txt"]


def test_gui_export_writes_the_pages_and_names_a_static_server(tmp_path, capsys):
    assert main(["gui", "--export", str(tmp_path / "site"), str(IREE)]) == 0
    assert (tmp_path / "site" / "data" / "runs.json").is_file()
    assert "python -m http.server --directory" in capsys.readouterr().out


def test_the_sample_runs_of_the_demo_export_with_each_group_and_its_reduced_program(tmp_path):
    export_pages(SAMPLE_RUNS, tmp_path / "site")
    data = tmp_path / "site" / "data"
    runs = json.loads((data / "runs.json").read_text())["runs"]
    assert [run["id"] for run in runs] == ["python-programs", "tensor-programs"]
    for run in runs:
        groups = json.loads((data / "groups" / f"{run['id']}.json").read_text())["groups"]
        assert len(groups) >= 8
        for group in groups:
            finding = json.loads((data / "finding" / run["id"] / f"{group['folders'][0]}.json").read_text())
            assert finding["reduced"].count("\n") < finding["program"].count("\n")
