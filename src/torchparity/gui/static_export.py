import json
import shutil
from pathlib import Path

from torchparity.gui.builds_table import builds_page
from torchparity.gui.finding_view import finding_page, report_page
from torchparity.gui.run_catalog import RunCatalog
from torchparity.gui.server import STATIC, STATIC_NAME, json_safe

STATIC_MARK = '<meta name="torchparity-pages" content="static" />'
ABOUT = """
    <footer class="about">
      Saved runs of <a href="https://github.com/aalramadan/TorchParity">TorchParity</a>, which finds the
      PyTorch programs whose results change under <code>torch.compile</code>.
    </footer>"""


def export_pages(paths: list[Path], out: Path) -> int:
    """Write the pages and the JSON of the given runs into an empty folder that any static host serves.

    Each answer of the API becomes a file under data/, named as static/api.js asks for it; the absolute
    folder of each run becomes its name. Return the number of JSON files written.
    """
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} is not an empty folder; --export writes into a new or empty folder")
    catalog = RunCatalog(paths)
    places = {str(served.path): served.id for served in catalog.runs.values()}
    answers: dict[str, object] = {"runs": catalog.runs_page(), "builds": builds_page(catalog)}
    for served in catalog.runs.values():
        groups = catalog.groups_page(served.id)
        answers[f"groups/{served.id}"] = groups
        for finding in groups["findings"]:
            folder = finding["folder"]
            answers[f"finding/{served.id}/{folder}"] = finding_page(catalog, served.id, folder)
            answers[f"report/{served.id}/{folder}"] = report_page(catalog, served.id, folder)
    for run in answers["runs"]["runs"]:
        run["writer"] = None
    for name, answer in answers.items():
        path = out / "data" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_without_places(json_safe(answer), places), separators=(",", ":")))
    (out / "static").mkdir(parents=True, exist_ok=True)
    for source in STATIC.iterdir():
        if STATIC_NAME.fullmatch(source.name) and source.name != "index.html":
            shutil.copyfile(source, out / "static" / source.name)
    page = (STATIC / "index.html").read_text()
    page = page.replace('<meta charset="utf-8" />', f'<meta charset="utf-8" />\n    {STATIC_MARK}')
    (out / "index.html").write_text(page.replace("</main>", f"</main>\n{ABOUT}"))
    return len(answers)


def _without_places(value: object, places: dict[str, str]) -> object:
    if isinstance(value, str):
        for place, name in places.items():
            value = value.replace(place, name)
        return value
    if isinstance(value, dict):
        return {key: _without_places(item, places) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_places(item, places) for item in value]
    return value
