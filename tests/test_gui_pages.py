import functools
import http.server
import json
import shutil
import threading

import pytest
from test_gui_server import IREE, NIGHTLY, VALUE_FINDING, served

from torchparity.gui.static_export import export_pages
from torchparity.inductor_bisect import cause

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect


@pytest.fixture(scope="module")
def browser():
    """Return a headless Chromium, or skip when Playwright or its browser is missing."""
    with playwright.sync_playwright() as driver:
        try:
            instance = driver.chromium.launch()
        except playwright.Error as error:
            pytest.skip(f"no browser for Playwright ({error.message.splitlines()[0]})")
        yield instance
        instance.close()


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs")
    return [shutil.copytree(IREE, folder / "iree-cpu"), shutil.copytree(NIGHTLY, folder / "python-nightly")]


@pytest.fixture(scope="module")
def url(runs):
    with served(runs) as server:
        yield f"http://localhost:{server.server_address[1]}/"


@pytest.fixture
def page(browser, url):
    """Return a page of the interface, and fail the test on any error of its scripts or its console."""
    context = browser.new_context(viewport={"width": 1500, "height": 1000})
    context.grant_permissions(["clipboard-read", "clipboard-write"], origin=url.rstrip("/"))
    tab = context.new_page()
    errors = []
    tab.on("pageerror", lambda error: errors.append(str(error)))
    tab.on("console", lambda message: message.type == "error" and errors.append(message.text))
    tab.base = url
    yield tab
    context.close()
    assert errors == []


def open_page(page, route: str):
    page.goto(page.base + route)
    page.wait_for_selector('#page[data-ready="true"]')
    expect(page.locator("#banner")).to_be_hidden()


def test_runs_page_lists_each_run_with_its_counts_by_status(page):
    open_page(page, "#/runs")
    rows = page.locator("table.runs tbody tr")
    expect(rows).to_have_count(2)
    expect(rows.first).to_contain_text("iree-cpu")
    expect(rows.first.locator(".tag.critical").first).to_have_text("mismatch 4")
    expect(rows.first).to_contain_text("4 findings, 1 error, 1 crash")
    expect(page.locator("#tab-runs")).to_have_attribute("aria-current", "page")


def test_runs_page_follows_lines_that_a_running_campaign_appends(page, runs):
    open_page(page, "#/runs")
    first = page.locator("table.runs tbody tr").first
    expect(first.locator("td").nth(4)).to_have_text("30")
    record = {"family": "tensor", "seed": 999999, "device": "cpu", "status": "timeout", "folder": None}
    with (runs[0] / "results.jsonl").open("a") as results:
        results.write(json.dumps(record) + "\n")
    try:
        expect(first.locator("td").nth(4)).to_have_text("31", timeout=10000)
        expect(first).to_contain_text("timeout 1")
    finally:
        lines = (runs[0] / "results.jsonl").read_text().splitlines()[:-1]
        (runs[0] / "results.jsonl").write_text("\n".join(lines) + "\n")


def test_groups_page_lists_the_groups_and_opens_the_first_finding_of_one(page):
    open_page(page, "#/runs")
    page.get_by_role("link", name="python-nightly").click()
    page.wait_for_selector('#page[data-page="groups"][data-ready="true"]')
    groups = page.locator("table.groups tbody tr")
    expect(groups).to_have_count(3)
    known = groups.filter(has_text="max-int-float")
    expect(known).to_contain_text("repeats 3 of 3, first in Dynamo")
    known.get_by_role("link", name="findings/python-cpu-13581").click()
    page.wait_for_selector('#page[data-page="finding"][data-ready="true"]')
    expect(page.locator("#context")).to_have_text("python-nightly / findings/python-cpu-13581")


def test_groups_page_switches_runs_with_its_picker(page):
    open_page(page, "#/groups/python-nightly")
    page.get_by_label("Run").select_option("iree-cpu")
    page.wait_for_url("**#/groups/iree-cpu")
    page.wait_for_selector('#page[data-ready="true"]')
    expect(page.locator("table.groups")).to_contain_text("log2")
    expect(page.locator("table.findings tbody tr")).to_have_count(6)


def test_finding_page_sets_the_three_values_side_by_side_and_the_reduction_beside_the_program(page):
    open_page(page, f"#/finding/iree-cpu/{VALUE_FINDING}")
    values = page.locator("table.values tbody tr").first.locator("td")
    expect(values.nth(3)).to_have_text("-32")
    expect(values.nth(4)).to_have_text("-31.4150372")
    expect(values.nth(5)).to_have_text("-31.9778339")
    expect(values.nth(6)).to_have_text("0.563 (allowed 0.107)")
    expect(page.locator("table.values")).to_contain_text("read from the text")
    expect(page.locator("table.diff tr.removed").first).to_be_visible()
    expect(page.locator("table.diff thead")).to_contain_text("reduced.py")


@pytest.mark.parametrize(
    ("fields", "texts"),
    [
        (
            {"count": 1, "total": 1, "index": [], "uncompiled": -0.0, "compiled": 0.0, "float64": -0.0},
            ["-", "-0", "0", "-0"],
        ),
        (
            {"dtype": "float32", "uncompiled": 0.10000000149011612, "compiled": 0.25, "float64": 0.1, "index": [1, 2]},
            ["at (1, 2)", "0.100000001", "0.25", "0.1"],
        ),
    ],
)
def test_finding_page_writes_a_number_with_its_sign_and_the_digits_of_its_dtype(browser, tmp_path, fields, texts):
    run = shutil.copytree(IREE, tmp_path / "iree-cpu")
    path = run / VALUE_FINDING / "verdict.json"
    verdict = json.loads(path.read_text())
    verdict["findings"][0]["mismatches"][0].update(fields)
    path.write_text(json.dumps(verdict))
    context = browser.new_context()
    with served([run]) as server:
        tab = context.new_page()
        tab.goto(f"http://localhost:{server.server_address[1]}/#/finding/iree-cpu/{VALUE_FINDING}")
        cells = tab.locator("table.values tbody tr").first.locator("td")
        for position, text in enumerate(texts, start=2):
            expect(cells.nth(position)).to_have_text(text)
    context.close()


def test_finding_page_gives_the_triage_of_each_configuration_and_build(page):
    open_page(page, "#/finding/python-nightly/crashes/python-cpu-8804")
    triage = page.locator("section.panel", has=page.get_by_role("heading", name="Triage"))
    expect(triage).to_contain_text("3 of 3")
    expect(triage.locator("tr", has_text="aot_eager_decomp_partition")).to_contain_text("shows it")
    expect(triage.locator("tr", has_text="nightly")).to_contain_text("2.17.0.dev20261223+cu132")


def test_finding_page_names_the_cause_inside_inductor(page, runs):
    file = runs[1] / "findings" / "python-cpu-16288" / "triage.json"
    named = cause("post_grad_passes", 3, "remove_noop_ops")
    file.write_text(json.dumps({**json.loads(file.read_text()), "inductor_cause": named, "options_needed": []}))
    open_page(page, "#/finding/python-nightly/findings/python-cpu-16288")
    triage = page.locator("section.panel", has=page.get_by_role("heading", name="Triage"))
    expect(triage).to_contain_text(
        "Bisection of Inductor: the difference starts with the pass remove_noop_ops (number 3 of post_grad_passes)."
    )
    expect(triage).to_contain_text(
        "Drawn options of Inductor: Inductor shows the difference without the drawn options too."
    )


def test_finding_page_folds_a_long_stretch_of_removed_lines_until_asked(page):
    open_page(page, "#/finding/python-nightly/crashes/python-cpu-8804")
    fold = page.locator("table.diff tr.fold button").first
    expect(fold).to_have_text("Show 176 removed lines")
    shown = page.locator("table.diff tbody tr").count()
    fold.click()
    expect(page.locator("table.diff tbody tr")).to_have_count(shown + 175)


def test_report_page_copies_the_draft(page):
    open_page(page, f"#/report/iree-cpu/{VALUE_FINDING}")
    draft = page.locator("#draft")
    expect(draft).to_have_value(IREE.joinpath(VALUE_FINDING, "report.md").read_text())
    page.locator("#copy-draft").click()
    expect(page.locator(".copied")).to_have_text("Copied")
    assert page.evaluate("navigator.clipboard.readText()") == draft.input_value()


def test_report_page_names_the_command_for_a_finding_without_a_draft(page):
    open_page(page, "#/report/python-nightly/crashes/python-cpu-8804")
    expect(page.locator("#page")).to_contain_text("torchparity report")
    expect(page.locator("#copy-draft")).to_have_count(0)


def test_builds_page_gives_one_row_per_bug_and_one_column_per_build(page):
    open_page(page, "#/builds")
    headings = page.locator("table.builds thead th")
    expect(headings.nth(3)).to_have_text("PyTorch 2.16.0+cu132")
    expect(headings.nth(4)).to_have_text("nightly 2.17.0.dev20261223+cu132")
    row = page.locator("table.builds tbody tr", has_text="max-int-float")
    expect(row.locator(".tag.critical")).to_have_count(2)
    expect(row.get_by_role("link", name="python-nightly: findings/python-cpu-13581")).to_be_visible()


def test_an_unknown_finding_shows_the_reason_in_the_banner(browser, url):
    context = browser.new_context()
    tab = context.new_page()
    tab.goto(url + "#/finding/iree-cpu/findings/tensor-cpu-1")
    expect(tab.locator("#banner")).to_contain_text("no finding folder")
    context.close()


class QuietFiles(http.server.SimpleHTTPRequestHandler):
    """A plain static file server, as GitHub Pages is one, that keeps the test output clean."""

    def log_message(self, format, *args):
        pass


@pytest.fixture(scope="module")
def exported_url(runs, tmp_path_factory):
    """Return the address of the exported pages behind a plain static file server."""
    out = tmp_path_factory.mktemp("site") / "pages"
    export_pages(runs, out)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(QuietFiles, directory=str(out)))
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/index.html"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    ("route", "text"),
    [
        ("#/runs", "4 findings, 1 error, 1 crash"),
        ("#/groups/python-nightly", "max-int-float"),
        (f"#/finding/iree-cpu/{VALUE_FINDING}", "-31.9778339"),
        ("#/report/iree-cpu/findings/tensor-cpu-300005", "Copy the draft"),
        ("#/builds", "nightly 2.17.0.dev20261223+cu132"),
    ],
)
def test_exported_pages_work_without_the_server_of_torchparity(page, exported_url, route, text):
    page.base = exported_url
    open_page(page, route)
    expect(page.locator("#page")).to_contain_text(text)


def test_the_page_loads_nothing_from_another_host(browser, url):
    context = browser.new_context()
    tab = context.new_page()
    hosts = set()
    tab.on("request", lambda request: hosts.add(request.url.split("/")[2]))
    for route in ("#/runs", "#/groups/iree-cpu", f"#/finding/iree-cpu/{VALUE_FINDING}", "#/builds"):
        tab.goto(url + route)
        tab.wait_for_selector('#page[data-ready="true"]')
    context.close()
    assert hosts == {url.split("/")[2]}


def test_a_damaged_address_shows_the_reason_in_the_banner(browser, url):
    context = browser.new_context()
    tab = context.new_page()
    tab.goto(url + "#/groups/%E0%A4%A")
    expect(tab.locator("#banner")).to_contain_text("address")
    context.close()


def test_the_focus_on_a_run_stays_while_the_page_follows_a_running_campaign(page, runs):
    open_page(page, "#/runs")
    link = page.locator("table.runs a").nth(1)
    link.focus()
    count = page.locator("table.runs tbody tr").nth(1).locator("td").nth(4)
    before = int(count.inner_text())
    record = {"family": "python", "seed": 888888, "device": "cpu", "status": "ok", "folder": None}
    with (runs[1] / "results.jsonl").open("a") as results:
        results.write(json.dumps(record) + "\n")
    expect(count).to_have_text(str(before + 1), timeout=10000)
    expect(link).to_be_focused()


@pytest.mark.parametrize("route", ["#/runs", "#/groups/iree-cpu", f"#/finding/iree-cpu/{VALUE_FINDING}", "#/builds"])
def test_a_page_fits_a_phone(browser, url, route):
    context = browser.new_context(viewport={"width": 390, "height": 800})
    tab = context.new_page()
    tab.goto(url + route)
    tab.wait_for_selector('#page[data-ready="true"]')
    assert tab.evaluate("document.documentElement.scrollWidth") <= 390
    context.close()


def test_a_stopped_server_shows_what_to_do_in_the_banner(browser, runs):
    context = browser.new_context()
    tab = context.new_page()
    with served(runs) as server:
        tab.goto(f"http://localhost:{server.server_address[1]}/#/runs")
        tab.wait_for_selector('#page[data-ready="true"]')
    tab.goto(tab.url.replace("#/runs", "#/builds"))
    expect(tab.locator("#banner")).to_contain_text("start torchparity gui again")
    context.close()
