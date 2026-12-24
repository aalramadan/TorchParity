import contextlib
import http.client
import json
import re
import shutil
import threading
import time
from pathlib import Path

import pytest

from torchparity.gui import server as gui
from torchparity.gui.run_catalog import RunCatalog

RUNS = Path(__file__).parent / "data" / "gui_runs"
IREE = RUNS / "iree-cpu"
NIGHTLY = RUNS / "python-nightly"
VALUE_FINDING = "findings/tensor-cpu-300497"


@contextlib.contextmanager
def served(paths, host="127.0.0.1", allowed_hosts=()):
    """Run a server for the given run folders on a free port until the block ends."""
    server = gui.GuiServer((host, 0), RunCatalog(list(paths)), allowed_hosts)
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="module")
def server():
    with served([IREE, NIGHTLY]) as instance:
        yield instance


def request(server, path, headers=None):
    connection = http.client.HTTPConnection(str(server.server_address[0]), server.server_address[1], timeout=60)
    sent = {"Host": f"localhost:{server.server_address[1]}"} | (headers or {})
    connection.request("GET", path, headers=sent)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response, data


def get_json(server, path):
    response, data = request(server, path)
    assert response.status == 200, data
    return json.loads(data)


def copy_run(source: Path, target: Path) -> Path:
    shutil.copytree(source, target)
    return target


# Security


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("/", "text/html; charset=utf-8"),
        ("/static/app.js", "text/javascript; charset=utf-8"),
        ("/static/style.css", "text/css; charset=utf-8"),
        ("/api/runs", "application/json"),
        ("/api/nothing", "application/json"),
    ],
)
def test_every_answer_carries_its_type_and_the_security_headers(server, path, kind):
    response, _ = request(server, path)
    assert response.getheader("Content-Type") == kind
    assert response.getheader("X-Content-Type-Options") == "nosniff"
    assert response.getheader("Referrer-Policy") == "no-referrer"
    assert response.getheader("Cache-Control") == "no-store"
    policy = response.getheader("Content-Security-Policy")
    assert "default-src 'self'" in policy and "frame-ancestors 'none'" in policy


def test_static_route_serves_every_module_that_the_page_imports(server):
    page = request(server, "/")[1].decode()
    names = set(re.findall(r'static/([a-z0-9-]+\.(?:js|css|svg))"', page))
    pending = [n for n in names if n.endswith(".js")]
    while pending:
        source = request(server, f"/static/{pending.pop()}")[1].decode()
        for name in re.findall(r'from "\./([a-z0-9-]+\.js)"', source):
            if name not in names:
                names.add(name)
                pending.append(name)
    assert {"app.js", "runs.js", "groups.js", "finding.js", "report.js", "builds.js"} <= names
    for name in names:
        assert request(server, f"/static/{name}")[0].status == 200, name


@pytest.mark.parametrize(
    "path",
    [
        "/static/../server.py",
        "/static/..%2fserver.py",
        "/static/%2e%2e/server.py",
        "/static/../../run_folder.py",
        "/static/.hidden.js",
        "/static/server.py",
        "/../../../etc/passwd",
        "/api/finding?run=iree-cpu&folder=findings/../../../../etc/passwd",
        "/api/finding?run=iree-cpu&folder=../iree-cpu/findings/tensor-cpu-300497",
        "/api/finding?run=iree-cpu&folder=findings/tensor-cpu-300497/../tensor-cpu-300005",
        "/api/finding?run=iree-cpu&folder=/etc/passwd",
        "/api/report?run=iree-cpu&folder=workers/w0",
        "/api/report?run=..&folder=findings/tensor-cpu-300497",
    ],
)
def test_paths_outside_the_pages_and_the_finding_folders_are_refused(server, path):
    response, data = request(server, path)
    assert response.status == 404
    assert "root:" not in data.decode() and "import" not in data.decode()


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8766", "", "[evil]", "[::1", "127.0.0.1.evil.example"])
def test_requests_that_name_another_host_are_refused(server, host):
    response, _ = request(server, "/api/runs", headers={"Host": host})
    assert response.status == 403


@pytest.mark.parametrize(
    ("path", "headers", "status"),
    [
        ("/api/runs", {"Origin": "http://evil.example"}, 403),
        ("/api/runs", {"Origin": "http://localhost:1"}, 403),
        ("/api/runs", {"Sec-Fetch-Site": "cross-site"}, 403),
        ("/api/runs", {"Sec-Fetch-Site": "same-site"}, 403),
        ("/api/runs", {"Sec-Fetch-Site": "same-origin"}, 200),
        ("/", {"Sec-Fetch-Site": "cross-site"}, 200),
    ],
)
def test_api_answers_only_its_own_page(server, path, headers, status):
    assert request(server, path, headers=headers)[0].status == status


def test_api_accepts_the_origin_of_its_own_page(server):
    origin = f"http://localhost:{server.server_address[1]}"
    assert request(server, "/api/runs", headers={"Origin": origin})[0].status == 200


def test_server_on_every_address_answers_only_to_known_hosts():
    with served([IREE], "0.0.0.0", ["workstation"]) as instance:
        assert instance.allowed_hosts == {"localhost", "127.0.0.1", "::1", "workstation"}
        assert instance.url == f"http://localhost:{instance.server_address[1]}/"
        foreign = request(instance, "/api/runs", headers={"Host": "evil.example"})[0]
        named = request(instance, "/api/runs", headers={"Host": "workstation:1"})[0]
        assert (foreign.status, named.status) == (403, 200)


def test_server_binds_to_the_loopback_address_by_default():
    assert gui.serve.__defaults__[0] == "127.0.0.1"


def test_server_refuses_writes(server):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
    connection.request("POST", "/api/runs", body=b"{}", headers={"Host": "localhost"})
    assert connection.getresponse().status == 501
    connection.close()


# Routes


@pytest.mark.parametrize(
    ("path", "status", "message"),
    [
        ("/api/groups", 400, "parameter run"),
        ("/api/finding?run=iree-cpu", 400, "parameter folder"),
        ("/api/groups?run=missing", 404, "no run 'missing'"),
        ("/api/finding?run=iree-cpu&folder=findings/tensor-cpu-1", 404, "no finding folder"),
        ("/api/unknown", 404, "no route /api/unknown"),
        ("/api/runs?a=1&&=", 400, "malformed"),
    ],
)
def test_routes_explain_each_bad_request(server, path, status, message):
    response, data = request(server, path)
    assert response.status == status
    assert message in json.loads(data)["error"]


def test_runs_route_counts_the_latest_outcome_of_each_program(server):
    runs = {r["id"]: r for r in get_json(server, "/api/runs")["runs"]}
    assert list(runs) == ["iree-cpu", "python-nightly"]
    iree = runs["iree-cpu"]
    assert iree["counts"] == {"ok": 13, "not-compiled": 11, "mismatch": 4, "error": 1, "crash": 1}
    assert iree["programs"] == 30 and iree["family"] == "tensor"
    assert iree["saved"] == {"findings": 4, "errors": 1, "crashes": 1}
    assert iree["build"]["torch"] == "2.16.0+cu132"
    assert iree["writer"] is None


def test_groups_route_groups_the_reduced_findings_when_triage_wrote_no_groups_json(server):
    data = get_json(server, "/api/groups?run=iree-cpu")
    assert data["source"] == "reduced findings"
    causes = {(g["kind"], g["cause"]) for g in data["groups"]}
    assert ("value out", "log2") in causes and ("type probe", "softmax") in causes
    assert all(g["config"] == "iree" and g["triage"] is None for g in data["groups"])
    folders = [f["folder"] for f in data["findings"]]
    assert folders[0].startswith("findings/") and folders[-1].startswith("crashes/")
    crash = next(f for f in data["findings"] if f["folder"].startswith("crashes/"))
    assert (crash["reduced"], crash["group"]) == (False, None)


def test_groups_route_reads_groups_json_with_the_triage_of_each_group(server):
    data = get_json(server, "/api/groups?run=python-nightly")
    assert data["source"] == "groups.json"
    known = next(g for g in data["groups"] if g["bug"])
    assert (known["bug"], known["cause"]) == ("max-int-float", "min")
    assert known["triage"] == {"reproduced": "3 of 3", "component": "Dynamo"}


def test_groups_of_older_runs_name_their_stage_and_cause(tmp_path):
    run = copy_run(NIGHTLY, tmp_path / "older")
    groups = json.loads((run / "groups.json").read_text())
    for g in groups:
        g["backend"], g["signature"] = g.pop("stage"), g.pop("cause")
    (run / "groups.json").write_text(json.dumps(groups))
    page = RunCatalog([run]).groups_page("older")
    assert page["groups"][0]["stage"] == "Dynamo" and page["groups"][0]["cause"] == "Tuple"


def test_finding_route_reads_the_values_from_the_text_of_an_older_verdict(server):
    data = get_json(server, f"/api/finding?run=iree-cpu&folder={VALUE_FINDING}")
    (finding,) = data["differences"]
    (m,) = finding["mismatches"]
    assert finding["config"] == "iree"
    assert m["source"] == "detail"
    assert (m["uncompiled"], m["compiled"], m["float64"]) == ("-32", "-31.4150372", "-31.9778339")
    assert (m["count"], m["total"], m["index"], m["error"], m["allowed"]) == (1, 32, "(19,)", "0.563", "0.107")


def test_finding_route_takes_the_structured_fields_of_a_newer_verdict(tmp_path):
    run = copy_run(IREE, tmp_path / "newer")
    path = run / VALUE_FINDING / "verdict.json"
    verdict = json.loads(path.read_text())
    mismatch = verdict["findings"][0]["mismatches"][0]
    fields = {"count": 2, "total": 32, "index": [19], "uncompiled": -32.0, "compiled": float("nan"), "float64": -31.9}
    mismatch.update(fields | {"error": 0.5, "allowed": 0.1, "detail": "two elements differ"})
    path.write_text(json.dumps(verdict))
    with served([run]) as instance:
        data = get_json(instance, f"/api/finding?run=newer&folder={VALUE_FINDING}")
    m = data["differences"][0]["mismatches"][0]
    assert m["source"] == "fields"
    assert (m["count"], m["index"], m["uncompiled"], m["compiled"], m["float64"]) == (2, [19], -32.0, "nan", -31.9)
    assert (m["error"], m["allowed"], m["detail"]) == (0.5, 0.1, "two elements differ")


def test_finding_route_sets_the_program_beside_its_reduced_form(server):
    data = get_json(server, f"/api/finding?run=iree-cpu&folder={VALUE_FINDING}")
    rows = data["source_diff"]
    assert {r["state"] for r in rows} >= {"same", "removed", "changed"}
    left = [r["left_text"] for r in rows if r["left"] is not None]
    right = [r["right_text"] for r in rows if r["right"] is not None]
    assert left == data["program"].splitlines() and right == data["reduced"].splitlines()
    assert data["group"]["cause"] == "log2"
    assert data["report_folder"] == VALUE_FINDING


def test_finding_route_gives_the_triage_of_each_configuration_and_build(server):
    data = get_json(server, "/api/finding?run=python-nightly&folder=crashes/python-cpu-8804")
    triage = data["triage"]
    assert triage["reproduced"] == "3 of 3" and triage["component"] == "Dynamo"
    assert [c["name"] for c in triage["configs"]] == ["eager", "aot_eager", "aot_eager_decomp_partition", "inductor"]
    assert triage["builds"] == [
        {"name": "nightly", "torch": "2.17.0.dev20261223+cu132", "status": "crash", "shows": True}
    ]
    assert data["crash"]["frames"] and data["status"] == "crash"


def test_finding_without_reduction_has_no_source_diff(server):
    data = get_json(server, "/api/finding?run=iree-cpu&folder=crashes/tensor-cpu-300427")
    assert data["reduced"] is None and data["source_diff"] is None and data["triage"] is None


def test_report_route_gives_the_draft_and_its_script(server):
    data = get_json(server, f"/api/report?run=iree-cpu&folder={VALUE_FINDING}")
    assert data["report"].startswith("# [iree] `log2`")
    assert "def run(compiled)" in data["script"]


def test_report_route_names_the_command_that_writes_a_missing_draft(server):
    data = get_json(server, "/api/report?run=python-nightly&folder=crashes/python-cpu-8804")
    assert data["report"] is None
    assert data["command"] == f"torchparity report {NIGHTLY.resolve() / 'crashes/python-cpu-8804'}"


def test_report_of_a_duplicate_comes_from_the_first_folder_of_its_group(tmp_path):
    run = copy_run(NIGHTLY, tmp_path / "grouped")
    first = run / "findings/python-cpu-16288"
    (first / "report.md").write_text("# the draft of the group\n")
    groups = json.loads((run / "groups.json").read_text())
    groups[0]["folders"].append("findings/python-cpu-13581")
    (run / "groups.json").write_text(json.dumps(groups))
    with served([run]) as instance:
        page = get_json(instance, "/api/report?run=grouped&folder=findings/python-cpu-13581")
    assert page["report"] == "# the draft of the group\n"
    assert page["report_folder"] == "findings/python-cpu-16288"


def test_builds_route_gives_one_row_per_bug_and_one_column_per_build(server):
    data = get_json(server, "/api/builds")
    labels = [c["label"] for c in data["columns"]]
    assert labels == ["PyTorch 2.16.0+cu132", "nightly 2.17.0.dev20261223+cu132"]
    rows = {b["id"]: b for b in data["bugs"]}
    assert len(rows) == len(data["bugs"]) >= 15
    probe, nightly = (c["key"] for c in data["columns"])
    assert rows["max-int-float"]["states"] == {probe: "present", nightly: "present"}
    assert rows["max-int-float"]["found"] == [
        {"run": "python-nightly", "folder": "findings/python-cpu-13581", "count": 1}
    ]
    assert rows["as-strided-offset"]["states"] == {probe: "present"}


def test_two_runs_with_the_same_folder_name_get_distinct_ids(tmp_path):
    first = copy_run(IREE, tmp_path / "a" / "run")
    second = copy_run(IREE, tmp_path / "b" / "run")
    assert list(RunCatalog([first, second]).runs) == ["run", "run-2"]


def test_a_folder_without_results_is_no_run(tmp_path):
    with pytest.raises(ValueError, match="no run folder with results.jsonl"):
        RunCatalog([tmp_path])


def test_json_answers_carry_nan_and_infinity_as_text():
    assert gui.json_safe({"a": [float("nan"), float("-inf"), 1.5]}) == {"a": ["nan", "-inf", 1.5]}


@pytest.fixture
def run_with_links(tmp_path):
    """Return a run whose finding folders, files, records, and groups name places outside of it."""
    run = copy_run(IREE, tmp_path / "run")
    outside = tmp_path / "outside"
    shutil.copytree(run / VALUE_FINDING, outside)
    (outside / "report.md").write_text("SECRET")
    (outside / "triage.json").write_text(json.dumps({"reproduced": "SECRET", "builds": {"SECRET": {}}}))
    (run / "findings" / "linked").symlink_to(outside)
    inside = run / "findings" / "tensor-cpu-300005" / "program.py"
    inside.unlink()
    inside.symlink_to("/etc/passwd")
    named = ["../outside", "findings/linked", "findings/tensor-cpu-300005", str(outside), 7]
    with (run / "results.jsonl").open("a") as results:
        for seed, folder in enumerate(named):
            record = {"family": "x", "seed": seed, "device": "cpu", "status": "mismatch", "folder": folder}
            results.write(json.dumps(record) + "\n")
    groups = [{"stage": "Dynamo", "kind": "x", "count": 1, "bug": "format-spec", "folders": [name]} for name in named]
    (run / "groups.json").write_text(json.dumps([*groups, {"folders": 7}]))
    return run


def test_links_and_names_that_leave_the_run_folder_are_never_followed(run_with_links):
    with served([run_with_links]) as server:
        for route in ("/api/runs", "/api/groups?run=run", "/api/builds"):
            assert "SECRET" not in json.dumps(get_json(server, route))
        folders = [f["folder"] for f in get_json(server, "/api/groups?run=run")["findings"]]
        assert VALUE_FINDING in folders and not {"findings/linked", "findings/tensor-cpu-300005"} & set(folders)
        for folder in ("findings/linked", "findings/tensor-cpu-300005"):
            for route in ("finding", "report"):
                response, data = request(server, f"/api/{route}?run=run&folder={folder}")
                assert response.status == 404 and b"root:" not in data


def test_a_huge_program_is_cut_and_answered_in_a_moment(tmp_path):
    run = copy_run(IREE, tmp_path / "run")
    for name in ("program.py", "reduced.py"):
        (run / VALUE_FINDING / name).write_text("x = 1\n" * 40_000)
    start = time.time()
    with served([run]) as server:
        finding = get_json(server, f"/api/finding?run=run&folder={VALUE_FINDING}")
    assert len(finding["program"]) < 300_000 and "cut" in finding["program"][-100:]
    assert time.time() - start < 10


def test_a_refused_host_name_comes_with_the_option_that_allows_it(server):
    response, data = request(server, "/", {"Host": "box.example:8766"})
    assert response.status == 403 and "--allow-host" in json.loads(data)["error"]
