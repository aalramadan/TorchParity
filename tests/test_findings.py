import json

from test_reduce import InlinePool, use_backend

from torchparity import findings
from torchparity.findings import cluster_key, group_findings, reduce_run, signature

SIN = "import torch\n\ndef fn(a0):\n    v0 = a0.sin()\n    return (v0,)\n\ndef inputs(T):\n    return (T.randn(3),)\n"
COS = SIN.replace("sin", "cos")
RMSE = "RMSE against float64: compiled 0.5, eager 1e-07; largest compiled error 0.4 of the largest magnitude"


def mismatch(path: str, kind: str = "value", detail: str = RMSE, severity: str = "gross") -> dict:
    return {"path": path, "kind": kind, "severity": severity, "detail": detail, "dtype": "float32"}


def verdict(*found: tuple[str, dict]) -> dict:
    return {
        "status": "mismatch",
        "device": "cpu",
        "findings": [
            {"config": config, "kind": "mismatch", "severity": m["severity"], "mismatches": [m]} for config, m in found
        ],
    }


def add_finding(run, name: str, source: str, config: str = "sin_wrong"):
    folder = run / "findings" / name
    folder.mkdir(parents=True)
    (folder / "program.py").write_text(source)
    (folder / "verdict.json").write_text(json.dumps(verdict((config, mismatch("[0]['out'][0]")))))
    return folder


def inline_pool(monkeypatch) -> None:
    monkeypatch.setattr(findings, "WorkerPool", lambda *args, **kwargs: InlinePool())


def test_cluster_key_separates_differences_in_different_sections():
    out = verdict(("inductor", mismatch("[0]['out'][0]")))
    args = verdict(("inductor", mismatch("[0]['args'][1]")))
    assert cluster_key(out) != cluster_key(args)


def test_cluster_key_separates_python_values_of_different_types():
    ints = verdict(("eager", mismatch("[0][1]", "python", "eager 1, compiled 2")))
    floats = verdict(("eager", mismatch("[0][1]", "python", "eager 1.5, compiled 2.5")))
    assert cluster_key(ints) != cluster_key(floats)


def test_cluster_key_follows_the_difference_that_the_reducer_targets():
    precision = mismatch("[0]['out'][0]", severity="precision")
    nonfinite = mismatch("[0]['out'][0]", "nonfinite", "1 of 3 elements differ in NaN or infinity")
    key = cluster_key(verdict(("aot_eager", precision), ("inductor", nonfinite)))
    assert key is not None and key[:2] == ("inductor", "nonfinite")


def test_reduce_run_spends_the_cluster_budget_only_on_reproduced_findings(tmp_path, monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    add_finding(tmp_path, "a-flaky", COS)
    real = add_finding(tmp_path, "b-real", SIN)
    reduce_run(tmp_path, workers=1, per_cluster=1)
    assert json.loads((real / "reduced.json").read_text())["reproduced"]


def test_reduce_run_limit_counts_new_reductions(tmp_path, monkeypatch):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    for name in ("a", "b"):
        add_finding(tmp_path, name, SIN)
    assert [d["folder"] for d in reduce_run(tmp_path, workers=1, limit=1)] == ["a"]
    assert [d["folder"] for d in reduce_run(tmp_path, workers=1, limit=1)] == ["b"]


def test_reduce_run_writes_a_standalone_script_beside_each_reduced_program(tmp_path, monkeypatch, capsys):
    use_backend(monkeypatch, "sin_wrong")
    inline_pool(monkeypatch)
    folder = add_finding(tmp_path, "a", SIN)
    reduce_run(tmp_path, workers=1)
    capsys.readouterr()
    exec(compile((folder / "repro.py").read_text(), "repro.py", "exec"), {"__name__": "__main__"})
    assert "result[0]['out'][0]" in capsys.readouterr().out


def test_group_findings_merge_reductions_that_call_the_same_functions(tmp_path):
    for name, extra in (("a", ""), ("b", "    v1 = a0 + 2\n")):
        folder = add_finding(tmp_path, name, SIN)
        reduced = SIN.replace("    return", extra + "    return")
        (folder / "reduced.py").write_text(reduced)
        record = {"reproduced": True, "config": "sin_wrong", "kind": "value", "signature": signature(reduced)}
        (folder / "reduced.json").write_text(json.dumps(record))
    assert [g["count"] for g in group_findings(tmp_path)] == [2]


def test_group_findings_merge_compile_errors_with_the_same_message_whatever_fn_calls(tmp_path):
    error = "InternalTorchDynamoError: ValueError: Unknown format code 'f' for object of type 'str' (at lazy.py:706)"
    for name, source in (("a", SIN), ("b", COS)):
        folder = tmp_path / "errors" / name
        folder.mkdir(parents=True)
        (folder / "program.py").write_text(source)
        (folder / "reduced.py").write_text(source)
        failed = {
            "status": "error",
            "device": "cpu",
            "findings": [{"config": "eager", "kind": "error", "error": error}],
        }
        (folder / "verdict.json").write_text(json.dumps(failed))
        (folder / "reduced.json").write_text(json.dumps({"reproduced": True}))
    found = group_findings(tmp_path)
    assert [g["count"] for g in found] == [2]
    assert found[0]["signature"]
