import json
from pathlib import Path

import pytest

from torchparity import found_bugs
from torchparity.check_program import check_program
from torchparity.compile_configs import resolve_configs
from torchparity.found_bugs import FOUND_BUGS, GONE, PRESENT, UNCLEAR, finding_facts, matching_bug, probe_states
from torchparity.program_loader import Program

LABELED = json.loads((Path(__file__).parent / "data" / "labeled_findings.json").read_text())


def test_signatures_label_each_hand_labeled_finding_of_two_runs_and_swallow_none():
    wrong = []
    for row in LABELED:
        bug = matching_bug(row["verdict"], row["reduced"])
        if (bug.id if bug else None) != row["bug"]:
            wrong.append((row["finding"], bug.id if bug else None, row["bug"]))
    assert len(LABELED) == 77 and wrong == []


def test_the_name_of_a_drawn_option_does_not_match_the_bug_of_dynamic_shapes():
    bug = next(bug for bug in FOUND_BUGS if bug.id == "strided-flatten-dynamic")
    mismatch = {"path": "[0]['out'][0]", "kind": "value", "severity": "gross", "detail": "differs"}
    for config, found in (("inductor-dynamic", bug), ("inductor-options:cpp.dynamic_threads=True", None)):
        flagged = {"config": config, "kind": "mismatch", "severity": "gross", "mismatches": [mismatch]}
        verdict = {"status": "mismatch", "device": "cpu", "findings": [flagged]}
        assert matching_bug(verdict, bug.probe) == found


def test_every_found_bug_has_a_unique_id_a_title_and_a_probe():
    assert len({bug.id for bug in FOUND_BUGS}) == len(FOUND_BUGS) == 15
    assert all(bug.title and "def " in bug.probe for bug in FOUND_BUGS)
    issues = [bug.issue for bug in FOUND_BUGS if bug.issue]
    assert len(set(issues)) == len(issues) == 13
    assert all(issue.startswith("https://github.com/pytorch/pytorch/issues/") for issue in issues)


@pytest.mark.parametrize("bug", [b for b in FOUND_BUGS if b.config == "eager"], ids=lambda b: b.id)
def test_probe_either_shows_its_own_signature_or_passes(bug):
    verdict = check_program(Program(bug.probe), "cpu", resolve_configs([bug.config], "cpu")).to_dict()
    facts = finding_facts(verdict, bug.probe)
    assert verdict["status"] == "ok" or (facts is not None and bug.matches(facts))


def test_probe_states_tell_present_gone_and_unclear(monkeypatch):
    bugs = FOUND_BUGS[:3]
    difference = {"path": "[0]['out'][1]", "kind": "python", "severity": "gross"}
    difference["detail"] = "uncompiled '1010', compiled '10'"
    flagged = {"config": "eager", "kind": "mismatch", "severity": "gross", "mismatches": [difference]}
    shows = {"status": "mismatch", "verdict": {"status": "mismatch", "device": "cpu", "findings": [flagged]}}
    answers = [shows, {"status": "ok", "verdict": {"status": "ok", "findings": []}}, {"status": "invalid"}]

    def fake_child(items, python_path="", timeout=600.0):
        return {"torch": "test"}, [answers[[b.probe for b in bugs].index(item["source"])] for item in items]

    monkeypatch.setattr(found_bugs, "check_in_child", fake_child)
    build, states = probe_states(bugs, workers=2)
    assert build == {"torch": "test"}
    assert states == {bugs[0].id: PRESENT, bugs[1].id: GONE, bugs[2].id: UNCLEAR}
