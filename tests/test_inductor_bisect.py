from dataclasses import asdict

import pytest
from test_reduce import mismatch_target

from torchparity import inductor_bisect
from torchparity.check_program import Verdict
from torchparity.compile_configs import CONFIGS
from torchparity.inductor_bisect import Bisection, bisect_backend, bisect_in_child, bisect_item, cause, cause_text

INPUTS = """
def inputs(T):
    return (T.randn(8),)
"""

# The program itself breaks a part of Inductor, therefore no fix of PyTorch changes what the bisection finds.
WRONG_LOWERING = (
    """import torch
from torch._inductor.lowering import lowerings

lowerings[torch.ops.aten.sin.default] = lowerings[torch.ops.aten.cos.default]

def fn(a0):
    return ((a0.exp() + 1).neg().sin() * 2,)
"""
    + INPUTS
)

WRONG_PASS = (
    """import torch
from torch._inductor.fx_passes import joint_graph

def swap_sin(graph):
    for node in graph.find_nodes(op="call_function", target=torch.ops.aten.sin.default):
        node.target = torch.ops.aten.cos.default

joint_graph.constant_fold_uniform_value = lambda gm: swap_sin(gm.graph)

def fn(a0):
    return (a0.sin() * 2,)
"""
    + INPUTS
)

WRONG_DECOMPOSITION = (
    """import torch
from torch._inductor.decomposition import decompositions

decompositions[torch.ops.aten.silu.default] = torch.cos

def fn(a0):
    return (torch.nn.functional.silu(a0) * 2,)
"""
    + INPUTS
)

WRONG_WITHOUT_A_SUBSYSTEM = (
    """import torch

def fn(a0):
    if torch.compiler.is_compiling():
        return (a0 + 1,)
    return (a0,)
"""
    + INPUTS
)

NEVER_WRONG = (
    """import torch

def fn(a0):
    return (a0.sin(),)
"""
    + INPUTS
)


def bisected(source: str, **settings) -> dict:
    return bisect_in_child(source, mismatch_target("inductor"), CONFIGS["inductor"], "inductor", **settings)


def test_bisection_names_the_lowering_that_changes_the_result():
    found = bisected(WRONG_LOWERING)
    assert (found["subsystem"], found["text"], found["unsettled"]) == ("lowerings", "sin", None)
    assert found["number"] == 3


def test_bisection_names_the_pass_that_changes_the_result():
    found = bisected(WRONG_PASS)
    assert (found["subsystem"], found["text"]) == ("joint_graph_passes", "constant_fold_uniform_value")


def test_bisection_names_the_decomposition_that_changes_the_result():
    backend = "aot_eager_decomp_partition"
    found = bisect_in_child(WRONG_DECOMPOSITION, mismatch_target("inductor"), CONFIGS[backend], backend)
    assert found["subsystem"] == "decomposition" and "aten.silu" in found["text"] and "<" not in found["text"]


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (WRONG_WITHOUT_A_SUBSYSTEM, inductor_bisect.NO_SUBSYSTEM),
        (NEVER_WRONG, inductor_bisect.NOT_REPEATED),
    ],
    ids=["no-subsystem", "not-repeated"],
)
def test_bisection_that_names_no_cause_says_why(source, reason):
    assert bisected(source) == cause(unsettled=reason)


def test_bisection_beyond_its_time_limit_is_reported_as_such():
    assert bisected(NEVER_WRONG, timeout=0.5) == cause(unsettled="the bisection did not end within 0.5 s")


def bisect_item_of(source: str) -> dict:
    target = asdict(mismatch_target("inductor"))
    item = {"source": source, "device": "cpu", "config": "inductor", "backend": "inductor", "target": target}
    return bisect_item(item)


def test_a_nondeterministic_program_is_reported_as_such(monkeypatch):
    monkeypatch.setattr(Bisection, "gone_with", lambda self: self.gone())
    monkeypatch.setattr(inductor_bisect, "check_program", lambda *args, **kwargs: Verdict("nondeterministic", "cpu"))
    assert bisect_item_of(NEVER_WRONG) == cause(unsettled=inductor_bisect.NONDETERMINISTIC)


def test_a_named_part_that_the_difference_does_not_follow_is_no_cause(monkeypatch):
    found = inductor_bisect.BisectionResult("inductor", "lowerings", 2, "sin")
    monkeypatch.setattr(Bisection, "search", lambda self: found)
    monkeypatch.setattr(Bisection, "gone_with", lambda self, subsystem="", last=0: False)
    assert bisect_item_of(NEVER_WRONG) == cause(unsettled=inductor_bisect.UNSTABLE)
    monkeypatch.setattr(Bisection, "gone_with", lambda self, subsystem="", last=0: bool(subsystem) and last < 2)
    assert bisect_item_of(NEVER_WRONG) == cause("lowerings", 2, "sin")


def test_a_crash_is_not_bisected(monkeypatch):
    monkeypatch.setattr(inductor_bisect, "check_in_child", lambda *args, **kwargs: pytest.fail("a crash was run"))
    target = mismatch_target("inductor", kind="crash:SIGSEGV")
    assert bisect_in_child(NEVER_WRONG, target, CONFIGS["inductor"], "inductor")["unsettled"] == inductor_bisect.CRASHES


def test_only_a_difference_that_the_earlier_stages_lack_is_bisected():
    assert bisect_backend({"eager": False, "aot_eager": False, "inductor": True}) == "inductor"
    assert bisect_backend({"aot_eager_decomp_partition": True, "inductor": True}) == "aot_eager_decomp_partition"
    assert bisect_backend({"aot_eager": True, "inductor": True}) is None
    assert bisect_backend({"eager": False, "openvino": True}) is None


def test_cause_text_names_the_part_or_the_reason():
    assert cause_text(cause("joint_graph_passes", 1, "constant_fold_uniform_value")) == (
        "the difference starts with the pass constant_fold_uniform_value (number 1 of joint_graph_passes)"
    )
    assert cause_text(cause("inductor_layout_optimization", option="layout_optimization=False")) == (
        "the option layout_optimization=False removes the difference"
    )
    assert cause_text(cause(unsettled="the program is nondeterministic")) == (
        "no cause found inside Inductor: the program is nondeterministic"
    )
