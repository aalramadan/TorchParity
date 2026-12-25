import importlib.util

import pytest
import torch

from torchparity.check_program import check_program
from torchparity.compile_configs import Config, resolve_configs
from torchparity.program_loader import Program

PROGRAM = """
import torch

CALLS = 2

def fn(x, y):
    v = x * 2
    return {returned}

def inputs(T):
    return T.randn(3, 4), T.randn(3)
"""

OBJECT_ARGUMENT = """
import torch

class Pair:
    def __init__(self, x, y):
        self.x, self.y = x, y

def fn(pair):
    v = pair.x * 2
    return pair.x[1:].clone(), v[0], v

def inputs(T):
    return (Pair(T.randn(3, 4), T.randn(3)),)
"""


def copying_backend(graph, example_inputs):
    return lambda *args: [out.clone() for out in graph(*args)]


def sharing_backend(graph, example_inputs):
    """Return each output that equals the first input as a tensor over the memory of that input, as OpenVINO does."""

    def run(*args):
        outs = [out.clone() for out in graph(*args)]
        return [torch.from_numpy(args[0].numpy()) if torch.equal(out, args[0]) else out for out in outs]

    return run


def overlapping_backend(graph, example_inputs):
    """Return each output that equals the end of the first input as a tensor over that part of its memory."""

    def run(*args):
        outs = [out.clone() for out in graph(*args)]
        return [torch.from_numpy(args[0].numpy()[1:]) if torch.equal(out, args[0][1:]) else out for out in outs]

    return run


def wrong_backend(graph, example_inputs):
    return lambda *args: [out + 1 for out in graph(*args)]


def paths(returned: str, config: Config) -> list[str]:
    verdict = check_program(Program(PROGRAM.format(returned=returned)), "cpu", [config])
    return [m["path"] for f in verdict.findings for m in f.get("mismatches", [])]


@pytest.mark.parametrize(
    "returned", ["v, v[0], v.t()", "x[0], x.view(-1), v", "y.expand(4, 3), v", "x[1:], v, x[0]", "x[0], x"]
)
def test_a_view_returned_as_a_copy_counts_only_where_the_compiler_keeps_views(returned):
    assert paths(returned, Config("copies", backend=copying_backend))
    assert paths(returned, Config("copies", backend=copying_backend, returns_copies=True)) == []


def test_a_copy_returned_as_the_memory_of_an_input_counts_for_every_compiler():
    found = paths("x.clone(), v[0], v", Config("shares", backend=sharing_backend, returns_copies=True))
    assert any(path.startswith("[2]['probe']") for path in found), found


@pytest.mark.parametrize("arguments", ["(x, y)", "(Pair(x, y),)"])
def test_a_copy_returned_as_a_part_of_an_input_counts_through_the_change_of_the_input(arguments):
    source = OBJECT_ARGUMENT if "Pair" in arguments else PROGRAM.format(returned="x[1:].clone(), v[0], v")
    verdict = check_program(
        Program(source), "cpu", [Config("overlaps", backend=overlapping_backend, returns_copies=True)]
    )
    found = [m["path"] for f in verdict.findings for m in f.get("mismatches", [])]
    assert len(found) == 1 and "['probe']['args'][0]" in found[0], found


def test_a_wrong_value_counts_beside_a_view_returned_as_a_copy():
    found = paths("v, v[0]", Config("wrong", backend=wrong_backend, returns_copies=True))
    assert found and all("['out']" in path for path in found)


@pytest.mark.parametrize(("name", "package"), [("openvino", "openvino"), ("iree", "iree.turbine")])
def test_openvino_and_iree_may_return_a_view_as_a_copy(name, package):
    if importlib.util.find_spec(package.split(".")[0]) is None or importlib.util.find_spec(package) is None:
        pytest.skip(f"needs {package}")
    program = Program(PROGRAM.format(returned="v, v[0]"))
    assert check_program(program, "cpu", resolve_configs([name], "cpu")).status == "ok"
