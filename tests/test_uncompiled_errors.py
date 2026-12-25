import pytest
import torch

from torchparity.check_program import check_program
from torchparity.compare import compare_runs
from torchparity.compile_configs import Config
from torchparity.program_loader import Program
from torchparity.uncompiled_errors import without_uncompiled_errors
from torchparity.value_paths import flatten

EXACT = torch.tensor([1.0, 0.25, 0.7], dtype=torch.float64)
# The kernel of hardsigmoid on the GPU multiplies float64 values by 1/6 as a float32 constant.
KERNEL = EXACT * (1 + 2.98e-8)

HARDSIGMOID = """
import torch
import torch.nn.functional as F

def fn(x):
    return F.hardsigmoid(x)

def inputs(T):
    return (T.randn(64, dtype=torch.float64) * 4,)
"""


def exact_backend(graph, example_inputs):
    return lambda x: [(x / 6 + 0.5).clamp(0, 1)]


def wrong_backend(graph, example_inputs):
    return lambda x: [(x / 6 + 0.5).clamp(0, 1) + 1e-6]


def left(uncompiled, compiled, on_cpu) -> tuple[int, int]:
    """Return how many differences a check finds before and after the float64 run on the CPU."""
    e, c, r = (flatten([value]) for value in (uncompiled, compiled, on_cpu))
    found = compare_runs(e, c, e)
    return len(found), len(without_uncompiled_errors(found, c, r, []))


@pytest.mark.parametrize("form", [lambda t: t, lambda t: float(t[0]), lambda t: torch.complex(t, t)])
def test_a_float64_value_that_the_cpu_gives_as_well_is_no_error_of_the_compiler(form):
    assert left(form(KERNEL), form(EXACT), form(EXACT)) == (1, 0)
    assert left(form(KERNEL), form(EXACT + 1e-6), form(EXACT)) == (1, 1)
    assert left(form(EXACT), form(KERNEL), form(EXACT)) == (1, 1)


def test_a_difference_stays_where_the_cpu_run_gives_no_value():
    e, c = flatten([KERNEL]), flatten([EXACT])
    found = compare_runs(e, c, e)
    assert without_uncompiled_errors(found, c, None, []) == found
    assert without_uncompiled_errors(found, c, flatten([]), []) == found


def test_a_float32_difference_stays():
    e, c = torch.ones(3), torch.full((3,), 1.1)
    assert left(e, c, c.double()) == (1, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_an_imprecise_float64_kernel_of_the_gpu_is_not_blamed_on_the_compiler():
    program = Program(HARDSIGMOID)
    assert check_program(program, "cuda", [Config("exact", backend=exact_backend)]).status == "ok"
    assert check_program(program, "cuda", [Config("wrong", backend=wrong_backend)]).status == "mismatch"
