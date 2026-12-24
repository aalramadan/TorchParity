import sys
from pathlib import Path

import pytest

from torchparity.program_loader import Program, build_target, load_module, unload_module

SOURCE = "COUNT = [0]\n\ndef fn(x):\n    COUNT[0] += 1\n    return x\n"


def test_each_load_runs_the_source_as_a_fresh_registered_module():
    first, second = load_module(Program(SOURCE)), load_module(Program(SOURCE))
    try:
        first.fn(1)
        assert first.COUNT == [1] and second.COUNT == [0]
        assert sys.modules[first.__name__] is first
    finally:
        unload_module(first)
        unload_module(second)
    assert first.__name__ not in sys.modules
    assert not Path(first.__file__ or "").exists()


@pytest.mark.parametrize(("device", "expected"), [(None, "cuda"), ("cpu", "cpu")])
def test_a_program_runs_on_the_device_of_the_run_in_place_of_its_own(device, expected):
    module = load_module(Program('DEVICE = "cuda"\n'), device)
    try:
        assert module.DEVICE == expected
    finally:
        unload_module(module)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def build():\n    return 'built'\n\ndef fn():\n    pass\n", "built"),
        ("def fn():\n    pass\n\nclass Model:\n    pass\n", "fn"),
        ("class Model:\n    pass\n", "Model"),
    ],
)
def test_build_target_takes_build_then_fn_then_model(source, expected):
    module = load_module(Program(source))
    try:
        target = build_target(module)
        name = target if isinstance(target, str) else getattr(target, "__name__", type(target).__name__)
        assert name == expected
    finally:
        unload_module(module)
