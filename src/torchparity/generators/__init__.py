from collections.abc import Collection

from torchparity.generators import python_programs, tensor_programs
from torchparity.program_loader import Program
from torchparity.tensor_inputs import tensor_device

FAMILIES = {
    "tensor": tensor_programs.generate,
    "python": python_programs.generate,
}


def generate(family: str, seed: int, device: str, configs: Collection[str] = ()) -> Program:
    """Return the program of a family for a seed; the same seed gives the same program under any configurations."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; known: {', '.join(FAMILIES)}")
    return FAMILIES[family](seed, tensor_device(device, configs))
