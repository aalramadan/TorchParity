from torchparity.generators import python_semantics, tensor_programs
from torchparity.program import Program

FAMILIES = {
    "tensor": tensor_programs.generate,
    "python": python_semantics.generate,
}


def generate(family: str, seed: int, device: str) -> Program:
    """Return the program of a family for a seed; the same seed gives the same program."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; known: {', '.join(FAMILIES)}")
    return FAMILIES[family](seed, device)
