"""Tells which float64 differences on the GPU are errors of the uncompiled run, by a float64 run on the CPU."""

from torchparity.compare import Mismatch, compare_leaf
from torchparity.tensor_inputs import TensorSnapshot
from torchparity.value_paths import Leaf


def lies_in_float64(mismatch: Mismatch) -> bool:
    """Return whether a difference lies between numbers of float64, which the float64 run computes the same way."""
    if mismatch.uncompiled is None:
        return False
    return mismatch.dtype in ("float64", "complex128", "")


def without_uncompiled_errors(
    mismatches: list[Mismatch], compiled: list[Leaf], on_cpu: list[Leaf] | None, nudged: list[list[Leaf]]
) -> list[Mismatch]:
    """Return the differences without those in float64 where the CPU gives the value of the compiled run."""
    values = {leaf.path: leaf for leaf in compiled}
    exact = {leaf.path: leaf for leaf in on_cpu or []}
    moved = [{leaf.path: leaf for leaf in run} for run in nudged]

    def compiled_is_right(path: str) -> bool:
        if path not in values or path not in exact:
            return False
        near = [run[path] for run in moved if path in run]
        return compare_leaf(_on_device_of(values[path], exact[path]), values[path], None, nudged=near) is None

    return [m for m in mismatches if not (lies_in_float64(m) and compiled_is_right(m.path))]


def _on_device_of(compiled: Leaf, exact: Leaf) -> Leaf:
    if compiled.kind != "tensor" or exact.kind != "tensor":
        return exact
    e = exact.value
    return Leaf(exact.path, "tensor", TensorSnapshot(e.tensor, e.requires_grad, e.type_name, compiled.value.device))
