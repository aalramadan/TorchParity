"""Tells which differences of the alias probe follow from a compiler that returns every view as a copy."""

import re

from torchparity.compare import Mismatch
from torchparity.output_views import same_values
from torchparity.value_paths import Leaf

_PROBE = re.compile(r"\[\d+\]\['probe'\]\['(storage|raised|args)'\](\[\d+\].*)")
_OUTPUTS = re.compile(r"\[\d+\]\['probe'\]\['outputs'\]")
_ARGUMENT = re.compile(r"\[\d+\]\['args'\](\[\d+\].*)")


def without_lost_views(mismatches: list[Mismatch], eager: list[Leaf], compiled: list[Leaf]) -> list[Mismatch]:
    """Return the differences that copies in place of views do not explain, such as memory that only copies share."""
    if not any(_PROBE.fullmatch(m.path) for m in mismatches):
        return mismatches
    before, after = _Probe(eager), _Probe(compiled)
    return [m for m in mismatches if not _explained(m, before, after)]


class _Probe:
    """The alias probe of one run, by the places of its parts, beside the arguments as the last call left them."""

    def __init__(self, leaves: list[Leaf]):
        self.outputs = 0
        self.parts: dict[str, dict[str, Leaf]] = {"storage": {}, "raised": {}, "args": {}}
        self.arguments: dict[str, Leaf] = {}
        for leaf in leaves:
            if match := _PROBE.fullmatch(leaf.path):
                self.parts[match[1]][match[2]] = leaf
            elif match := _ARGUMENT.fullmatch(leaf.path):
                self.arguments[match[1]] = leaf
            elif _OUTPUTS.fullmatch(leaf.path):
                self.outputs = leaf.value
        self.storage = [leaf.value for leaf in self.parts["storage"].values()]

    def owner(self, position: int) -> int:
        """Return the position of the first tensor that shares the storage of the tensor at a position."""
        first = self.storage[position]
        return position if first is None else first

    def changed_apart(self, place: str) -> bool:
        """Return whether the probe changed an argument whose storage no output shares."""
        tensors = [name for name, leaf in self.parts["args"].items() if leaf.kind == "tensor"]
        if place not in tensors or _same(self.arguments.get(place), self.parts["args"][place]):
            return False
        if self.outputs + len(tensors) != len(self.storage):
            return True
        return self.owner(self.outputs + tensors.index(place)) >= self.outputs


def _explained(mismatch: Mismatch, before: _Probe, after: _Probe) -> bool:
    match = _PROBE.fullmatch(mismatch.path)
    if match is None or len(before.storage) != len(after.storage) or match[2] not in after.parts[match[1]]:
        return False
    if match[1] == "raised":
        return after.parts["raised"][match[2]].value is None
    if match[1] == "args":
        return not after.changed_apart(match[2])
    position = int(match[2].strip("[]"))
    return before.owner(after.owner(position)) == before.owner(position)


def _same(a: Leaf | None, b: Leaf) -> bool:
    if a is None or a.kind != "tensor":
        return False
    x, y = a.value.tensor, b.value.tensor
    return x.shape == y.shape and x.dtype == y.dtype and same_values(x, y)
