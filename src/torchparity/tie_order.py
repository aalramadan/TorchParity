import re

import torch
from torch.utils._python_dispatch import TorchDispatchMode

# The operations that leave the order of equal values open, with the place of dim among their arguments.
PICKS = {
    torch.ops.aten.sort.default: 1,
    torch.ops.aten.sort.stable: 1,
    torch.ops.aten.topk.default: 2,
    torch.ops.aten.kthvalue.default: 2,
    torch.ops.aten.median.dim: 1,
    torch.ops.aten.nanmedian.dim: 1,
    torch.ops.aten.mode.default: 1,
}
PICKING_CALL = re.compile(r"sort\(|topk\(|kthvalue\(|median\(|\bmode\(")


class ReversedTies(TorchDispatchMode):
    """Run each operation that leaves the order of equal values open with that order reversed."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        place = PICKS.get(func)
        if place is None or kwargs.get("stable") or args[0].dim() == 0:
            return func(*args, **kwargs)
        x, *rest = args
        dim = kwargs["dim"] if "dim" in kwargs else rest[place - 1] if len(rest) >= place else -1
        values, indices = func(x.flip(dim), *rest, **kwargs)
        return values, x.shape[dim] - 1 - indices


def may_pick(source: str) -> bool:
    """Return whether a program calls an operation that leaves the order of equal values open."""
    return PICKING_CALL.search(source) is not None
