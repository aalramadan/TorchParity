import re
import sys


import torch

def fn(a1):
    v0 = a1.cumsum(0)
    v2 = v0 - -0.0
    return (v2, v0)

def inputs():
    a1 = torch.tensor([1.5409960746765137, -0.293428897857666, -2.1787893772125244, 0.5684312582015991]).requires_grad_()
    return (a1,)


def differs(a, b):
    # Values differ beyond rounding, in the sign of a zero, or in their form.
    if type(a) is type(b) is float:
        a, b = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if (a.dtype, a.shape, a.requires_grad) != (b.dtype, b.shape, b.requires_grad):
            return True
        if not (a.is_floating_point() or a.is_complex()):
            return not torch.equal(a, b)
        eps = torch.finfo(a.dtype).eps
        x, y = (torch.view_as_real(t.detach().to(torch.complex128).resolve_conj()) for t in (a, b))
        limit = (8 * eps * torch.minimum(x.abs(), y.abs())).clamp(min=16 * eps)
        near = (x == y) | (x.isnan() & y.isnan()) | ((x - y).abs() <= limit)
        same_sign = (x != 0) | (y != 0) | (x.signbit() == y.signbit())
        return not bool((near & same_sign).all())
    if type(a).__name__ != type(b).__name__:
        return True
    if isinstance(a, dict):
        return [*map(repr, a)] != [*map(repr, b)] or any(map(differs, a.values(), b.values()))
    if isinstance(a, (list, tuple)) or type(a).__name__ == "deque":
        bounds = [getattr(value, "maxlen", None) for value in (a, b)]
        return len(a) != len(b) or bounds[0] != bounds[1] or any(map(differs, a, b))
    if isinstance(a, (set, frozenset)):
        return sorted(map(repr, a)) != sorted(map(repr, b))
    if hasattr(a, "__dict__") and not callable(a):
        return differs(vars(a), vars(b))
    return re.sub(" at 0x[0-9a-f]+", "", repr(a)) != re.sub(" at 0x[0-9a-f]+", "", repr(b))


def run(compiled):
    torch.manual_seed(0)
    f = torch.compile(fn) if compiled else fn
    args = inputs()
    out = f(*args)
    leaves = torch.utils._pytree.tree_leaves((out, args))
    tensors = [t for t in leaves if isinstance(t, torch.Tensor)]
    storages = [(t.numel() and t.untyped_storage().data_ptr()) or -i for i, t in enumerate(tensors)]
    # For each output and input, the position of the first earlier tensor in the same storage.
    sharing = [storages.index(s) if storages.index(s) < i else None for i, s in enumerate(storages)]
    raised = []
    with torch.no_grad():
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor) and (t.is_floating_point() or t.is_complex()):
                try:
                    t.add_(1)
                    raised.append(None)
                except RuntimeError as exc:
                    raised.append(type(exc).__name__)
    return {"storage": sharing, "raised": raised, "args": list(args)}


uncompiled = run(False)
print("uncompiled result['storage'][1]:", uncompiled['storage'][1])
compiled = run(True)
print("compiled result['storage'][1]:  ", compiled['storage'][1])
if differs(uncompiled['storage'][1], compiled['storage'][1]):
    sys.exit(1)
