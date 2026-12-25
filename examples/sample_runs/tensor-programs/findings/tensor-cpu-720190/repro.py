import re
import sys


import torch
import torch.nn.functional as F

def fn(a1, a3):
    v0 = torch.ones((4,), dtype=a1.dtype, device=a1.device) + a1
    v0.fill_(-0.0)
    v3 = F.layer_norm(v0, (4,), a3, None, eps=1e-06)
    return (v3,)

def inputs():
    a1 = torch.tensor([-1.0297021865844727, -0.5007584095001221, 0.2733677327632904, -0.9180999994277954])
    a3 = torch.tensor([2.149122476577759, 1.638906478881836, 1.2827329635620117, -0.5574536323547363])
    return (a1, a3)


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
    return out


uncompiled = run(False)
print("uncompiled result[0]:", uncompiled[0])
compiled = run(True)
print("compiled result[0]:  ", compiled[0])
if differs(uncompiled[0], compiled[0]):
    sys.exit(1)
