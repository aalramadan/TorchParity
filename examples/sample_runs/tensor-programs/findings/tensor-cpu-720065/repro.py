import re
import sys


import torch

def fn(a0):
    v0 = a0.cumprod(0)
    v5 = torch.zeros_like(v0) + v0
    return (v5,)

def inputs():
    a0 = torch.tensor([[-3000.0, float('-inf'), -0.0, 0.3355507552623749, 1.5091218948364258, 2.0819554328918457, 1.7067116498947144, 0.0, -1.0669803619384766, float('nan'), 10000.0, 0.5, 0.32761430740356445, -0.7607071995735168, float('nan'), 0.018486667424440384, 0.8418940901756287], [-0.4000341594219208, -0.22824178636074066, 0.2799549996852875, 0.0732460469007492, -1.0, 0.2822672426700592, -1.0, -0.0, -0.0, 0.7813079357147217, -0.926789402961731, 10000.0, -0.3334478735923767, -0.42882999777793884, 0.23291829228401184, 0.7968871593475342, -0.18484163284301758]])[1:]
    return (a0,)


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
