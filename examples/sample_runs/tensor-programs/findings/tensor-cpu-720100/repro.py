import copy
import re
import sys


import torch
import torch.nn.functional as F

def fn(a0, a1, a2):
    v0 = F.softsign(a0)
    v1 = torch.addcmul(v0, a1, a2, value=0)
    v2 = F.rms_norm(v0, (4097,), None, eps=0.1)
    v3 = torch.roll(a0, -3, 0)
    v4 = torch.cummax(a1, 0).values
    return (v1,)

def inputs():
    a0 = special((4097,), torch.bfloat16, 0.4, 'limits').requires_grad_()
    a1 = special((1,), torch.bfloat16, 0.4, 'limits').requires_grad_()
    a2 = special((4097,), torch.bfloat16, 0.4, 'limits').requires_grad_()
    return (a0, a1, a2)


SPECIAL_VALUES = [0.0, -0.0, 1.0, -1.0, 0.5, -2.5, float('inf'), float('-inf'), float('nan'), 10000.0, -3000.0]


def float_profile(profile: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Return values of a profile for a floating dtype: special values, subnormals, near the limits, or zeros."""
    info = torch.finfo(dtype)
    if profile == "special":
        values = torch.tensor(SPECIAL_VALUES, dtype=torch.float64)
        return values[torch.randint(0, len(SPECIAL_VALUES), shape)]
    signs = torch.where(torch.rand(shape) < 0.5, -1.0, 1.0).double()
    if profile == "subnormal":
        return signs * torch.rand(shape).double() * info.tiny
    if profile == "limits":
        # A quarter to a half of the largest value, so that one doubling still fits the dtype.
        return signs * (0.25 + torch.rand(shape).double() / 4) * info.max
    return signs * 0.0


def special(shape, dtype, p=0.4, profile="special"):
    if dtype.is_floating_point:
        picks = float_profile(profile, shape, dtype)
        chosen = torch.rand(shape) < p
        base = torch.randn(shape).double()
    else:
        info = torch.iinfo(dtype)
        limits = (info.min, info.min + 1, info.max - 1, info.max, 0, 1, max(info.min, -1))
        picks = torch.tensor(limits, dtype=torch.int64)[torch.randint(0, len(limits), shape)]
        chosen = torch.rand(shape) < p
        base = torch.randint(max(info.min, -4), 5, shape)
    return torch.where(chosen, picks, base).to(dtype)


def snap(value, seen=()):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if id(value) in seen:
        return "<cycle>"
    if isinstance(value, dict):
        return {k: snap(v, (*seen, id(value))) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [snap(v, (*seen, id(value))) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    if type(value).__name__ == "deque":
        return type(value)([snap(v, (*seen, id(value))) for v in value], value.maxlen)
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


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
    observed = []
    for make in (inputs,):
        args = make()
        for _ in range(3):
            out = f(*args)
            observed.append({'out': snap(out), 'args': snap(list(args))})
    return observed[0]


uncompiled = run(False)
print("uncompiled result['out'][0]:", uncompiled['out'][0])
compiled = run(True)
print("compiled result['out'][0]:  ", compiled['out'][0])
print("largest difference:", (torch.as_tensor(uncompiled['out'][0]).to(torch.complex128) - torch.as_tensor(compiled['out'][0]).to(torch.complex128)).abs().max().item())
if differs(uncompiled['out'][0], compiled['out'][0]):
    sys.exit(1)
