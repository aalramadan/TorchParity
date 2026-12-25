import copy
import re
import sys


import torch
import torch.nn.functional as F
DEVICE = 'cpu'
CALLS = 1

class Model(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.ln1 = torch.nn.LayerNorm(12, elementwise_affine=True)
        self.register_buffer('s4', torch.zeros(6))

    def forward(self, a0, a3, a4, a7):
        return fn(self, a0, a3, a4, a7)

def build():
    return Model().to(DEVICE, torch.float32)

def fn(m, a0, a3, a4, a7):
    v0 = m.ln1(a0)
    v1 = F.glu(v0, -1)
    v2 = torch.maximum(a4, a4)
    v0[3:, ...] += -2
    torch._dynamo.graph_break()
    v3 = v1 - m.s4
    v4 = a7.flip(-1)
    v5 = v0 * v0
    v6 = torch.add(v0, a3, alpha=0.5)
    return (v6,)

def inputs():
    a0 = torch.randn((7, 12, 2)).requires_grad_().transpose(-1, -2)
    a3 = torch.randn((1, 2, 12)).requires_grad_()
    a4 = torch.rand((2, 2)) < 0.5
    a7 = torch.rand((7, 2, 12)) < 0.5
    return (a0, a3, a4, a7)

def scenario(f):
    args = inputs()
    observed = [snap(f(*args)) for _ in range(CALLS)]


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
    f = torch.compile(build(), backend='aot_eager') if compiled else build()
    return scenario(f)


uncompiled = run(False)
print("uncompiled result:", uncompiled)
compiled = run(True)
print("compiled result:  ", compiled)
if differs(uncompiled, compiled):
    sys.exit(1)
