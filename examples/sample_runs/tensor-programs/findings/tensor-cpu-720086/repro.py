import copy
import re
import sys


import torch
import torch.nn.functional as F
DEVICE = 'cpu'
CALLS = 2

class Model(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.bn1 = torch.nn.BatchNorm1d(2, momentum=0.1)
        self.register_buffer('s4', torch.zeros(()))

    def forward(self, a0, a2, a4, a5):
        return fn(self, a0, a2, a4, a5)

def build():
    return Model().to(DEVICE, torch.float64)

def fn(m, a0, a2, a4, a5):
    v0 = m.bn1(a2)
    v1 = F.cosine_similarity(v0, a4, dim=-1)
    v2 = torch.logaddexp2(v1, a5)
    m.s4.add_(1)
    v3 = v2 * m.s4
    return (v3,)

def inputs():
    a0 = torch.randn((1, 2, 1, 1)).to(torch.float64).requires_grad_().contiguous(memory_format=torch.channels_last)
    a2 = torch.randn((2, 4)).to(torch.float64).requires_grad_()[..., ::2]
    a4 = torch.randn((1, 2)).to(torch.float64).requires_grad_()
    a5 = torch.randn((1,)).to(torch.float64).requires_grad_()
    return (a0, a2, a4, a5)

def scenario(f):
    model = getattr(f, '_orig_mod', f)
    args = inputs()
    observed = [snap(f(*args)) for _ in range(CALLS)]
    out = f(*args)
    roots = [t for t in out if isinstance(t, torch.Tensor) and t.requires_grad]
    torch.autograd.backward(roots, [torch.randn(tuple(t.shape), dtype=torch.float64).to(torch.bfloat16).to(torch.float16).to(t) for t in roots])
    observed.append({'grads': snap([p.grad for p in model.parameters()])})
    return observed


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
        limit = (8 * eps * torch.minimum(x.abs(), y.abs())).clamp(min=6.33e-15)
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
    return scenario(f)[2]


uncompiled = run(False)
print("uncompiled result['grads'][0]:", uncompiled['grads'][0])
compiled = run(True)
print("compiled result['grads'][0]:  ", compiled['grads'][0])
print("largest difference:", (torch.as_tensor(uncompiled['grads'][0]).to(torch.complex128) - torch.as_tensor(compiled['grads'][0]).to(torch.complex128)).abs().max().item())
if differs(uncompiled['grads'][0], compiled['grads'][0]):
    sys.exit(1)
