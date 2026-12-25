import re
import sys


import torch
import torch.nn.functional as F

def fn(a0, a1, a2, a5, a7, a9, a10, a14, a15, a16, a17, a26):
    v0 = torch.take_along_dim(a0, a5, 0)
    v1 = torch.take(a1, a7)
    v2 = torch.einsum('ij,jk->ik', a1, a9)
    v3 = torch.linalg.vector_norm(a10, ord=2, dim=-1)
    v4 = a2.scatter_reduce(1, a14, a15, reduce='prod', include_self=True)
    v5 = torch.cond((v0 > 0).any(), lambda a: a.sigmoid(), lambda a: torch.tanh(a), (v0,))
    v6 = v5.sigmoid()
    v7 = torch.isclose(v5, a16)
    v8 = F.cosine_similarity(v6, a17, dim=-1)
    v9 = F.conv1d(v6, a26, padding=0)
    return (v1, v2, v3, v4, v7, v8, v9.detach())

def inputs():
    a0 = special((9, 2, 8), torch.float16, 0.4).requires_grad_()
    a1 = special((1, 32), torch.float16, 0.4).requires_grad_()
    a2 = special((9, 2, 8), torch.float16, 0.4).requires_grad_()
    a5 = torch.randint(0, 9, (6, 2, 8))
    a7 = torch.randint(0, 32, (31,))
    a9 = special((1, 8), torch.float16, 0.4).requires_grad_().expand(32, 8)
    a10 = special((1, 8), torch.float16, 0.4).requires_grad_()
    torch.randperm(2)[:2]
    torch.randint(0, 2, (1,))
    special((9, 2, 8), torch.float16, 0.4).requires_grad_()
    a14 = torch.rand((9, 2, 8)).argsort(dim=1).narrow(1, 0, 2)
    a15 = special((9, 2, 8), torch.float16, 0.4).requires_grad_()
    a16 = special((6, 2, 16), torch.float16, 0.4).requires_grad_()[..., ::2]
    a17 = special((6, 2, 8), torch.float16, 0.4).requires_grad_()
    special((6, 2, 8), torch.float16, 0.4).requires_grad_()
    torch.rand((2, 2)) < 0.5
    a26 = special((3, 2, 2), torch.float16, 0.4).requires_grad_()
    return (a0, a1, a2, a5, a7, a9, a10, a14, a15, a16, a17, a26)


def special(shape, dtype, p=0.4):
    values = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.5, -2.5, float('inf'), float('-inf'), float('nan'), 10000.0, -3000.0], dtype=torch.float64)
    picks = values[torch.randint(0, len(values), shape)]
    chosen = torch.rand(shape) < p
    return torch.where(chosen, picks, torch.randn(shape).double()).to(dtype)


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
    for a in args:
        if isinstance(a, torch.Tensor) and a.requires_grad and not a.is_leaf:
            a.retain_grad()
    out = f(*args)
    out = f(*args)
    out = f(*args)
    leaves = torch.utils._pytree.tree_leaves(out)
    roots = [t for t in leaves if isinstance(t, torch.Tensor) and t.requires_grad]
    torch.autograd.backward(roots, [torch.randn(tuple(t.shape), dtype=torch.float64).to(torch.bfloat16).to(torch.float16).to(t) for t in roots])
    return [a.grad if isinstance(a, torch.Tensor) else None for a in args]


uncompiled = run(False)
print("uncompiled result[5]:", uncompiled[5])
compiled = run(True)
print("compiled result[5]:  ", compiled[5])
if differs(uncompiled[5], compiled[5]):
    sys.exit(1)
