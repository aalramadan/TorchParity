import torch
import torch.nn.functional as F

GRAD = True
CALLS = 1

def fn(a0, a1, a5, a7, a9):
    v0 = a1.cumsum(0)
    v0.index_put_((a5,), a7, accumulate=False)
    v1 = a9.nansum(0)
    v2 = v0 - -0.0
    return v1, v2, v0


def inputs(T):
    a0 = T.randn(0, 6, dtype=torch.float32, requires_grad=True).transpose(-1, -2)
    a1 = T.randn(4, dtype=torch.float32, requires_grad=True)
    T.perm(4)[:2]
    T.randint(0, 4, 2)
    T.randint(0, 4, 2)
    a5 = T.perm(4)[:4]
    T.randint(0, 4, 3)
    a7 = T.randn(4, dtype=torch.float32, requires_grad=True)
    T.rand(4).argsort(dim=0).narrow(0, 0, 4)
    a9 = T.randn(4, dtype=torch.float32, requires_grad=True)
    return a0, a1, a5, a7, a9
