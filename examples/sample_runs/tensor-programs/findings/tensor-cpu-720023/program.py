import torch
import torch.nn.functional as F

GRAD = False
CALLS = 1

def fn(a0, a3, a4, a6):
    v0 = torch.floor(a0)
    v1 = a0.nanmean(-1)
    v2 = v1 - a3
    v3 = v1.diagonal(0, 2, 1)
    torch.amax(a4, 0, out=v1)
    v4 = v3.to(torch.bfloat16).to(v3.dtype)
    v1.resize_(34, 1, 1, 3)
    v5 = torch.einsum('bij,bjk->bik', v3, a6)
    return v0, v2, v4, v1, v5, v3


def inputs(T):
    a0 = T.randn(1, 17, 3, 2, 1, dtype=torch.float32)
    T.randn(2, 16, dtype=torch.float32)
    T.randint(-4, 5, 1, 14, dtype=torch.int64)[..., ::2]
    a3 = T.randn(1, 1, 3, 2, dtype=torch.float32)
    a4 = T.randn(2, 1, 17, 2, 3, dtype=torch.float32).transpose(-1, -2)
    T.randn(3, 1, dtype=torch.float32)
    a6 = T.randn(1, 3, 1, dtype=torch.float32)
    T.randn(1, 1, 2, dtype=torch.float32).transpose(-1, -2)
    return a0, a3, a4, a6
