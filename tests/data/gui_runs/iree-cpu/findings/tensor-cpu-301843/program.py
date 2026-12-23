import torch
import torch.nn.functional as F

GRAD = True
CALLS = 1

def fn(a0, a1, a3):
    v0 = torch.hypot(a0, a3)
    v1 = a3.sum(dim=(2, 0), keepdim=True)
    v2 = v0.max()
    v3 = torch.logical_not(v1)
    v4 = v2.clone()
    v5 = a1 * torch.rsqrt(a1.pow(2).mean(-1, keepdim=True) + 0.1)
    v1.fill_(0.5)
    v6 = v1.sum().item()
    return v6,


def inputs(T):
    a0 = T.randn(2, 3, 3, 3, 34, dtype=torch.bfloat16, requires_grad=True)[..., ::2]
    a1 = T.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    T.randn(1, 8, 4, dtype=torch.complex64)
    a3 = T.randn(2, 3, 1, 3, 17, dtype=torch.bfloat16, requires_grad=True)
    T.randn(1, dtype=torch.bfloat16, requires_grad=True).expand(16)
    T.randn(16, dtype=torch.bfloat16)
    T.rand(16, dtype=torch.bfloat16)
    T.randn(1, 3, 1, 3, 1, dtype=torch.bfloat16, requires_grad=True)
    T.randn(3, 1, 17, 3, dtype=torch.bfloat16, requires_grad=True).transpose(-1, -2)
    T.mask(1, 3, 1, 3, 17)
    return a0, a1, a3
