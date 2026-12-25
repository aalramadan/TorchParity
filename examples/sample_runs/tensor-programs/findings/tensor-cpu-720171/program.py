import torch
import torch.nn.functional as F

GRAD = False
CALLS = 1

def fn(a0, a1, a2, a3, a4):
    v0 = torch.sort(a2, dim=3, stable=True).indices
    a1.sub_(a3)
    torch.clamp(a0, -0.5, 0.5, out=a0)
    v1 = a4.select(2, -1)
    v2 = (a3 - a3.mean(-1, keepdim=True)) / (a3.var(-1, keepdim=True, correction=0) + 1e-06).sqrt()
    v1.squeeze_()
    v3 = v2.repeat_interleave(2, 4)
    return v0, v1, v3, v2


def inputs(T):
    a0 = T.special(2, 4, 8, dtype=torch.float32, profile='limits').transpose(-1, -2)
    a1 = T.special(2, 2, 2, 2, 2, dtype=torch.float32, profile='limits')
    a2 = T.special(1, 1, 0, 4, 6, dtype=torch.float32, profile='limits')
    a3 = T.special(2, 2, 2, 1, 2, dtype=torch.float32, profile='limits')
    a4 = T.special(2, 2, 4, 8, dtype=torch.float32, profile='limits').transpose(-1, -2)
    T.special(2, dtype=torch.float32, profile='limits')
    T.randn(2, dtype=torch.float32)
    T.rand(2, dtype=torch.float32)
    T.randint(0, 2, 1)
    T.randint(0, 16, 1)
    T.randint(0, 2, 2, 2, 2, 1, 1)
    return a0, a1, a2, a3, a4
