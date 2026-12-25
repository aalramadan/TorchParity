import torch
import torch.nn.functional as F

GRAD = False
CALLS = 1

def fn(a0):
    v0 = torch.zeros_like(a0) + a0
    with torch.no_grad():
        v0.cos_()
    v1 = v0 * 1
    v2 = v0.min(0, keepdim=True).values
    return v1, v2, v0


def inputs(T):
    a0 = T.randn(1, 17, 32, dtype=torch.float32)
    T.randn(7, 7, 7, dtype=torch.float32).transpose(-1, -2)
    return (a0,)
