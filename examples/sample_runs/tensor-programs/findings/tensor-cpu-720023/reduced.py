import torch
GRAD = False
CALLS = 1

def fn(a0):
    v1 = a0.nanmean(-1)
    v3 = v1.diagonal(0, 2, 1)
    v4 = v3.to(torch.bfloat16).to(v3.dtype)
    return (v4,)

def inputs(T):
    a0 = T.randn(1, 1, 1, 2, 1, dtype=torch.float32)
    return (a0,)
