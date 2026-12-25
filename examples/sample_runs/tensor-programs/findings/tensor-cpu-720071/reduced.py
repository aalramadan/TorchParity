import torch
GRAD = False
CALLS = 1

def fn(a0):
    v0 = torch.zeros_like(a0) + a0
    return (v0,)

def inputs(T):
    a0 = T.randn(1, 1, 1, dtype=torch.float32)
    return (a0,)
