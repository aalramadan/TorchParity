import torch
import torch.nn.functional as F

GRAD = False
CALLS = 1

def fn(a0, a1):
    v0 = a0.cumprod(0)
    v1 = torch.complex(a0, a0.sin())
    v2 = torch.erfc(a0)
    v0.tanh_()
    v3 = torch.cat([a1, a1.new_zeros(a1.shape)], -1)
    v4 = torch.square(a0)
    torch.sigmoid_(v2)
    v5 = torch.zeros_like(v0) + v0
    v5.div_(2)
    return v1, v3, v4, v2, v5, v0


def inputs(T):
    a0 = T.special(2, 17, dtype=torch.float32, profile='special')[1:]
    a1 = a0.t()
    return a0, a1
