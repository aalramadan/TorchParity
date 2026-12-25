import torch
import torch.nn.functional as F

GRAD = False
CALLS = 1
VARIANTS = ["inputs_resized"]

def fn(a0, a1, a2, a3):
    v0 = torch.ones((4,), dtype=a1.dtype, device=a1.device) + a1
    v0.fill_(-0.0)
    v1 = torch.hypot(v0, a1)
    v2 = torch.isclose(a0, a2)
    v3 = F.layer_norm(v0, (4,), a3, None, eps=1e-06)
    v4 = torch.ceil(v0)
    return v1, v2, v3, v4, v0


def inputs(T):
    a0 = T.randn(8, 7, dtype=torch.float32)[1:]
    a1 = T.randn(4, dtype=torch.float32)
    a2 = T.randn(7, 7, dtype=torch.float32)
    a3 = T.randn(4, dtype=torch.float32)
    return a0, a1, a2, a3


def inputs_resized(T):
    a0 = T.randn(8, 1, dtype=torch.float32)[1:]
    a1 = T.randn(4, dtype=torch.float32)
    a2 = T.randn(1, 1, dtype=torch.float32)
    a3 = T.randn(4, dtype=torch.float32)
    return a0, a1, a2, a3
