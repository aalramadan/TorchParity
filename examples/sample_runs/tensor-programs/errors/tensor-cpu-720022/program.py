import torch
import torch.nn.functional as F

GRAD = True
CALLS = 3
VARIANTS = ["inputs_resized"]

def fn(a0):
    v0 = F.tanhshrink(a0)
    v1 = torch.maximum(a0, v0)
    v2 = torch.atan(a0)
    with torch.no_grad():
        v3 = v1.clamp(-1, 1)
    v0.div_(0.5)
    v4 = v0.flatten(0, 1)
    v5 = torch.cond((v4 > 0).any(), lambda a: a.cos(), lambda a: a.sin(), (v4,))
    torch._dynamo.graph_break()
    v6 = torch.ones((1, 0, 4, 2), dtype=v0.dtype, device=v0.device) + v0
    v7 = v5.amin(-2)
    return v2, v3, v6, v7, v1.detach(), v5


def inputs(T):
    a0 = T.randn(1, 0, 4, 2, dtype=torch.float16, requires_grad=True)
    return (a0,)


def inputs_resized(T):
    a0 = T.randn(1, 0, 4, 1, dtype=torch.float16, requires_grad=True)
    return (a0,)
