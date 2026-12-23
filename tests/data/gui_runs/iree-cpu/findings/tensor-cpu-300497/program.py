import torch
import torch.nn.functional as F

GRAD = True
CALLS = 1
VARIANTS = ["inputs_resized"]

def fn(a0):
    v0 = torch.arange(0, 3, 0.5, device=a0.device)
    v1 = F.tanhshrink(a0)
    v2 = torch.log2(v1)
    with torch.no_grad():
        v3 = F.relu(v2)
    v4 = v3.clone()
    v5 = torch.view_as_complex(torch.stack([v3, v3.cos()], -1))
    return v5, v2, v3


def inputs(T):
    a0 = T.special(32, dtype=torch.float32, requires_grad=True, profile='special')
    return (a0,)


def inputs_resized(T):
    a0 = T.special(31, dtype=torch.float32, requires_grad=True, profile='special')
    return (a0,)
