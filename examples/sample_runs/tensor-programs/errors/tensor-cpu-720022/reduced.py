import torch
import torch.nn.functional as F
GRAD = True
CALLS = 3

def fn(a0):
    v0 = F.tanhshrink(a0)
    v1 = torch.maximum(a0, v0)
    v0.div_(0.5)
    torch._dynamo.graph_break()
    return (v1.detach(),)

def inputs(T):
    a0 = T.randn(1, 0, 1, 2, dtype=torch.float16, requires_grad=True)
    return (a0,)
