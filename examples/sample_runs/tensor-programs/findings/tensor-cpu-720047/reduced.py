import torch
GRAD = True
CALLS = 1

def fn(a1):
    v0 = a1.cumsum(0)
    v2 = v0 - -0.0
    return (v2, v0)

def inputs(T):
    a1 = T.tensor([1.5409960746765137, -0.293428897857666, -2.1787893772125244, 0.5684312582015991], dtype=torch.float32, requires_grad=True)
    return (a1,)
