import torch
GRAD = True
CALLS = 1

def fn(a3):
    v1 = a3.sum(dim=(2, 0), keepdim=True)
    v1.fill_(0.5)
    v6 = v1.sum().item()
    return (v6,)

def inputs(T):
    T.randn(1, 1, 1, dtype=torch.complex64)
    a3 = T.randn(2, 1, 1, 1, 2, dtype=torch.bfloat16, requires_grad=True)
    T.randn(1, dtype=torch.bfloat16, requires_grad=True).expand(16)
    T.randn(1, dtype=torch.bfloat16)
    T.rand(1, dtype=torch.bfloat16)
    T.randn(1, 1, 1, 1, 1, dtype=torch.bfloat16, requires_grad=True)
    T.randn(1, 1, 1, 1, dtype=torch.bfloat16, requires_grad=True).transpose(-1, -2)
    T.mask(1, 1, 1, 1, 1)
    return (a3,)
