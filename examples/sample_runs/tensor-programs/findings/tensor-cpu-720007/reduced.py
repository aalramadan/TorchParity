import torch
GRAD = True
CALLS = 1

def fn(a0):
    v2 = torch.einsum('ij,ij->i', a0, a0)
    return (v2,)

def inputs(T):
    a0 = T.special(1, 2, dtype=torch.float32, requires_grad=True, profile='negative_zero')
    return (a0,)
