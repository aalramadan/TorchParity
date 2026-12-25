import torch
import torch.nn.functional as F

GRAD = True
CALLS = 1

def fn(a0, a1, a3):
    v0 = a1.repeat_interleave(2, 2)
    v1 = a3.masked_select(a3 < 0)
    v2 = torch.einsum('ij,ij->i', a0, a0)
    return v0, v1, v2


def inputs(T):
    a0 = T.special(4, 7, dtype=torch.float32, requires_grad=True, profile='negative_zero')
    a1 = T.special(9, 1, 1, 16, dtype=torch.float32, requires_grad=True, profile='negative_zero')
    T.perm(1)[:1]
    a3 = T.randint(0, 144, 3)
    T.randint(0, 1, 9, 1, 3, 16)
    T.randint(0, 3, 1)
    T.randint(0, 3, 1)
    T.randint(0, 3, 1)
    T.special(7, 8, dtype=torch.float32, requires_grad=True, profile='negative_zero')
    T.special(8, dtype=torch.float32, requires_grad=True, profile='negative_zero')
    T.special(8, dtype=torch.float32, requires_grad=True, profile='negative_zero')
    return a0, a1, a3
