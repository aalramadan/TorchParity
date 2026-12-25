import torch
import torch.nn.functional as F

GRAD = True
CALLS = 3

def fn(a0, a1, a2):
    v0 = F.softsign(a0)
    v1 = torch.addcmul(v0, a1, a2, value=0)
    v2 = F.rms_norm(v0, (4097,), None, eps=0.1)
    v3 = torch.roll(a0, -3, 0)
    v4 = torch.cummax(a1, 0).values
    return v1, v2, v3, v4, v0


def inputs(T):
    a0 = T.special(4097, dtype=torch.bfloat16, requires_grad=True, profile='limits')
    a1 = T.special(4097, dtype=torch.bfloat16, requires_grad=True, profile='limits')
    a2 = T.special(4097, dtype=torch.bfloat16, requires_grad=True, profile='limits')
    T.perm(4097)[:533]
    T.randint(0, 4097, 533)
    T.randint(0, 4097, 533)
    return a0, a1, a2
