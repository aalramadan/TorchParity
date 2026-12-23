import torch
import torch.nn.functional as F

GRAD = True
CALLS = 1

def fn(a0, a2, a3, a4, a6):
    v0 = torch.addcmul(a2, a3, a0, value=2.5)
    if a2.mean() < 0:
        v1 = F.relu(a2)
    elif a2.shape[3] > 8:
        v1 = a2.cos()
    else:
        v1 = a2 * 0.5
    F.hardtanh_(v0, -0.5, 0.5)
    v2 = F.huber_loss(a4, a6, delta=2.0)
    return v2, v1


def inputs(T):
    a0 = T.randn(2, 1, dtype=torch.float64, requires_grad=True)[1:]
    T.randn(17, 3, dtype=torch.float64, requires_grad=True)
    a2 = T.randn(1, 4, 3, 2, dtype=torch.float64, requires_grad=True).transpose(-1, -2)
    a3 = T.randn(1, 2, 2, dtype=torch.float64, requires_grad=True)[..., ::2]
    a4 = T.randn(4, 2, 1, dtype=torch.float64, requires_grad=True)
    T.mask(1, 4, 2, 3)
    a6 = T.randn(4, 1, 2, dtype=torch.float64, requires_grad=True).transpose(-1, -2)
    T.randn(5, 2, 1, dtype=torch.float64, requires_grad=True)[1:]
    T.randn(4, 1, 2, dtype=torch.float64, requires_grad=True).transpose(-1, -2)
    T.mask(2, 2)
    T.randn(1, 2, 2, dtype=torch.float64, requires_grad=True).transpose(-1, -2)
    return a0, a2, a3, a4, a6
