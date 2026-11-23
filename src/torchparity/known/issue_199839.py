import torch

ISSUE = 199839
TITLE = "add_(x, alpha=a) FMA lowering drops alpha when x was scaled by mul_"
DEVICE = "cuda"
CONFIG = "inductor"


def fn(g, m):
    u = g * 2
    u.div_((u.norm() / u.numel() ** 0.5).clamp_(min=1.0))
    u.mul_(1e-2)
    m.mul_(0.9).add_(u, alpha=0.1)
    return m


def inputs(T):
    g = T.randn(8) * 10
    return g, torch.zeros_like(g)
