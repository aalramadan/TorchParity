import torch
import torch.nn.functional as F

ISSUE = 205702
TITLE = "wrong x.grad with torch.cond plus residual under default inductor (donated buffer)"
DEVICE = "cuda"
CONFIG = "inductor"
GRAD = True


def fn(x, w):
    pred = x.sum() > 0
    return torch.cond(pred, lambda a, b: a.clone() * 1.0, lambda a, b: F.silu(a @ b), (x, w)) + x * 0.1


def inputs(T):
    return T.randn(8, 16, requires_grad=True), (T.randn(16, 16) * 0.2).requires_grad_()
