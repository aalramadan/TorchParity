import torch

ISSUE = 195845
TITLE = "mix-order reduction: split column sum ignores xmask when rows % XBLOCK != 0"
DEVICE = "cuda"
CONFIG = "inductor"


def fn(x):
    y = x * 2 + 0.25
    return y.max(dim=-1).values, y.float().sum(dim=0)


def inputs(T):
    return (T.randn(40961, 129, dtype=torch.bfloat16),)
