import torch.nn.functional as F

ISSUE = 197434
TITLE = "adaptive_max_pool2d returns wrong indices for a transposed input"
DEVICE = "cpu"
CONFIG = "inductor-fallback-random"


def fn(x):
    out = F.adaptive_max_pool2d(x, (2, 2), return_indices=True)
    return out[1]


def inputs(T):
    return (T.randn(2, 4, 12, 12).transpose(2, 3),)
