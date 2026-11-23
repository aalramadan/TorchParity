import torch

ISSUE = 187340
TITLE = "torch.nextafter compiled as a no-op for non-contiguous float16 tensors"
DEVICE = "cuda"
CONFIG = "inductor"


def fn(x, y):
    return torch.nextafter(x, y)


def inputs(T):
    base = T.tensor([[-0.0, -1.0], [0.0, 2.0], [1.0, -2.0]], dtype=torch.float16)
    x = base.t()
    return x, torch.zeros_like(x)
