import torch

ISSUE = 193751
TITLE = "Fused reduction + argmax mis-indexes channels_last inputs"
DEVICE = "cpu"
CONFIG = "inductor"


def fn(t):
    return torch.argmax(torch.mean(t, dim=-1))


def inputs(T):
    return (T.randn(4, 4, 8, 8).to(memory_format=torch.channels_last),)
