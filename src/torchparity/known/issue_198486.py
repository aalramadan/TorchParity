import torch

ISSUE = 198486
TITLE = "torch.full with a tensor fill_value and no dtype changes dtype under compile"
DEVICE = "cpu"
CONFIG = "eager"


def fn(fill_value):
    return torch.full((2,), fill_value)


def inputs(T):
    return (T.tensor(5, dtype=torch.int32),)
