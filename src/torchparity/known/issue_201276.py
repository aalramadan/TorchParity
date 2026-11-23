import itertools

import torch

ISSUE = 201276
TITLE = "itertools.product with repeat=0 consumes its input iterator under compile"
DEVICE = "cpu"
CONFIG = "aot_eager"


def fn(x):
    values = iter([7, 8])
    list(itertools.product(values, repeat=0))
    return x + next(values, -1)


def inputs(T):
    return (T.tensor(0, dtype=torch.int64),)
