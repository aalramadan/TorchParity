import itertools

import torch

ISSUE = 201275
TITLE = "itertools.cycle over a stateful iterable calls __iter__ twice under compile"
DEVICE = "cpu"
CONFIG = "aot_eager"


class Epochs:
    def __init__(self):
        self.epoch = 0

    def __iter__(self):
        self.epoch += 1
        return iter([self.epoch, self.epoch + 10])


def fn(x):
    data = Epochs()
    values = itertools.cycle(data)
    return x + next(values) + next(values) + next(values), data.epoch


def inputs(T):
    return (T.tensor(0, dtype=torch.int64),)
