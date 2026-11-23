ISSUE = 191449
TITLE = "resize_ on a view of an intermediate changes the compiled output"
DEVICE = "cuda"
CONFIG = "inductor"


def fn(x):
    base = x + 1
    alias = base.view(-1)
    alias.resize_(12)
    return base + 1


def inputs(T):
    return (T.tensor([0.0]),)
