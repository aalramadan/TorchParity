import torch

ISSUE = 196467
TITLE = "torch.Tensor(t.size()) traced as torch.Tensor(tuple)"
DEVICE = "cpu"
CONFIG = "inductor"


def fn(x):
    v = torch.nn.functional.linear(x, torch.ones(4, 10), torch.zeros(4))
    return torch.Tensor(v.size())


def scenario(f, T):
    # The tensor is uninitialized; as in the issue, only its shape is observed.
    return [T.snap(f(T.randn(1, 10)).shape)]
