import torch
import torch.nn as nn

ISSUE = 197859
TITLE = "torch.compile misses nn.Module __dict__ shadowing and returns stale results"
DEVICE = "cpu"
CONFIG = "inductor"


class Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.sub = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.sub.weight.copy_(torch.eye(4))

    def forward(self, x):
        return self.sub(x)


def build():
    return Wrapper()


def scenario(f, T):
    model = getattr(f, "_orig_mod", f)
    x = T.tensor([0.0, 1.0, 2.0, 3.0])
    seen = [T.snap(f(x))]

    replacement = nn.Linear(4, 4, bias=False).to(x.dtype)
    with torch.no_grad():
        replacement.weight.fill_(5.0)

    object.__setattr__(model, "sub", replacement)
    seen.append(T.snap(f(x)))
    return seen
