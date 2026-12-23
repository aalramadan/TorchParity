import torch
DEVICE = 'cpu'
CALLS = 1

class Model(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.randn(12))
        self.flag2 = False
        self.lin5 = torch.nn.Linear(12, 3, bias=True)
        self.train(False)

    def forward(self, a0, a2, a4, a5):
        return fn(self, a0, a2, a4, a5)

def build():
    return Model().to(DEVICE, torch.float32)

def fn(m, a0, a2, a4, a5):
    v1 = a0.sin()
    v1.scatter_reduce_(1, a4, a5, reduce='prod', include_self=False)
    return (v1,)

def inputs(T):
    a0 = T.special(2, 12, dtype=torch.float32, requires_grad=True, profile='special')
    T.perm(1)[:2]
    a2 = T.randint(0, 1, 1)
    T.special(2, 1, dtype=torch.float32, requires_grad=True, profile='special').transpose(-1, -2)
    a4 = T.rand(1, 12).argsort(dim=1).narrow(1, 0, 2)
    a5 = T.special(2, 2, dtype=torch.float32, requires_grad=True, profile='special')
    return (a0, a2, a4, a5)

def scenario(f, T):
    args = inputs(T)
    observed = [T.snap(f(*args)) for _ in range(CALLS)]
    return observed
