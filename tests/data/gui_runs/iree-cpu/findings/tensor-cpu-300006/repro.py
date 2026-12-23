import copy


import torch
DEVICE = 'cpu'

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

def inputs():
    a0 = special((2, 12), torch.float32, 0.4).requires_grad_()
    torch.randperm(1)[:2]
    a2 = torch.randint(0, 1, (1,))
    special((2, 1), torch.float32, 0.4).requires_grad_().transpose(-1, -2)
    a4 = torch.rand((1, 12)).argsort(dim=1).narrow(1, 0, 2)
    a5 = special((2, 2), torch.float32, 0.4).requires_grad_()
    return (a0, a2, a4, a5)

def scenario(f):
    args = inputs(T)
    observed = [snap(f(*args)) for _ in range(CALLS)]
    return observed


def special(shape, dtype, p=0.4):
    values = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.5, -2.5, float('inf'), float('-inf'), float('nan'), 10000.0, -3000.0], dtype=torch.float64)
    picks = values[torch.randint(0, len(values), shape)]
    chosen = torch.rand(shape) < p
    return torch.where(chosen, picks, torch.randn(shape).double()).to(dtype)


def snap(value, seen=()):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if id(value) in seen:
        return "<cycle>"
    if isinstance(value, dict):
        return {k: snap(v, (*seen, id(value))) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [snap(v, (*seen, id(value))) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def run(compiled):
    torch.manual_seed(0)
    f = torch.compile(build(), backend='iree_turbine', dynamic=False) if compiled else build()
    return scenario(f)[0]


with torch.no_grad():
    uncompiled = run(False)
    print("uncompiled result[0]:", uncompiled[0])
    compiled = run(True)
    print("compiled result[0]:  ", compiled[0])
