import torch
DEVICE = 'cpu'
CALLS = 1

class Model(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.lin1 = torch.nn.Linear(9, 3, bias=True)
        self.bn5 = torch.nn.BatchNorm1d(5, momentum=0.5)
        self.register_buffer('s8', torch.zeros(()))

    def forward(self, a0, a1, a3):
        return fn(self, a0, a1, a3)

def build():
    return Model().to(DEVICE, torch.bfloat16)

def fn(m, a0, a1, a3):
    v0 = m.lin1(a1)
    v4 = m.bn5(v0)
    v5 = torch.tile(v4, (2,))
    v6 = v5.neg()
    m.s8.add_(1)
    v7 = v6 * m.s8
    return (v7,)

def inputs(T):
    a0 = T.randn(1, 5, 9, dtype=torch.bfloat16, requires_grad=True)
    a1 = a0
    a3 = T.randn(1, dtype=torch.bfloat16)
    return (a0, a1, a3)

def scenario(f, T):
    model = getattr(f, '_orig_mod', f)
    args = inputs(T)
    observed = [T.snap(f(*args)) for _ in range(CALLS)]
    out = f(*args)
    roots = [t for t in out if isinstance(t, torch.Tensor) and t.requires_grad]
    torch.autograd.backward(roots, [T.like(t) for t in roots])
    observed.append({'grads': T.snap([p.grad for p in model.parameters()])})
    return observed
