import torch
import torch.nn.functional as F

DEVICE = "cpu"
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
    v0 = a0 * m.w1
    if m.flag2:
        v1 = a0.neg()
    else:
        v1 = a0.sin()
    m.flag2 = not m.flag2
    with torch.no_grad():
        v2 = a0.cos()
    v1.scatter_reduce_(1, a4, a5, reduce='prod', include_self=False)
    v3 = a2.flip(0)
    v4 = m.lin5(v1)
    v5 = torch.arange(v2.shape[1], device=v2.device)
    return v5, v1


def inputs(T):
    a0 = T.special(8, 12, dtype=torch.float32, requires_grad=True, profile='special')
    T.perm(12)[:2]
    a2 = T.randint(0, 12, 8)
    T.special(2, 8, dtype=torch.float32, requires_grad=True, profile='special').transpose(-1, -2)
    a4 = T.rand(8, 12).argsort(dim=1).narrow(1, 0, 2)
    a5 = T.special(8, 2, dtype=torch.float32, requires_grad=True, profile='special')
    return a0, a2, a4, a5


def scenario(f, T):
    model = getattr(f, "_orig_mod", f)
    args = inputs(T)
    observed = [T.snap(f(*args)) for _ in range(CALLS)]
    out = f(*args)
    roots = [t for t in out if isinstance(t, torch.Tensor) and t.requires_grad]
    if roots:
        torch.autograd.backward(roots, [T.like(t) for t in roots])
    observed += [T.snap(out), T.snap(list(args)), T.snap(model.state_dict())]
    observed.append({"grads": T.snap([p.grad for p in model.parameters()])})
    return observed
