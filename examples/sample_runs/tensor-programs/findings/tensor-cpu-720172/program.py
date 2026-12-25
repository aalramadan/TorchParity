import torch
import torch.nn.functional as F

DEVICE = "cpu"
CALLS = 1


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = torch.nn.Linear(9, 3, bias=True)
        self.bn5 = torch.nn.BatchNorm1d(5, momentum=0.5)
        self.register_buffer("s8", torch.zeros(()))
        self.train(True)

    def forward(self, a0, a1, a3):
        return fn(self, a0, a1, a3)


def build():
    return Model().to(DEVICE, torch.bfloat16)


def fn(m, a0, a1, a3):
    v0 = m.lin1(a1)
    v1 = F.instance_norm(a1)
    v2 = a3.nanmean(0)
    v3 = v2.detach()
    v4 = m.bn5(v0)
    v5 = torch.tile(v4, (2,))
    v6 = v5.neg()
    if v5.dim() > 1:
        v6 = v6 + 1
    m.s8.add_(1)
    v7 = v6 * m.s8
    return v1, v3, v7, v0


def inputs(T):
    a0 = T.randn(16, 5, 9, dtype=torch.bfloat16, requires_grad=True)
    a1 = a0
    T.randn(9, dtype=torch.bfloat16, requires_grad=True)
    a3 = T.randn(5, dtype=torch.bfloat16)
    T.rand(5, dtype=torch.bfloat16)
    return a0, a1, a3


def scenario(f, T):
    model = getattr(f, "_orig_mod", f)
    args = inputs(T)
    observed = [T.snap(f(*args)) for _ in range(CALLS)]
    with torch.no_grad():
        model.lin1.weight.mul_(0.5)
    out = f(*args)
    roots = [t for t in out if isinstance(t, torch.Tensor) and t.requires_grad]
    if roots and torch.is_grad_enabled():
        torch.autograd.backward(roots, [T.like(t) for t in roots])
    observed += [T.snap(out), T.snap(list(args)), T.snap(model.state_dict())]
    observed.append({"grads": T.snap([p.grad for p in model.parameters()])})
    return observed
