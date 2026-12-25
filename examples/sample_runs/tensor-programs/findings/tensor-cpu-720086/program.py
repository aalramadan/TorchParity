import torch
import torch.nn.functional as F

DEVICE = "cpu"
CALLS = 2


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bn1 = torch.nn.BatchNorm1d(2, momentum=0.1)
        self.register_buffer("s4", torch.zeros(()))
        self.ln5 = torch.nn.LayerNorm(16, elementwise_affine=False)
        self.train(False)

    def forward(self, a0, a2, a4, a5):
        return fn(self, a0, a2, a4, a5)


def build():
    return Model().to(DEVICE, torch.float64)


def fn(m, a0, a2, a4, a5):
    v0 = m.bn1(a2)
    v1 = F.cosine_similarity(v0, a4, dim=-1)
    v2 = torch.logaddexp2(v1, a5)
    m.s4.add_(1)
    v3 = v2 * m.s4
    torch._dynamo.graph_break()
    torch.sigmoid_(v3)
    v4 = m.ln5(v1)
    v5 = torch.square(a2)
    return v3, v4, v5


def inputs(T):
    a0 = T.randn(16, 2, 31, 1, dtype=torch.float64, requires_grad=True).contiguous(memory_format=torch.channels_last)
    T.randn(16, 2, 31, 1, dtype=torch.float64, requires_grad=True)
    a2 = T.randn(16, 4, dtype=torch.float64, requires_grad=True)[..., ::2]
    T.randint(0, 2, 16)
    a4 = T.randn(16, 2, dtype=torch.float64, requires_grad=True)
    a5 = T.randn(16, dtype=torch.float64, requires_grad=True)
    return a0, a2, a4, a5


def scenario(f, T):
    model = getattr(f, "_orig_mod", f)
    args = inputs(T)
    observed = [T.snap(f(*args)) for _ in range(CALLS)]
    out = f(*args)
    roots = [t for t in out if isinstance(t, torch.Tensor) and t.requires_grad]
    if roots and torch.is_grad_enabled():
        torch.autograd.backward(roots, [T.like(t) for t in roots])
    observed += [T.snap(out), T.snap(list(args)), T.snap(model.state_dict())]
    observed.append({"grads": T.snap([p.grad for p in model.parameters()])})
    return observed
