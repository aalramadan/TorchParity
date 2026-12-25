import torch
import torch.nn.functional as F

DEVICE = "cpu"
CALLS = 1


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = torch.nn.LayerNorm(12, elementwise_affine=True)
        self.register_buffer("s4", torch.zeros(6))
        self.train(False)

    def forward(self, a0, a3, a4, a7):
        return fn(self, a0, a3, a4, a7)


def build():
    return Model().to(DEVICE, torch.float32)


def fn(m, a0, a3, a4, a7):
    v0 = m.ln1(a0)
    v1 = F.glu(v0, -1)
    v2 = torch.maximum(a4, a4)
    v0[3:, ...] += -2
    torch._dynamo.graph_break()
    m.s4.mul_(0.9).add_(v1.detach().reshape(-1, 6).mean(0), alpha=0.1)
    v3 = v1 - m.s4
    v4 = a7.flip(-1)
    if v0.shape[1] > 2:
        v5 = v0 * v0
    elif v0.dim() > 3:
        v5 = F.relu(v0)
    else:
        v5 = v0 * 0.5
    v6 = torch.add(v0, a3, alpha=0.5)
    return v2, v3.detach(), v4, v5, v6


def inputs(T):
    a0 = T.randn(7, 12, 2, dtype=torch.float32, requires_grad=True).transpose(-1, -2)
    T.randn(7, 12, 2, dtype=torch.float32, requires_grad=True).transpose(-1, -2)
    T.randn(7, 2, 24, dtype=torch.float32, requires_grad=True)[..., ::2]
    a3 = T.randn(7, 2, 12, dtype=torch.float32, requires_grad=True)
    a4 = T.mask(2, 2)
    T.randn(1, 2, 2, dtype=torch.float32, requires_grad=True)[..., ::2]
    T.perm(7)[:3]
    a7 = T.mask(7, 2, 12)
    return a0, a3, a4, a7


def scenario(f, T):
    model = getattr(f, "_orig_mod", f)
    args = inputs(T)
    observed = [T.snap(f(*args)) for _ in range(CALLS)]
    model.s4.fill_(1.0)
    out = f(*args)
    roots = [t for t in out if isinstance(t, torch.Tensor) and t.requires_grad]
    if roots and torch.is_grad_enabled():
        torch.autograd.backward(roots, [T.like(t) for t in roots])
    observed += [T.snap(out), T.snap(list(args)), T.snap(model.state_dict())]
    observed.append({"grads": T.snap([p.grad for p in model.parameters()])})
    return observed
