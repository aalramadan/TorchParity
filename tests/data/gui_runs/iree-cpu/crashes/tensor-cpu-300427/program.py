import torch
import torch.nn.functional as F

DEVICE = "cpu"
CALLS = 1


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.randn(257))
        self.emb2 = torch.nn.Embedding(5, 8, padding_idx=3)
        self.register_buffer("s3", torch.zeros(()))
        self.train(True)

    def forward(self, a0, a2, a3, a4):
        return fn(self, a0, a2, a3, a4)


def build():
    return Model().to(DEVICE, torch.bfloat16)


def fn(m, a0, a2, a3, a4):
    v0 = a0 - m.w1
    v1 = m.emb2(a2)
    v0.addcdiv_(a3, a4.abs() + 1, value=-1)
    m.s3.add_(1)
    v2 = a3 * m.s3
    return v2, v1


def inputs(T):
    a0 = T.randn(513, 514, dtype=torch.bfloat16, requires_grad=True)[..., ::2]
    T.randn(1, 257, dtype=torch.bfloat16, requires_grad=True).expand(513, 257)
    a2 = T.randint(0, 5, 0, 31)
    a3 = T.randn(513, 257, dtype=torch.bfloat16, requires_grad=True)
    a4 = T.randn(514, 257, dtype=torch.bfloat16, requires_grad=True)[1:]
    T.mask(513, 257)
    return a0, a2, a3, a4


def scenario(f, T):
    model = getattr(f, "_orig_mod", f)
    args = inputs(T)
    observed = [T.snap(f(*args)) for _ in range(CALLS)]
    with torch.no_grad():
        model.w1.copy_(torch.randn(257))
    out = f(*args)
    roots = [t for t in out if isinstance(t, torch.Tensor) and t.requires_grad]
    if roots:
        torch.autograd.backward(roots, [T.like(t) for t in roots])
    observed += [T.snap(out), T.snap(list(args)), T.snap(model.state_dict())]
    observed.append({"grads": T.snap([p.grad for p in model.parameters()])})
    return observed
