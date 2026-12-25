import torch
import torch.nn.functional as F
DEVICE = 'cpu'
CALLS = 2

class Model(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.bn1 = torch.nn.BatchNorm1d(2, momentum=0.1)
        self.register_buffer('s4', torch.zeros(()))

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
    return (v3,)

def inputs(T):
    a0 = T.randn(1, 2, 1, 1, dtype=torch.float64, requires_grad=True).contiguous(memory_format=torch.channels_last)
    a2 = T.randn(2, 4, dtype=torch.float64, requires_grad=True)[..., ::2]
    a4 = T.randn(1, 2, dtype=torch.float64, requires_grad=True)
    a5 = T.randn(1, dtype=torch.float64, requires_grad=True)
    return (a0, a2, a4, a5)

def scenario(f, T):
    model = getattr(f, '_orig_mod', f)
    args = inputs(T)
    observed = [T.snap(f(*args)) for _ in range(CALLS)]
    out = f(*args)
    roots = [t for t in out if isinstance(t, torch.Tensor) and t.requires_grad]
    torch.autograd.backward(roots, [T.like(t) for t in roots])
    observed.append({'grads': T.snap([p.grad for p in model.parameters()])})
    return observed
