import torch
import torch.nn.functional as F
DEVICE = 'cpu'
CALLS = 1

class Model(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.ln1 = torch.nn.LayerNorm(12, elementwise_affine=True)
        self.register_buffer('s4', torch.zeros(6))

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
    v3 = v1 - m.s4
    v4 = a7.flip(-1)
    v5 = v0 * v0
    v6 = torch.add(v0, a3, alpha=0.5)
    return (v6,)

def inputs(T):
    a0 = T.randn(7, 12, 2, dtype=torch.float32, requires_grad=True).transpose(-1, -2)
    a3 = T.randn(1, 2, 12, dtype=torch.float32, requires_grad=True)
    a4 = T.mask(2, 2)
    a7 = T.mask(7, 2, 12)
    return (a0, a3, a4, a7)

def scenario(f, T):
    args = inputs(T)
    observed = [T.snap(f(*args)) for _ in range(CALLS)]
