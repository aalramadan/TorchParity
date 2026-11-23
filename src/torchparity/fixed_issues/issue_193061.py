import torch
import torch.nn as nn

ISSUE = 193061
TITLE = "wrong gradients for chained modulated LayerNorms sharing one scale/shift table"
DEVICE = "cuda"
CONFIG = "inductor"

DIM, SEQ, N_NORMS = 1024, 32768, 2


class ModulatedNorms(nn.Module):
    def __init__(self):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(DIM, 1e-6, elementwise_affine=False) for _ in range(N_NORMS)])
        self.table = nn.Parameter(torch.randn(1, 2 * N_NORMS, DIM) / DIM**0.5)

    def forward(self, x):
        mods = self.table.chunk(2 * N_NORMS, dim=1)
        for i, norm in enumerate(self.norms):
            shift, scale = mods[2 * i], mods[2 * i + 1]
            x = x + (norm(x) * (1 + scale) + shift)
        return x.square().mean()


def build():
    return ModulatedNorms().to(DEVICE)


def scenario(f, T):
    table = getattr(f, "_orig_mod", f).table
    out = f(T.randn(1, SEQ, DIM))
    out.backward()
    return [T.snap(out), T.snap(table.grad)]
