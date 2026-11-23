import torch
from torch._inductor import config

ISSUE = 195442
TITLE = "batch_aten_sub fusion drops alpha"
DEVICE = "cuda"
CONFIG = "inductor"


class Model(torch.nn.Module):
    def forward(self, x0, y0, x1, y1, x2, y2, x3, y3, x4, y4):
        z0 = torch.ops.aten.sub.Tensor(x0, y0, alpha=2)
        z1 = torch.ops.aten.sub.Tensor(x1, y1, alpha=2)
        z2 = torch.ops.aten.sub.Tensor(x2, y2, alpha=2)
        z3 = torch.ops.aten.sub.Tensor(x3, y3, alpha=2)
        z4 = torch.ops.aten.sub.Tensor(x4, y4, alpha=2)
        return z0, z1, z2, z3, z4


def build():
    return Model().eval()


def scenario(f, T):
    args = []
    for i in range(5):
        args.append(T.tensor([[10.0 + i] * 16] * 16))
        args.append(T.tensor([[3.0 + i] * 16] * 16))
    with config.patch({"post_grad_fusion_options": {"batch_aten_sub": {}}}):
        out = f(*args)
    return [T.snap(out)]
