import torch
from torch._inductor import config

ISSUE = 196577
TITLE = "decompose_addmm drops non-default alpha and beta"
DEVICE = "cuda"
CONFIG = "inductor"


def fn(x, a, b):
    return torch.addmm(x, a, b, beta=0)


def scenario(f, T):
    x = T.tensor([10.0] * 4)
    a = T.randn(10240, 4)
    b = T.randn(4, 4)
    with torch.no_grad(), config.patch({"post_grad_fusion_options": {"decompose_mm_pass": {}}}):
        return [T.snap(f(x, a, b))]
