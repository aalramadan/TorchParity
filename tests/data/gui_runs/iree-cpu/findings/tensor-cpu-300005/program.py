import torch
import torch.nn.functional as F

GRAD = False
CALLS = 1
VARIANTS = ["inputs_resized"]

def fn(a0, a2, a7, a10, a15, a17):
    torch.neg(a2, out=a2)
    v0 = a2.softmax(-2)
    v1 = a7.mT
    v2 = F.cosine_similarity(v1, a10, dim=-1)
    v1[a15] += 2
    v3 = torch.atan2(a0, a17)
    v4 = v1 * torch.rsqrt(v1.pow(2).mean(-1, keepdim=True) + 0.1)
    v5 = torch.diff(v4, dim=-2)
    v2.pow_(2)
    v6 = v0.unbind(2)[0]
    return v6, v3, v0


def inputs(T):
    a0 = T.randn(7, 1, 4, 4, dtype=torch.float32)
    T.randint(-4, 5, 6, dtype=torch.int64)[..., ::2]
    a2 = T.randn(2, 31, 8, dtype=torch.float32)
    T.randn(31, 8, dtype=torch.float32)
    T.randn(2, 2, 31, 8, dtype=torch.float32)
    T.randn(2, 31, 8, dtype=torch.float32)
    T.randn(2, 31, 8, dtype=torch.float32)
    a7 = T.randn(2, 31, 8, dtype=torch.float32)
    T.mask(31, 31)
    T.randn(1, 31, 1, dtype=torch.float32)
    a10 = T.randn(2, 8, 31, dtype=torch.float32)
    T.randn(2, 8, 31, dtype=torch.float32)
    T.randn(2, 31, 8, dtype=torch.float32).transpose(-1, -2)
    T.mask(9, 8)[1:]
    T.randn(3, 8, 2, dtype=torch.float32)
    a15 = T.perm(2)[:1]
    T.mask(1, 8, 31).expand(2, 8, 31)
    a17 = T.randn(7, 1, 4, 4, dtype=torch.float32)
    T.randn(1, dtype=torch.float32).expand(31)
    T.randn(8, dtype=torch.float32)
    T.rand(8, dtype=torch.float32)
    T.randn(8, 1, dtype=torch.float32).transpose(-1, -2)
    T.mask(2, 8)
    return a0, a2, a7, a10, a15, a17


def inputs_resized(T):
    a0 = T.randn(7, 1, 3, 3, dtype=torch.float32)
    T.randint(-4, 5, 6, dtype=torch.int64)[..., ::2]
    a2 = T.randn(2, 31, 8, dtype=torch.float32)
    T.randn(31, 8, dtype=torch.float32)
    T.randn(2, 2, 31, 8, dtype=torch.float32)
    T.randn(2, 31, 8, dtype=torch.float32)
    T.randn(2, 31, 8, dtype=torch.float32)
    a7 = T.randn(2, 31, 8, dtype=torch.float32)
    T.mask(31, 31)
    T.randn(1, 31, 1, dtype=torch.float32)
    a10 = T.randn(2, 8, 31, dtype=torch.float32)
    T.randn(2, 8, 31, dtype=torch.float32)
    T.randn(2, 31, 8, dtype=torch.float32).transpose(-1, -2)
    T.mask(9, 8)[1:]
    T.randn(3, 8, 2, dtype=torch.float32)
    a15 = T.perm(2)[:1]
    T.mask(1, 8, 31).expand(2, 8, 31)
    a17 = T.randn(7, 1, 3, 3, dtype=torch.float32)
    T.randn(1, dtype=torch.float32).expand(31)
    T.randn(8, dtype=torch.float32)
    T.rand(8, dtype=torch.float32)
    T.randn(8, 1, dtype=torch.float32).transpose(-1, -2)
    T.mask(2, 8)
    return a0, a2, a7, a10, a15, a17
