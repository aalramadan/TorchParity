import torch
import torch.nn.functional as F

GRAD = True
CALLS = 3

def fn(a0, a1, a2, a5, a7, a9, a10, a14, a15, a16, a17, a26):
    v0 = torch.take_along_dim(a0, a5, 0)
    v1 = torch.take(a1, a7)
    v2 = torch.einsum('ij,jk->ik', a1, a9)
    v3 = torch.linalg.vector_norm(a10, ord=2, dim=-1)
    v4 = a2.scatter_reduce(1, a14, a15, reduce='prod', include_self=True)
    v5 = torch.cond((v0 > 0).any(), lambda a: a.sigmoid(), lambda a: torch.tanh(a), (v0,))
    with torch.inference_mode():
        v6 = v5.sigmoid()
    v6 = v6.clone()
    v7 = torch.isclose(v5, a16)
    v8 = F.cosine_similarity(v6, a17, dim=-1)
    v9 = F.conv1d(v6, a26, padding=0)
    return v1, v2, v3, v4, v7, v8, v9.detach()


def inputs(T):
    a0 = T.special(9, 2, 8, dtype=torch.float16, requires_grad=True, profile='special')
    a1 = T.special(1, 32, dtype=torch.float16, requires_grad=True, profile='special')
    a2 = T.special(9, 2, 8, dtype=torch.float16, requires_grad=True, profile='special')
    T.randint(0, 9, 6)
    T.randint(0, 144, 6)
    a5 = T.randint(0, 9, 6, 2, 8)
    T.randint(0, 32, 31)
    a7 = T.randint(0, 32, 31)
    T.randint(0, 32, 1, 31)
    a9 = T.special(1, 8, dtype=torch.float16, requires_grad=True, profile='special').expand(32, 8)
    a10 = T.special(1, 8, dtype=torch.float16, requires_grad=True, profile='special')
    T.perm(2)[:2]
    T.randint(0, 2, 1)
    T.special(9, 2, 8, dtype=torch.float16, requires_grad=True, profile='special')
    a14 = T.rand(9, 2, 8).argsort(dim=1).narrow(1, 0, 2)
    a15 = T.special(9, 2, 8, dtype=torch.float16, requires_grad=True, profile='special')
    a16 = T.special(6, 2, 16, dtype=torch.float16, requires_grad=True, profile='special')[..., ::2]
    a17 = T.special(6, 2, 8, dtype=torch.float16, requires_grad=True, profile='special')
    T.special(6, 2, 8, dtype=torch.float16, requires_grad=True, profile='special')
    T.special(1, 2, 8, dtype=torch.float16, requires_grad=True, profile='special').expand(6, 2, 8)
    T.mask(2, 2)
    T.special(3, 2, 2, dtype=torch.float16, requires_grad=True, profile='special').transpose(-1, -2)
    T.special(6, 2, 8, dtype=torch.float16, requires_grad=True, profile='special')
    T.special(6, 8, 2, dtype=torch.float16, requires_grad=True, profile='special').transpose(-1, -2)
    T.special(6, 2, 8, dtype=torch.float16, requires_grad=True, profile='special')
    T.mask(2, 2)
    a26 = T.special(3, 2, 2, dtype=torch.float16, requires_grad=True, profile='special')
    return a0, a1, a2, a5, a7, a9, a10, a14, a15, a16, a17, a26
