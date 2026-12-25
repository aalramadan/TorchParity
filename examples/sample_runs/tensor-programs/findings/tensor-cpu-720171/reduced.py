import torch
GRAD = False
CALLS = 1

def fn(a3):
    v2 = (a3 - a3.mean(-1, keepdim=True)) / (a3.var(-1, keepdim=True, correction=0) + 1e-06).sqrt()
    return (v2,)

def inputs(T):
    a3 = T.special(2, 2, 2, 1, 2, dtype=torch.float32, profile='limits')
    return (a3,)
