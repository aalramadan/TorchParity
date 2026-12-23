import torch

def fn(a3):
    v1 = a3.sum(dim=(2, 0), keepdim=True)
    v1.fill_(0.5)
    v6 = v1.sum().item()
    return (v6,)

def inputs():
    torch.randn((1, 1, 1), dtype=torch.complex64).to(torch.complex64)
    a3 = torch.randn((2, 1, 1, 1, 2)).to(torch.bfloat16).requires_grad_()
    torch.randn((1,)).to(torch.bfloat16).requires_grad_().expand(16)
    torch.randn((1,)).to(torch.bfloat16)
    torch.rand((1,)).to(torch.bfloat16)
    torch.randn((1, 1, 1, 1, 1)).to(torch.bfloat16).requires_grad_()
    torch.randn((1, 1, 1, 1)).to(torch.bfloat16).requires_grad_().transpose(-1, -2)
    torch.rand((1, 1, 1, 1, 1)) < 0.5
    return (a3,)


def run(compiled):
    torch.manual_seed(0)
    f = torch.compile(fn, backend='iree_turbine', dynamic=False) if compiled else fn
    args = inputs()
    out = f(*args)
    return out


with torch.no_grad():
    uncompiled = run(False)
    print("uncompiled result[0]:", uncompiled[0])
    compiled = run(True)
    print("compiled result[0]:  ", compiled[0])
