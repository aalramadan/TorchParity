import torch

ISSUE = 185382
TITLE = "addcdiv_/addcmul_ wrong after .item() graph break in a loop"
DEVICE = "cuda"
CONFIG = "inductor"


def adam_step(param, grad, m, v, step_t):
    step_t.add_(1)
    m.mul_(0.9).add_(grad, alpha=0.1)
    v.mul_(0.999).addcmul_(grad, grad, value=0.001)
    step = step_t.item()  # graph break
    bc1 = 1 - 0.9**step
    bc2 = 1 - 0.999**step
    step_size = 0.001 / bc1
    denom = (v.sqrt() / (bc2**0.5)).add_(1e-8)
    param.addcdiv_(m, denom, value=-step_size)


def fn(param_data, grad_data):
    p = param_data.clone()
    g = grad_data.clone()
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    s = torch.tensor(0.0, device=p.device)
    for _ in range(3):
        adam_step(p, g, m, v, s)
    return p


def inputs(T):
    return T.randn(128), T.randn(128)
