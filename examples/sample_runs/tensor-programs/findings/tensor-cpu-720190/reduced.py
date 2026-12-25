import torch
import torch.nn.functional as F
GRAD = False
CALLS = 1

def fn(a1, a3):
    v0 = torch.ones((4,), dtype=a1.dtype, device=a1.device) + a1
    v0.fill_(-0.0)
    v3 = F.layer_norm(v0, (4,), a3, None, eps=1e-06)
    return (v3,)

def inputs(T):
    a1 = T.tensor([-1.0297021865844727, -0.5007584095001221, 0.2733677327632904, -0.9180999994277954], dtype=torch.float32)
    a3 = T.tensor([2.149122476577759, 1.638906478881836, 1.2827329635620117, -0.5574536323547363], dtype=torch.float32)
    return (a1, a3)
