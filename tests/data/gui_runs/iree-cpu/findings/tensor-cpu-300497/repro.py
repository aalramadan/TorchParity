import torch
import torch.nn.functional as F

def fn(a0):
    v1 = F.tanhshrink(a0)
    v2 = torch.log2(v1)
    return (v2,)

def inputs():
    a0 = torch.tensor([-3000.0, float('-inf'), -0.0, -1.0, float('nan'), 2.567232847213745, -0.4731197953224182, 0.3355507552623749, -1.6293259859085083, float('nan'), -0.47983425855636597, 0.5, 1.0, -2.5, -0.14067143201828003, 0.8057535886764526, -2.5, 0.6870502233505249, -0.8383153676986694, 0.0008918217499740422, 0.8418940901756287, -0.4000341594219208, 1.0394619703292847, -1.0, -0.24600094556808472, -0.0, 10000.0, -3000.0, -1.0449786186218262, -0.9565008282661438, 0.0, 0.7100865840911865]).requires_grad_()
    return (a0,)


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
    print("largest difference:", (uncompiled[0].double() - compiled[0].double()).abs().max().item())
