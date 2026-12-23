import copy
import torch


def make_data():
    return {'count': 9}

def fn(x, data):
    count_ = data['count']
    n0 = 0
    n1 = min(count_, n0, 3)
    n5 = bool(x.sum() > 0)
    return ((n1,),)

def scenario(f):
    x = torch.randn((2, 1, 2))
    data = make_data()
    observed = [snap(f(x, data))]
    data['count'] = float(data['count']) / 2
    observed += [snap(f(x, data))]
    return observed


def snap(value, seen=()):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if id(value) in seen:
        return "<cycle>"
    if isinstance(value, dict):
        return {k: snap(v, (*seen, id(value))) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [snap(v, (*seen, id(value))) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def run(compiled):
    torch.manual_seed(0)
    f = torch.compile(fn, backend='eager') if compiled else fn
    return scenario(f)[1]


uncompiled = run(False)
print("uncompiled result[0][0]:", uncompiled[0][0])
compiled = run(True)
print("compiled result[0][0]:  ", compiled[0][0])
