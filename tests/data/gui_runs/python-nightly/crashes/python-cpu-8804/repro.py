import copy
import torch


def make_data():
    return {'stream': iter([])}

def fn(x, data):
    stream_ = data['stream']
    n4 = list(stream_)
    n9 = [v for v in n4 if (w := (v * 2)) > 2]
    n10 = [f() for f in [lambda: i for i in range(3)]]
    return (x + 1,)

def scenario(f):
    x = torch.randn((1, 2))
    data = make_data()
    observed = []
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
    return scenario(f)


uncompiled = run(False)
print("uncompiled result:", uncompiled)
compiled = run(True)
print("compiled result:  ", compiled)
