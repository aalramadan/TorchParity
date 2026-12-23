import copy
import runpy
import torch


class Box:
    count = 0

    def __init__(self, value):
        self.value = value
        Box.count += 1

    def __hash__(self):
        return hash(self.value)

    def bump(self, k=1):
        self.value += k
        return self

def make_data():
    return {'tags': {8, 0, 3, 4}, 'box': Box(3)}

def fn(x, data):
    tags_ = data['tags']
    box_ = data['box']
    box_.bump()
    tags_.add(box_)
    return (x + 1,)

def scenario(f):
    x = torch.randn((1,))
    data = make_data()
    observed = [snap(f(x, data))]
    observed += [snap(f(x, data)), snap(data)]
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
    program = runpy.run_path(__file__, run_name="program")
    torch.manual_seed(0)
    f = torch.compile(program["fn"], backend='eager') if compiled else program["fn"]
    return program["scenario"](f)[2]


if __name__ == "__main__":
    uncompiled = run(False)
    print("uncompiled result['tags']:", uncompiled['tags'])
    compiled = run(True)
    print("compiled result['tags']:  ", compiled['tags'])
