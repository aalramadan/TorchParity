import copy
import re
import runpy
import sys
import torch


import dataclasses

@dataclasses.dataclass
class Point:
    x: int
    y: int = 0

def make_data():
    return {'point': Point(3, 1)}

def fn(x, data):
    point_ = data['point']
    point_.x, point_.y = (point_.y, point_.x)
    n3 = f'{point_}'
    return (x + 1, (n3,))

def scenario(f):
    x = torch.randn(())
    data = make_data()
    observed = [snap(f(x, data))]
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
    if type(value).__name__ == "deque":
        return type(value)([snap(v, (*seen, id(value))) for v in value], value.maxlen)
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def differs(a, b):
    # Values differ beyond rounding, in the sign of a zero, or in their form.
    if type(a) is type(b) is float:
        a, b = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if (a.dtype, a.shape, a.requires_grad) != (b.dtype, b.shape, b.requires_grad):
            return True
        if not (a.is_floating_point() or a.is_complex()):
            return not torch.equal(a, b)
        eps = torch.finfo(a.dtype).eps
        x, y = (torch.view_as_real(t.detach().to(torch.complex128).resolve_conj()) for t in (a, b))
        limit = (8 * eps * torch.minimum(x.abs(), y.abs())).clamp(min=16 * eps)
        near = (x == y) | (x.isnan() & y.isnan()) | ((x - y).abs() <= limit)
        same_sign = (x != 0) | (y != 0) | (x.signbit() == y.signbit())
        return not bool((near & same_sign).all())
    if type(a).__name__ != type(b).__name__:
        return True
    if isinstance(a, dict):
        return [*map(repr, a)] != [*map(repr, b)] or any(map(differs, a.values(), b.values()))
    if isinstance(a, (list, tuple)) or type(a).__name__ == "deque":
        bounds = [getattr(value, "maxlen", None) for value in (a, b)]
        return len(a) != len(b) or bounds[0] != bounds[1] or any(map(differs, a, b))
    if isinstance(a, (set, frozenset)):
        return sorted(map(repr, a)) != sorted(map(repr, b))
    if hasattr(a, "__dict__") and not callable(a):
        return differs(vars(a), vars(b))
    return re.sub(" at 0x[0-9a-f]+", "", repr(a)) != re.sub(" at 0x[0-9a-f]+", "", repr(b))


def run(compiled):
    program = runpy.run_path(__file__, run_name="program")
    torch.manual_seed(0)
    f = torch.compile(program["fn"], backend='eager') if compiled else program["fn"]
    return program["scenario"](f)[0]


if __name__ == "__main__":
    uncompiled = run(False)
    print("uncompiled result[1][0]:", uncompiled[1][0])
    compiled = run(True)
    print("compiled result[1][0]:  ", compiled[1][0])
    if differs(uncompiled[1][0], compiled[1][0]):
        sys.exit(1)
