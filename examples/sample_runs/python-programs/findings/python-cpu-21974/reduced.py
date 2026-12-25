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

def scenario(f, T):
    x = T.randn()
    data = make_data()
    observed = [T.snap(f(x, data))]
    return observed
