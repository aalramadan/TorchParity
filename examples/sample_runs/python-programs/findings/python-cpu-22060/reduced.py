import dataclasses

@dataclasses.dataclass
class Point:
    x: int
    y: int = 0
    tags: list = dataclasses.field(default_factory=list)

def make_data():
    return {'point': Point(-2, 0), 'big': -9223372036854775808}

def fn(data):
    point_ = data['point']
    big_ = data['big']
    point_.tags.append(big_)
    n3 = f'{point_}'
    n4 = sorted(n3, key=lambda v: (type(v).__name__, str(v)))
    return ((n4,),)

def scenario(f, T):
    data = make_data()
    observed = [T.snap(f(data))]
    return observed
