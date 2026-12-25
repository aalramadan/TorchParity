class Box:

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f'Box({self.value!r})'

    def bump(self, k=1):
        self.value += k
        return self

def make_data():
    return {'box': Box(-1), 'count': 9}

def fn(x, data):
    box_ = data['box']
    count_ = data['count']
    n0 = box_.bump(count_)
    n3 = f'{box_}'
    return (x + 1, (n3,))

def scenario(f, T):
    x = T.randn(1, 2)
    data = make_data()
    observed = [T.snap(f(x, data))]
    observed += [T.snap(f(x, data))]
    return observed
