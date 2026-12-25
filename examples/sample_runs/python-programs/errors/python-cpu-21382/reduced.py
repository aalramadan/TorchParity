class Box:
    count = 0

    def __init__(self, value):
        self.value = value

    def bump(self, k=1):
        self.value += k
        return self

def make_data():
    return {'big': 100000000000000000000, 'box': Box(5)}

def fn(x, data):
    big_ = data['big']
    box_ = data['box']
    n0 = box_.bump(big_)
    n6 = Box.count
    n7 = x.sum().item() + n6

def scenario(f, T):
    x = T.randn(1)
    data = make_data()
    observed = [T.snap(f(x, data))]
    data['big'] = float(data['big']) / 2
    observed += [T.snap(f(x, data))]
    return observed
