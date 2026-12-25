class Box:

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return hash(self.value)

class SubBox(Box):

    @classmethod
    def make(cls, v):
        return cls(v)

def make_data():
    return {'tags': set(), 'big': 100000000000000000000}

def fn(x, data):
    tags_ = data['tags']
    big_ = data['big']
    n1 = big_ + 1
    n3 = SubBox.make(n1)
    tags_.add(n3)
    n6 = bool(x.sum() > 0)

def scenario(f, T):
    x = T.randn(1, 2)
    data = make_data()
    observed = [T.snap(f(x, data))]
    return observed
