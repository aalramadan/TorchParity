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

def scenario(f, T):
    x = T.randn(1)
    data = make_data()
    observed = [T.snap(f(x, data))]
    observed += [T.snap(f(x, data)), T.snap(data)]
    return observed
