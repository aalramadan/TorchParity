def make_data():
    return {'stream': iter([])}

def fn(x, data):
    stream_ = data['stream']
    n4 = list(stream_)
    n9 = [v for v in n4 if (w := (v * 2)) > 2]
    n10 = [f() for f in [lambda: i for i in range(3)]]
    return (x + 1,)

def scenario(f, T):
    x = T.randn(1, 2)
    data = make_data()
    observed = []
    observed += [T.snap(f(x, data))]
    return observed
