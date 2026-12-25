def make_data():
    return {'count': -4}

def fn(x, data):
    count_ = data['count']
    n0 = count_ ** 40
    data['tensor'] = x * 2

def scenario(f, T):
    x = T.randn(2, 1, 2)
    data = make_data()
    observed = [T.snap(f(x, data))]
    data['count'] = float(data['count']) / 2
    observed += [T.snap(f(x, data))]
    return observed
