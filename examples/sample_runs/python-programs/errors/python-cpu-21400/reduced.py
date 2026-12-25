def make_data():
    return {'big': -9223372036854775808}

def fn(x, data):
    big_ = data['big']
    n0 = big_ ** 2
    n10 = x.sum().item() + big_

def scenario(f, T):
    x = T.randn(1)
    data = make_data()
    observed = [T.snap(f(x, data))]
    data['big'] = float(data['big']) / 2
    observed += [T.snap(f(x, data))]
    return observed
