def make_data():
    return {'big': 9223372036854775807, 'count': 3}

def fn(x, data):
    big_ = data['big']
    count_ = data['count']
    n1 = count_ + big_
    x = x + n1
    return (x + 1,)

def scenario(f, T):
    x = T.randn()
    data = make_data()
    observed = [T.snap(f(x, data))]
    data['count'] = data['count'] + 1
    observed += [T.snap(f(x, data))]
    return observed
