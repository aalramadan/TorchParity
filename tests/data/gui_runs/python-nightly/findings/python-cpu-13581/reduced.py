def make_data():
    return {'count': 9}

def fn(x, data):
    count_ = data['count']
    n0 = 0
    n1 = min(count_, n0, 3)
    n5 = bool(x.sum() > 0)
    return ((n1,),)

def scenario(f, T):
    x = T.randn(2, 1, 2)
    data = make_data()
    observed = [T.snap(f(x, data))]
    data['count'] = float(data['count']) / 2
    observed += [T.snap(f(x, data))]
    return observed
