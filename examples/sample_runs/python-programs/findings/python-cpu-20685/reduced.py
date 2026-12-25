def make_data():
    return {'nums': [7, 7], 'stream': iter([])}

def fn(data):
    nums_ = data['nums']
    stream_ = data['stream']
    nums_.remove(nums_[0])
    n1 = [a + b for a, b in zip(nums_, reversed(nums_))]
    for v in stream_:
        n3.append(v)
        if len(n3) > 1:
            break
    return ((n1,),)

def scenario(f, T):
    data = make_data()
    observed = [T.snap(f(data))]
    return observed
