def fn(x, n):
    return x + 1, format(n, "b"), format(2.5, ".2e")


def inputs(T):
    return T.randn(3), 10
