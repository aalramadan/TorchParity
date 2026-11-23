ISSUE = 197860
TITLE = "bound method inlined without a guard on the code object of its function"
DEVICE = "cpu"
CONFIG = "eager"


def first(self, x):
    return x * 2.0


def second(self, x):
    return x * 9.0


class Model:
    m = first


model = Model()


def fn(x):
    return model.m(x)


def scenario(f, T):
    x = T.tensor([1.0, 2.0, 3.0])
    before = T.snap(f(x))
    Model.m.__code__ = second.__code__
    after = T.snap(f(x))
    return [before, after]
