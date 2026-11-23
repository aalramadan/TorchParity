ISSUE = 197110
TITLE = "str(KeyError) inside a traced region omits the quotes CPython adds"
DEVICE = "cpu"
CONFIG = "eager"


def fn(x):
    try:
        raise KeyError("k")
    except KeyError as e:
        first = (str(e), f"key error: {e}")
    d = {}
    try:
        d["missing"]
    except KeyError as e:
        return x, first, str(e)


def inputs(T):
    return (T.tensor([0.0]),)
