import collections
import contextlib
import dataclasses
import enum
import functools
import heapq
import itertools
import math
import operator
import typing

import torch

Pair = collections.namedtuple("Pair", "left right")


@dataclasses.dataclass
class Point:
    x: int
    y: int = 0
    tags: list = dataclasses.field(default_factory=list)

    def norm1(self):
        return abs(self.x) + abs(self.y)


class Box:
    count = 0

    def __init__(self, value):
        self.value = value
        Box.count += 1

    @property
    def double(self):
        return self.value * 2

    def __getitem__(self, i):
        return self.value + i

    def __len__(self):
        return 3

    def __iter__(self):
        return iter([self.value, self.value + 1])

    def __eq__(self, other):
        return isinstance(other, Box) and self.value == other.value

    def __hash__(self):
        return hash(self.value)

    def __repr__(self):
        return f"Box({self.value!r})"

    def __lt__(self, other):
        return self.value < other.value

    def __contains__(self, v):
        return v == self.value

    def __bool__(self):
        return bool(self.value)

    def bump(self, k=1):
        self.value += k
        return self


class SubBox(Box):
    def bump(self, k=1):
        return super().bump(2 * k)

    @classmethod
    def make(cls, v):
        return cls(v)

    @staticmethod
    def twice(v):
        return 2 * v


class Color(enum.Enum):
    RED = 1
    GREEN = 2
    BLUE = 3


class Level(enum.IntEnum):
    LOW = 1
    HIGH = 5


class Meter:
    def __get__(self, obj, objtype=None):
        return 7 if obj is None else obj.value * 10


class WithMeter:
    meter = Meter()

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f"WithMeter({self.value!r})"


class Fallback:
    def __getattr__(self, name):
        return len(name)


class Slotted:
    __slots__ = ("a", "b")

    def __init__(self, a, b):
        self.a = a
        self.b = b

    def __repr__(self):
        return f"Slotted({self.a!r}, {self.b!r})"


@typing.runtime_checkable
class HasValue(typing.Protocol):
    value: int


class MyError(Exception):
    pass


class Tracker:
    def __init__(self):
        self.log = []

    def __enter__(self):
        self.log.append("enter")
        return self

    def __exit__(self, *exc):
        self.log.append("exit")
        return False

    def __repr__(self):
        return f"Tracker({self.log!r})"


class MySet(set):
    def __iter__(self):
        return iter(sorted(super().__iter__(), reverse=True))


class MyList(list):
    def __len__(self):
        return super().__len__() + 1


class Epochs:
    def __init__(self, start=0):
        self.epoch = start

    def __iter__(self):
        self.epoch += 1
        return iter([self.epoch, self.epoch + 10])

    def __repr__(self):
        return f"Epochs({self.epoch})"


STATE = {"scale": 2, "calls": 0}
OPTIONS = [1, 2]
COUNTER = 0


def make_data():
    return {'ratio': -0.0, 'point': Point(-3, -3), 'couple': Pair(2, 'p'), 'scale': -0.25, 'count': 9, 'stream': iter([]), 'words': ['a', 'ccc', 'bb', 'dd'], 'epochs': Epochs(0)}


def fn(x, data):
    ratio_ = data['ratio']
    point_ = data['point']
    couple_ = data['couple']
    scale_ = data['scale']
    count_ = data['count']
    stream_ = data['stream']
    words_ = data['words']
    epochs_ = data['epochs']
    n0 = 0
    while n0 < count_ % 5:
        n0 += 1
    data.update(data)
    n1 = min(count_, n0, 3)
    n2 = int(-ratio_)
    match couple_:
        case int(v) if v > 0:
            n3 = 'positive'
        case [first, *rest]:
            n3 = (first, len(rest))
        case {'a': value}:
            n3 = value
        case str() as text:
            n3 = text.upper()
        case _:
            n3 = 'other'
    n4 = math.isqrt(abs(n0))
    x = x + x.shape[0] if x.dim() else x
    n5 = bool(x.sum() > 0)
    x = x * Color(3).value
    n6 = rest[::-1]
    try:
        n7 = 1 // (n1 - n1)
    except ZeroDivisionError as e:
        n7 = repr(e)
    n8 = SubBox.twice(n4)
    return x + 1, (n6, n7, n8, n0, n1)


def scenario(f, T):
    global COUNTER
    x = T.randn(2, 3, 2)
    data = make_data()
    observed = [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    data['count'] = float(data['count']) / 2
    observed += [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    OPTIONS.append(5)
    observed += [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    data['ratio'] = float(data['ratio']) / 2
    observed += [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    return observed
