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
    return {'couple': Pair(3, 'q'), 'point': Point(-2, 0), 'epochs': Epochs(1), 'pair': (0, 'p'), 'ratio': 0.1, 'count': 9, 'big': -9223372036854775808, 'flag': True}


def fn(x, data):
    couple_ = data['couple']
    point_ = data['point']
    epochs_ = data['epochs']
    pair_ = data['pair']
    ratio_ = data['ratio']
    count_ = data['count']
    big_ = data['big']
    flag_ = data['flag']
    if flag_:
        n0 = big_
    elif big_ > 3:
        n0 = -big_
    else:
        n0 = 0
    n1 = type(count_).__name__
    point_.tags.append(big_)
    n2 = list(itertools.batched(pair_, 2))
    del n2[0]
    n3 = f'{point_}'
    n4 = sorted(n3, key=lambda v: (type(v).__name__, str(v)))
    n5 = Point(n0, big_)
    n6 = n5.norm1()
    n7 = sorted(n2)
    n8 = {}
    for i, v in enumerate(n3):
        n8.setdefault(type(v).__name__, []).append(i)
    del n8[next(iter(n8))]
    x = torch.cat([x] * (n0 % 3 + 1))
    n9 = list(range(count_ % 7))
    return x + 1, (n0, n1, n2, n3, n4, n5, n6, n7, n8, n9)


def scenario(f, T):
    global COUNTER
    x = T.randn(5)
    data = make_data()
    observed = [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    return observed
