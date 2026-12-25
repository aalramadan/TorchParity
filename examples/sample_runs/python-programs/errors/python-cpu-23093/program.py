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
    return {'point': Point(-3, 1), 'raw': b'xyz', 'ratio': 1e+308, 'flag': False, 'pair': (1, 'q'), 'words': ['red', 'dd'], 'box': Box(0), 'big': 100000000000000000000, 'tags': {0}, 'name': 'x1y2'}


def fn(x, data):
    point_ = data['point']
    raw_ = data['raw']
    ratio_ = data['ratio']
    flag_ = data['flag']
    pair_ = data['pair']
    words_ = data['words']
    box_ = data['box']
    big_ = data['big']
    tags_ = data['tags']
    name_ = data['name']
    n0 = int(flag_)
    n1 = f'{tags_}' if len(tags_) < 2 else ''
    n2 = len(box_)
    n3 = ratio_ + big_
    x = x * math.cos(n3)
    n4 = WithMeter.meter
    tags_.difference_update(name_)
    n5 = pair_[::-1]
    n6 = math.frexp(n3)[0]
    n7 = list(itertools.islice(itertools.count(n4, 2), 3))
    return x + 1, (name_, n0, n1, n2, n3, n4, n5, n6, n7)


def scenario(f, T):
    global COUNTER
    x = T.randn(3, 2)
    data = make_data()
    observed = [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    data['big'] = float(data['big']) / 2
    observed += [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    return observed
