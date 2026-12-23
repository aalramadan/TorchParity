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
    return {'nums': [3, -1, 6, 6, 1], 'point': Point(1, -1), 'tags': {8, 1}, 'epochs': Epochs(2), 'table': {'a': 0, 'b': None}, 'couple': Pair(2, 'q'), 'stream': iter([3]), 'name': 'abc', 'box': Box(2), 'pair': (0, 'q')}


def fn(x, data):
    nums_ = data['nums']
    point_ = data['point']
    tags_ = data['tags']
    epochs_ = data['epochs']
    table_ = data['table']
    couple_ = data['couple']
    stream_ = data['stream']
    name_ = data['name']
    box_ = data['box']
    pair_ = data['pair']
    n0 = x.shape[1:] if x.dim() else ()
    n1 = '-'.join(map(str, n0))
    n2 = set(name_)
    n3 = tags_.intersection(name_)
    n4 = list(stream_)
    n5 = x.tolist() if x.numel() < 8 else []
    n6 = list(table_.keys())
    n7 = Box.count
    STATE['k'] = n7
    n8 = sorted(n6, key=lambda s: (len(s), s))
    n9 = [v for v in n4 if (w := v * 2) > 2]
    n10 = [f() for f in [lambda: i for i in range(3)]]
    n11 = repr(n10)
    return x + 1, (n9, n10, n11, n5, n2)


def scenario(f, T):
    global COUNTER
    x = T.randn(3, 2)
    data = make_data()
    observed = [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    data['nums'].append(4)
    observed += [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    return observed
