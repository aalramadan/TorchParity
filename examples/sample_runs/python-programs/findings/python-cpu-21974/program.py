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
    return {'ratio': -0.0, 'flag': True, 'nums': [3, 1], 'pair': (3, 'q'), 'epochs': Epochs(1), 'tags': {1, 3, 5, 7}, 'raw': b'', 'name': 'Torch', 'table': {'a': 3, 'b': 'x'}, 'stream': iter([2, 5, 9]), 'words': ['bb', 'ccc', 'a'], 'scale': 2.0, 'point': Point(3, 1), 'box': Box(-2), 'count': 3, 'couple': Pair(0, -2)}


def fn(x, data):
    ratio_ = data['ratio']
    flag_ = data['flag']
    nums_ = data['nums']
    pair_ = data['pair']
    epochs_ = data['epochs']
    tags_ = data['tags']
    raw_ = data['raw']
    name_ = data['name']
    table_ = data['table']
    stream_ = data['stream']
    words_ = data['words']
    scale_ = data['scale']
    point_ = data['point']
    box_ = data['box']
    count_ = data['count']
    couple_ = data['couple']
    n0 = name_.removesuffix('a')
    words_.pop()
    n1 = name_.rstrip('b')
    n2 = n1.strip(' ')
    point_.x, point_.y = point_.y, point_.x
    n3 = f'{point_}'
    n4 = count_ / 3
    n5 = sorted(words_, key=lambda s: (len(s), s))
    n6 = [k for k, _ in itertools.groupby(sorted(nums_))]
    table_ |= data
    return x + 1, (nums_, name_, n0, n1, n2, n3, n4, n5, n6)


def scenario(f, T):
    global COUNTER
    x = T.randn()
    data = make_data()
    observed = [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    return observed
