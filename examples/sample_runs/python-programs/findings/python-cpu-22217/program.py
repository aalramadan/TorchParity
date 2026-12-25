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
    return {'pair': (3, 'p'), 'couple': Pair(2, -2), 'words': ['bb', 'ccc'], 'raw': b'ab', 'box': Box(5), 'stream': iter([4, 3, 1]), 'scale': 2.0, 'name': 'Torch', 'big': 9223372036854775807, 'flag': True, 'table': {'a': 0, 'b': 2.5}, 'count': 3, 'epochs': Epochs(1), 'nums': [8, -1, 5, -1]}


def fn(x, data):
    pair_ = data['pair']
    couple_ = data['couple']
    words_ = data['words']
    raw_ = data['raw']
    box_ = data['box']
    stream_ = data['stream']
    scale_ = data['scale']
    name_ = data['name']
    big_ = data['big']
    flag_ = data['flag']
    table_ = data['table']
    count_ = data['count']
    epochs_ = data['epochs']
    nums_ = data['nums']
    name_ += 'a'
    n0 = [a + b for a, b in zip(nums_, reversed(nums_))]
    big_ += count_
    n1 = count_ + big_
    def make(k):
        def inner(v):
            return v * k
        return inner
    n2 = [make(i)(count_) for i in range(3)]
    x = x + n1
    n3 = n1 in words_
    n4 = round(scale_, -1)
    n5 = x.ndim * n1
    def gen(n):
        for i in range(n):
            yield i * i
    n6 = list(gen(n1 % 6))
    return x + 1, (name_, nums_, n0, n1, n2, n3, n4, n5, n6)


def scenario(f, T):
    global COUNTER
    x = T.randn()
    data = make_data()
    observed = [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    data['scale'] = float(data['scale']) / 2
    observed += [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    data['count'] = data['count'] + 1
    observed += [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    data['words'].reverse()
    observed += [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    return observed
