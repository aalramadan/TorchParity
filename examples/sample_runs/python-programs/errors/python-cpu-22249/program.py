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
    return {'point': Point(0, 3), 'raw': b'xyz', 'nums': [5, 9, 1, 5], 'stream': iter([]), 'box': Box(-1), 'table': {'a': 0, 'b': [1]}, 'pair': (2, 'q'), 'epochs': Epochs(1), 'tags': set(), 'couple': Pair(0, 'p'), 'name': '', 'words': ['dd'], 'count': -5, 'big': 100000000000000000000, 'scale': -0.25, 'ratio': 2.5}


def fn(x, data):
    point_ = data['point']
    raw_ = data['raw']
    nums_ = data['nums']
    stream_ = data['stream']
    box_ = data['box']
    table_ = data['table']
    pair_ = data['pair']
    epochs_ = data['epochs']
    tags_ = data['tags']
    couple_ = data['couple']
    name_ = data['name']
    words_ = data['words']
    count_ = data['count']
    big_ = data['big']
    scale_ = data['scale']
    ratio_ = data['ratio']
    n0 = name_.endswith(('-', '-'))
    torch._dynamo.graph_break()
    n1 = big_ + 1
    del nums_[::2]
    n2 = collections.Counter(nums_) + collections.Counter(nums_)
    n3 = SubBox.make(n1)
    tags_.add(n3)
    n4 = name_.zfill(6)
    nums_.sort()
    n5 = map(abs, nums_)
    n6 = bool(x.sum() > 0)
    STATE['calls'] = STATE.get('calls', 0) + 1
    n7 = collections.Counter(n4) - collections.Counter(name_)
    n8 = n2.get('k') or n1
    return x + 1, (nums_, name_, n0, n1, n2, n3, n4, n6, n7, n8)


def scenario(f, T):
    global COUNTER
    x = T.randn(3, 2)
    data = make_data()
    observed = [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    OPTIONS.clear()
    observed += [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    data['tags'].clear()
    observed += [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]
    return observed
