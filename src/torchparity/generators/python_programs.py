import collections
import random
import re
import types

import torch

from torchparity.check_program import run_program
from torchparity.found_bugs import switched_on
from torchparity.program_loader import Program
from torchparity.tensor_inputs import TensorFactory

HEADER = """import collections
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
"""

HELPERS = """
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
"""

# Templates that hit a bug that the project already found; fuzz switches them on once the bug is gone.
FOUND_BUG_TEMPLATES = {
    "format-spec": {"str": ("format($a, 'b')", "format($f, '.2e')")},
    "protocol-new-object": {"dict": ("vars(Box($a))",)},
    "max-int-float": {"float": ("max($a / 2, $b)", "min($b, $a * 1.0)")},
    "fstring-stale": {"str": ("f'{$list}'", "f'{$d}'")},
    "set-of-new-objects": {"set": ("{Box($a), Box($b)}",)},
    "pow-intenum": {"int": ("pow(Level.HIGH, $k, 7)",)},
    "float-mod-discard": {"float": ("$f % 0.75",)},
    "popitem-second-call": {"mutate": ("$d.popitem()",)},
    "max-int-tensor": {"int": ("max($a, x.sum())",), "bool": ("$a in [x.sum()]",)},
    "format-code-dynamic": {"str": ("f'{$f:.3f}'", "f'{$a:05d}'")},
}
INT_EXPR = (
    "$a + $b",
    "$a - $b",
    "$a * $b",
    "$a // $z",
    "$a % $z",
    "-$a",
    "abs($a)",
    "$a ** 2",
    "$a << 2",
    "$a >> 1",
    "$a & $b",
    "$a | $b",
    "$a ^ $b",
    "~$a",
    "divmod($a, $z)[0]",
    "divmod($a, $z)[1]",
    "max($a, $b)",
    "min($a, $b, 3)",
    "int($f)",
    "round($f)",
    "math.floor($f)",
    "math.ceil($f)",
    "math.trunc($f)",
    "math.gcd($a, $b)",
    "math.comb(abs($a) % 8, 2)",
    "math.isqrt(abs($a))",
    "len($seq)",
    "sum($nums)",
    "max($nums)",
    "min($nums, default=-1)",
    "$list.count($a)",
    "$s.find($ch)",
    "$s.count($ch)",
    "len($d)",
    "int($flag)",
    "$a if $flag else $b",
    "operator.add($a, $b)",
    "functools.reduce(operator.mul, $nums, 1)",
    "sum(1 for v in $seq if v)",
    "next(iter($seq), 0)",
    "$a.bit_length()",
    "x.dim()",
    "x.numel()",
    "len(x.shape)",
    "x.ndim * $a",
    "round($f, -1)",
    "int(str(abs($a))[::-1])",
    "sorted($nums)[-1]",
    "$tup.count($a)",
    "len($set)",
    "STATE['scale'] * $a",
    "len(OPTIONS)",
    "COUNTER + $a",
    "Box.count",
    "Level.HIGH + $a",
    "Color($k).value",
    "SubBox.twice($a)",
    "len($box)",
    "$box[$a]",
    "$point.norm1()",
    "WithMeter($a).meter",
    "WithMeter.meter",
    "Fallback().something",
    "Slotted($a, $b).a",
    "functools.partial(operator.add, $a)($b)",
    "(lambda v, k=$a: v + k)($b)",
    "hash(($a, $b)) == hash(($a, $b))",
    "len(MyList($seq))",
    "$intpair.left + $intpair.right",
    "len($bytes)",
    "$flag + $flag",
    "next($iter, -1)",
    "sum($iter)",
    "len(list($iter))",
    "sum($epochs)",
    "$epochs.epoch",
    "max($epochs)",
    "$a ** 40",
    "2 ** 64 + $a",
    "(-$a - 1) // 3",
    "(-$a - 1) % 3",
    "divmod(-$a - 7, 4)[0]",
    "-7 // $z",
    "-7 % $z",
    "round(-2.5) + round(3.5) + $a",
    "int($f * 1e10)",
    "int(-$f)",
    "$a * 10 ** 18",
    "(1 << 63) - $a",
    "math.floor(-$f)",
    "round($a, -1)",
    "int(float($a) * 0.1)",
    "min($nums, key=abs)",
    "$s.rfind($ch)",
    "len($s.split())",
)
FLOAT_EXPR = (
    "$a / $z",
    "$f * 1.5",
    "$f + $a",
    "float($a)",
    "math.sqrt(abs($f))",
    "math.exp(min($f, 5.0))",
    "math.log(abs($f) + 1)",
    "math.log(abs($a) + 2, 2)",
    "math.fsum($nums)",
    "round($f, 2)",
    "math.copysign($f, -1)",
    "math.fmod($f, 3)",
    "math.hypot($f, $a)",
    "abs($f)",
    "math.pi * $a",
    "float('inf') if $flag else $f",
    "sum($nums) / max(len($nums), 1)",
    "math.radians($f)",
    "$f // 0.5",
    "-$f",
    "float(len($s))",
    "math.floor($f) + 0.25",
    "$f ** 2",
    "1 / (abs($f) + 1)",
    "math.ldexp($f, 2)",
    "math.frexp($f)[0]",
    "math.prod($nums) * 0.5",
    "$a * 1e-3",
    "divmod($f, -1.5)[1]",
    "round($f, 3)",
    "$f % -2.5",
    "-$f // 1.5",
    "float(2 ** 53 + $a)",
    "math.fmod(-$f, 2)",
    "$a / 3 * 3",
    "1e308 * ($a % 2 + 1)",
    "-0.0 * $f",
)
BOOL_EXPR = (
    "math.isclose($f, $g)",
    "$f.is_integer()",
    "math.isfinite($f)",
    "$a in $set",
    "$a in $list",
    "$ch in $s",
    "$s.startswith(($ch, $ch2))",
    "$s.isdigit()",
    "$a > $b",
    "$a == $b",
    "$s == $s2",
    "$list == $list2",
    "$d == $d2",
    "$set <= $set2",
    "$set.isdisjoint($set2)",
    "$tup < ($a,)",
    "isinstance($any, int)",
    "isinstance($any, int | str)",
    "isinstance($any, (list, tuple))",
    "issubclass(SubBox, Box)",
    "type($any) is int",
    "callable($any)",
    "hasattr($box, 'value')",
    "bool($box)",
    "$box == Box($a)",
    "$box < Box($b)",
    "$a in $box",
    "$key in $d",
    "not $flag",
    "$flag and $flag2",
    "any(v > 1 for v in $nums)",
    "all($seq)",
    "$a is $a",
    "$s.isidentifier()",
    "$point == Point($a)",
    "MySet($nums) == set($nums)",
    "Color($k) is Color.RED",
    "x.is_contiguous()",
    "x.requires_grad",
    "x.dtype == torch.float32",
    "x.is_floating_point()",
    "$s.isalpha()",
    "$s.endswith(($ch, $ch2))",
    "$s.islower()",
)
STR_EXPR = (
    "str($any)",
    "repr($any)",
    "f'{$a}-{$s}'",
    "f'{$a:>5}'",
    "f'{$s!r}'",
    "'-'.join(map(str, $seq))",
    "$s.upper()",
    "$s.lower()",
    "$s[::-1]",
    "$s.replace($ch, $ch2)",
    "$s.strip($ch)",
    "$s * 2",
    "$s + $lit",
    "$s.zfill(6)",
    "$s.center(9, '*')",
    "$s.title()",
    "'%s:%d' % ($s, $a)",
    "'{}-{}'.format($a, $s)",
    "str($a).rjust(4, '0')",
    "chr(65 + abs($a) % 26)",
    "type($any).__name__",
    "str(x.shape)",
    "str(x.dtype)",
    "$s.casefold()",
    "$s.removeprefix($ch)",
    "$s.swapcase()",
    "$s[$a % 3:]",
    "f'{$box}'",
    "f'{$point}'",
    "str(Color($k))",
    "Color($k).name",
    "str(Level.LOW)",
    "f'{$f!r:>12}'",
    "$s.ljust(7, '.')",
    "' '.join(sorted($strs))",
    "$s.expandtabs(2)",
    "$bytes.decode()",
    "f'{$tup}'",
    "f'{$set}' if len($set) < 2 else ''",
    "$s.partition($ch)[0]",
    "$s.rsplit($ch, 1)[-1]",
    "str($pair)",
    "repr($box)",
    "f'{$a=}'",
    "str(x.device)",
    "$s.capitalize()",
    "$s.rstrip($ch)",
    "$s.translate(str.maketrans('ab', 'ba'))",
    "' '.join(reversed($s.split()))",
    "$s.replace($ch, '', 1)",
    "$s.rjust(6, $ch)",
    "'|'.join($strs)",
    "$s.encode().hex()",
    "'%s-%s' % ($s, $s2)",
    "$s.split($ch, 1)[0]",
    "$s[::-2]",
    "$s[-1:0:-1]",
    "'{0}{1}{0}'.format($s, $a)",
    "$s.removesuffix($ch)",
    "max($strs, key=len)",
    "min($strs, key=lambda s: (len(s), s))",
    "repr($epochs)",
)
LIST_EXPR = (
    "sorted($seq)",
    "sorted($nums, reverse=True)",
    "sorted($nums, key=lambda v: -v)",
    "sorted($strs, key=len)",
    "list(reversed($seq))",
    "$list[::2]",
    "$list[1:]",
    "$list + $list2",
    "[v * 2 for v in $nums]",
    "[v for v in $nums if v % 2]",
    "list(map(abs, $nums))",
    "list(filter(None, $seq))",
    "list(zip($seq, $seq2))",
    "list(enumerate($seq, start=1))",
    "list(itertools.accumulate($nums))",
    "list(itertools.accumulate($nums, operator.mul))",
    "list(itertools.product($short, repeat=$r))",
    "list(itertools.product($short, $short2))",
    "list(itertools.combinations($short, 2))",
    "list(itertools.permutations($short, 2))",
    "list(itertools.chain($seq, $seq2))",
    "list(itertools.islice($seq, 1, None, 2))",
    "[k for k, _ in itertools.groupby(sorted($nums))]",
    "list(itertools.zip_longest($seq, $seq2, fillvalue=0))",
    "list(itertools.starmap(operator.add, zip($nums, $nums)))",
    "list(itertools.takewhile(lambda v: v < 3, $nums))",
    "list(itertools.dropwhile(lambda v: v < 3, $nums))",
    "list(itertools.pairwise($seq))",
    "list(itertools.batched($seq, 2))",
    "list(itertools.compress($seq, [1, 0, 1]))",
    "list(itertools.repeat($a, 3))",
    "list(itertools.islice(itertools.cycle($short), 5))",
    "list(itertools.islice(itertools.count($a, 2), 3))",
    "list(range($a % 7))",
    "list(range(0, $b % 9, 2))",
    "list(range(5))[::-1]",
    "$list.copy()",
    "[*$seq, *$seq2]",
    "[[v, w] for v in $short for w in $short2]",
    "list($d.items())",
    "list($d.keys())",
    "list($d.values())",
    "sorted($set)",
    "list(collections.Counter($seq).most_common(2))",
    "list(collections.deque($seq, maxlen=2))",
    "heapq.nsmallest(2, $nums)",
    "list(dict.fromkeys($seq))",
    "list(map(lambda a, b: a * b, $nums, $nums2))",
    "[$a] * 3",
    "list(x.shape)",
    "$s.split($ch)",
    "sorted($s)",
    "list($box)",
    "[c.value for c in Color]",
    "[f() for f in [lambda i=i: i * 2 for i in range(3)]]",
    "[f() for f in [lambda: i for i in range(3)]]",
    "functools.reduce(lambda acc, v: acc + [v * 2], $nums, [])",
    "list(MySet($nums))",
    "[*map(str, $nums)]",
    "list(range($a % 4)) * 2",
    "sorted($d, key=str)",
    "list(itertools.chain.from_iterable([$short, $short2]))",
    "list(sorted($nums, key=abs))[:2]",
    "list($s)",
    "[ord(c) for c in $s]",
    "[x.size(i) for i in range(x.dim())]",
    "list($iter)",
    "[next($iter, -1), next($iter, -1)]",
    "list(zip($iter, $seq))",
    "list(itertools.islice($iter, 2))",
    "list($epochs)",
    "[v for v in $epochs]",
    "(lambda c: [next(c) for _ in range(3)])(itertools.cycle($epochs)) + [$epochs.epoch]",
    "sorted($seq, key=lambda v: (type(v).__name__, str(v)))",
    "sorted($strs, key=str.lower)",
    "sorted($nums, key=lambda v: (v % 3, -v))",
    "sorted($d.items(), key=lambda kv: str(kv))",
    "sorted($strs, key=lambda s: s[::-1], reverse=True)",
    "sorted(enumerate($nums), key=operator.itemgetter(1))",
    "$list[::-1]",
    "$list[::-2]",
    "$list[-2::-1]",
    "$list[-1:-4:-1]",
    "list(map(lambda p: p[0] * p[1], enumerate(reversed($nums))))",
    "[i for i, v in enumerate($seq) if v]",
    "list(zip(*zip($seq, $seq2)))",
    "list(filter(lambda v: v % 2, map(abs, $nums)))",
    "list(reversed(list(enumerate($seq))))",
    "[a + b for a, b in zip($nums, reversed($nums))]",
)
DICT_EXPR = (
    "dict($d)",
    "{**$d, $key: $a}",
    "$d | $d2",
    "dict(zip($strs, $seq))",
    "{k: v for k, v in $d.items() if v}",
    "dict.fromkeys($seq, $a)",
    "collections.OrderedDict($d)",
    "collections.defaultdict(int, $d)",
    "collections.Counter($seq)",
    "collections.Counter($s)",
    "dict(sorted($d.items(), key=str))",
    "dict(enumerate($seq))",
    "{v: i for i, v in enumerate($seq)}",
    "dataclasses.asdict($point)",
    "$pair._asdict()",
    "collections.Counter($nums) + collections.Counter($nums2)",
    "collections.Counter($s) - collections.Counter($s2)",
    "{**STATE}",
    "dict(STATE, extra=$a)",
    "dict(zip(reversed($strs), $nums))",
    "dict(enumerate(reversed($seq)))",
)
SET_EXPR = (
    "set($seq)",
    "$set | $set2",
    "$set & $set2",
    "$set - $set2",
    "$set ^ $set2",
    "frozenset($seq)",
    "{v % 3 for v in $nums}",
    "$set.union($seq)",
    "$set.intersection($seq)",
    "set($s)",
    "set($d)",
    "$d.keys() & $d2.keys()",
    "$d.keys() - {$key}",
    "$d.keys() | $d2.keys()",
    "MySet($nums)",
)
TUPLE_EXPR = (
    "tuple($seq)",
    "$tup[1:]",
    "$tup + ($a,)",
    "$tup * 2",
    "($a, $s)",
    "divmod($a, $z)",
    "tuple(sorted($seq))",
    "(*$seq, $a)",
    "Pair($a, $b)",
    "$pair._replace(left=$a)",
    "Pair._make([$a, $b])",
    "$s.partition($ch)",
    "tuple(x.shape)",
    "x.shape[1:] if x.dim() else ()",
    "tuple(zip(*[$short, $short]))",
    "x.stride()",
    "math.frexp($f)",
    "tuple(map(len, $strs))",
    "$tup[::-1]",
)
OBJECT_EXPR = (
    "Box($a)",
    "SubBox.make($a)",
    "Point($a, $b)",
    "dataclasses.replace($point, x=$b)",
    "$box.bump($a)",
    "Slotted($a, $s)",
    "Tracker()",
    "Color($k)",
    "Level($k2)",
    "WithMeter($a)",
    "iter($seq)",
    "reversed($list)",
    "(v * v for v in $nums)",
    "map(abs, $nums)",
    "enumerate($seq)",
)
MUTATE = (
    "$list.append($any)",
    "$list.extend($seq)",
    "$list.insert($a, $any)",
    "$list.pop()",
    "$list.pop(0)",
    "$list.remove($list[0])",
    "$list.sort()",
    "$list.sort(key=str, reverse=True)",
    "$list.reverse()",
    "$list[0] = $any",
    "$list[1:3] = $seq",
    "del $list[0]",
    "del $list[::2]",
    "$list += $seq",
    "$list *= 2",
    "$list.clear()",
    "$d[$key] = $any",
    "$d.update($d2)",
    "$d.setdefault($key, $any)",
    "$d.pop($key, None)",
    "del $d[next(iter($d))]",
    "$d |= $d2",
    "$set.add($hashable)",
    "$set.discard($hashable)",
    "$set.update($seq)",
    "$set.difference_update($seq)",
    "$box.value = $a",
    "$box.bump()",
    "$point.tags.append($a)",
    "$point.x += $a",
    "STATE['calls'] = STATE.get('calls', 0) + 1",
    "STATE[$key] = $a",
    "OPTIONS.append($a)",
    "OPTIONS[:] = $nums",
    "Box.count += 1",
    "setattr($box, 'extra', $a)",
    "$a += $b",
    "$s += $ch",
    "$f *= 2",
    "$nums.sort()",
    "$list[-1:] = []",
    "$list.sort(key=lambda v: (type(v).__name__, str(v)))",
    "$point.x, $point.y = $point.y, $point.x",
    "$box.value = [$box.value]",
)
BLOCKS = (
    "$n = []\nfor v in $seq:\n    if v == $a:\n        break\n    $n.append(v)\nelse:\n    $n.append(-1)",
    "try:\n    $n = $d[$key]\nexcept KeyError as e:\n    $n = str(e)",
    "try:\n    raise MyError($a)\nexcept MyError as e:\n    $n = e.args\nfinally:\n    $list.append('done')",
    "try:\n    $n = 1 // ($a - $a)\nexcept ZeroDivisionError as e:\n    $n = repr(e)",
    "try:\n    $n = [1, 2][$a]\nexcept IndexError:\n    $n = -1\nelse:\n    $n += 100",
    "$n = 0\nwhile $n < $a % 5:\n    $n += 1",
    "with Tracker() as tr:\n    $n = len(tr.log)\n$n2 = tr.log",
    "with contextlib.suppress(KeyError):\n    $d.pop('missing')\n$n = len($d)",
    # A list in scope may hold a string by a later call, and the int in scope may reach 2**63.
    "def g(v, k=$a % 4):\n    return v * k\n$n = [g(v) for v in $nums]",
    "def gen(n):\n    for i in range(n):\n        yield i * i\n$n = list(gen($a % 6))",
    "def gen2():\n    yield from $seq\n    yield $a\n$n = list(gen2())",
    "counter = 0\ndef inc():\n    nonlocal counter\n    counter += 1\n    return counter\n$n = [inc(), inc(), counter]",
    "global COUNTER\nCOUNTER += $a\n$n = COUNTER",
    "match $any:\n    case int(v) if v > 0:\n        $n = 'positive'\n"
    "    case [first, *rest]:\n        $n = (first, len(rest))\n"
    "    case {'a': value}:\n        $n = value\n"
    "    case str() as text:\n        $n = text.upper()\n    case _:\n        $n = 'other'",
    "$n = {}\nfor i, v in enumerate($seq):\n    $n.setdefault(type(v).__name__, []).append(i)",
    "$n = [v for v in $nums if (w := v * 2) > 2]",
    "$n = sorted($strs, key=lambda s: (len(s), s))",
    "if $flag:\n    $n = $a\nelif $a > 3:\n    $n = -$a\nelse:\n    $n = 0",
    "$n, *$n2 = $seq if len($seq) else [0]",
    "$n = $d.get($key) or $a",
    "torch._dynamo.graph_break()\n$n = $a + 1",
    "$n = x.sum().item() + $a",
    "$n = bool(x.sum() > 0)",
    "$n = x.tolist() if x.numel() < 8 else []",
    "$n = [t.sum() for t in x.unbind(0)] if x.dim() else []",
    "list(itertools.product($iter, repeat=0))\n$n = next($iter, -1)",
    "$n = []\nfor v in $iter:\n    $n.append(v)\n    if len($n) > 1:\n        break",
    "$n = $a\ndef add(v):\n    return v + $n\n$n = $b\n$n2 = add(1)",
    "def make(k):\n    def inner(v):\n        return v * k\n    return inner\n$n = [make(i)($a) for i in range(3)]",
    "cell = [0]\ndef bump():\n    cell[0] += 1\n    return cell[0]\n$n = [bump(), bump(), cell[0]]",
    "def risky(v):\n    try:\n        return 10 // v\n    except ZeroDivisionError:\n        return -1\n"
    "    finally:\n        $list.append(v)\n$n = [risky($a), risky(0)]",
    "try:\n    $n = int($s)\nexcept ValueError as exc:\n    $n = exc\n$n2 = str($n)",
    "$n = None\ntry:\n    $n = $d[$key]\nexcept KeyError:\n    pass\nelse:\n    $n = [$n]\nfinally:\n    $n2 = $n",
    "try:\n    try:\n        raise MyError($a)\n    finally:\n        $n = 'inner'\nexcept MyError as exc:\n"
    "    $n2 = (exc.args, $n)",
)
TENSOR = (
    "x = x * $num",
    "x = x + len($seq)",
    "x = x + $num",
    "x = x * ($a % 3 + 1)",
    "x = x + sum($nums)",
    "x = x * math.cos($f)",
    "x = torch.cat([x] * ($a % 3 + 1))",
    "x = x.sum() if $flag else x.mean()",
    "x = torch.stack([x * i for i in range($a % 3 + 1)])",
    "x = x + torch.tensor($nums[:1] or [0], dtype=x.dtype)",
    "x = x + $d.get($key, 1) if isinstance($d.get($key, 1), (int, float)) else x",
    "x = x * STATE['scale']",
    "x = x + len(OPTIONS)",
    "x = x + COUNTER",
    "x = x * $box.value if isinstance($box.value, (int, float)) else x",
    "x.add_($num)",
    "x = x.reshape(-1)",
    "x = x[: $a % 4 + 1]",
    "x = x.to(torch.float64) if $flag else x",
    "x = x + Level.HIGH",
    "x = x * Color($k).value",
    "$d['tensor'] = x * 2",
    "x = x + x.shape[0] if x.dim() else x",
    "x = x * len($s)",
    "x = x + $point.x",
)

PLACEHOLDER = re.compile(r"\$([a-z]+)(\d?)")
CHARS = ("'a'", "'b'", "'-'", "' '", "'1'", "'x'")
KEYS = ("'a'", "'b'", "'k'", "'scale'", "'name'")
LITERALS = ("'!'", "'_end'", "''", "'ab'")
SECOND = {"b": "a", "g": "f"}
SCENARIO_CALLS = 4
CHANGES_OF_KIND = {
    "box": "data[{key}].value = 7|data[{key}] = Box(9)",
    "point": "data[{key}].x = -3|data[{key}].tags.append(1)",
    "pair": "data[{key}] = data[{key}]._replace(left=5)",
    "iter": "data[{key}] = iter([5, 6])",
    "epochs": "data[{key}].epoch = 10",
}
MAX_SIZE = 1000
ITERATORS = frozenset(
    {
        "list_iterator",
        "tuple_iterator",
        "str_ascii_iterator",
        "range_iterator",
        "list_reverseiterator",
        "generator",
        "map",
        "filter",
        "zip",
        "enumerate",
    }
)


class SourceValue:
    """A value of make_data that the program builds with code, such as an object or an iterator."""

    def __init__(self, text: str, kind: str):
        self.text = text
        self.kind = kind

    def __repr__(self) -> str:
        return self.text


def switched_templates(kind: str) -> tuple[str, ...]:
    """Return the templates of one kind of statement whose found bug this run switches on."""
    on = switched_on()
    return tuple(t for bug, kinds in FOUND_BUG_TEMPLATES.items() if bug in on for t in kinds.get(kind, ()))


def _value_kinds(value) -> set[str]:
    if isinstance(value, types.FunctionType):
        return set()
    if type(value).__name__ in ITERATORS:
        return {"iter"}
    kinds = set() if _holds_iterator(value) else {"any"}
    if isinstance(value, bool):
        kinds |= {"flag", "hashable"}
    elif type(value).__name__ == "Level":
        kinds |= {"hashable"}
    elif isinstance(value, int):
        kinds |= {"a", "num", "hashable"}
        if value != 0:
            kinds.add("z")
    elif isinstance(value, float):
        kinds |= {"f", "num", "hashable"}
    elif isinstance(value, str):
        kinds |= {"s", "seq", "hashable"}
    elif isinstance(value, bytes):
        kinds |= {"bytes", "hashable"}
    elif isinstance(value, tuple) and hasattr(value, "_fields"):
        kinds |= {"pair", "tup", "seq", "hashable"}
        if all(type(v) is int for v in value):
            kinds.add("intpair")
    elif isinstance(value, list):
        kinds |= {"list", "seq"}
        if value and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            kinds.add("nums")
        if value and all(isinstance(v, str) for v in value):
            kinds.add("strs")
        if len(value) <= 4:
            kinds.add("short")
    elif isinstance(value, tuple):
        kinds |= {"tup", "seq"}
        if len(value) <= 4:
            kinds.add("short")
    elif isinstance(value, dict):
        kinds.add("d")
    elif isinstance(value, (set, frozenset)):
        # CPython iterates a set in hash order and Dynamo in insertion order, the found bug set-order.
        order = {"seq"} if "set-order" in switched_on() else set()
        if isinstance(value, frozenset) and value and all(isinstance(v, int) for v in _elements_of(value)):
            return {"set", "hashable"} | order
        return {"set"} | order
    elif type(value).__name__ in ("Box", "SubBox"):
        kinds |= {"box", "hashable"}
    elif type(value).__name__ == "Point":
        kinds.add("point")
    elif type(value).__name__ == "Epochs":
        kinds.add("epochs")
    return kinds


class PythonProgramBuilder:
    """Grows a function that mixes Python semantics with tensor operations, for differential runs of Dynamo."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.seed = seed
        self.lines: list[str] = []
        self.env: dict = {}
        self.counter = 0
        self.data = self.make_data()
        self.shape = self.rng.choice(((4,), (3, 2), (2, 3, 2), (5,), ()))
        self.changes: list[str] = []

    def make_data(self) -> dict:
        """Return the Python values that the function receives in its data argument."""
        r = self.rng
        pool = {
            "nums": [r.randint(-3, 9) for _ in range(r.randint(0, 5))],
            "name": r.choice(("abc", "a-b c", "", "Torch", "x1y2")),
            "flag": r.choice((True, False)),
            "scale": r.choice((1.5, -0.25, 2.0, 1e-3)),
            "count": r.randint(-5, 9),
            "words": r.sample(["red", "a", "bb", "ccc", "dd"], r.randint(1, 4)),
            "table": {"a": r.randint(0, 5), "b": r.choice(("x", 2.5, None, [1]))},
            "pair": (r.randint(0, 3), r.choice(("p", "q"))),
            "tags": set(r.sample(range(10), r.randint(0, 4))),
            "raw": r.choice((b"ab", b"", b"xyz")),
            "big": r.choice((2**63 - 1, -(2**63), 10**20, 2**31)),
            "ratio": r.choice((-7.5, 0.1, 1e308, -0.0, 2.5)),
            "box": SourceValue(f"Box({r.randint(-2, 5)})", "box"),
            "point": SourceValue(f"Point({r.randint(-3, 3)}, {r.randint(-3, 3)})", "point"),
            "couple": SourceValue(f"Pair({r.randint(0, 3)}, {r.choice(('p', 'q', -2, 4))!r})", "pair"),
            "stream": SourceValue(f"iter({[r.randint(0, 9) for _ in range(r.randint(0, 4))]})", "iter"),
            "epochs": SourceValue(f"Epochs({r.randint(0, 2)})", "epochs"),
        }
        keys = r.sample(sorted(pool), r.randint(4, len(pool)))
        return {k: pool[k] for k in keys}

    def source(self, lines: list[str], ret: str, scenario: str) -> str:
        """Render the program with these body lines, return statement, and scenario."""
        body = []
        for line in lines + [ret]:
            body += [f"    {part}" for part in line.split("\n")]
        return (
            HEADER
            + HELPERS
            + "\n\ndef make_data():\n    return "
            + repr(self.data)
            + "\n\n\ndef fn(x, data):\n"
            + "\n".join(body)
            + "\n\n\n"
            + scenario
        )

    def scenario(self) -> str:
        """Return the scenario that calls the function, applying state changes between calls."""
        dims = "".join(f"{s}, " for s in self.shape)
        out = [
            "def scenario(f, T):",
            "    global COUNTER",
            f"    x = T.randn({dims.rstrip(', ')})",
            "    data = make_data()",
            "    observed = [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]",
        ]
        for change in self.changes:
            out.append(f"    {change}")
            out.append(
                "    observed += [T.snap(f(x, data)), T.snap(data), T.snap((STATE, OPTIONS, COUNTER, Box.count))]"
            )
        out.append("    return observed")
        return "\n".join(out) + "\n"

    def execute(self, lines: list[str]) -> dict | None:
        """Run the body on the CPU and return its local variables, or None on an error or on values that grow large."""
        try:
            return _run_generated(self.source(lines, "return dict(locals())", ""), self.bounded_calls)
        except Exception:
            return None

    def bounded_calls(self, namespace: dict, T: TensorFactory) -> dict | None:
        """Return the locals of one call, or None when the values outgrow MAX_SIZE over SCENARIO_CALLS calls."""
        env = namespace["fn"](T.randn(*self.shape), namespace["make_data"]())
        if _object_size(env) > MAX_SIZE:
            return None
        x, data = T.randn(*self.shape), namespace["make_data"]()
        for _ in range(SCENARIO_CALLS):
            try:
                later = namespace["fn"](x, data)
            except Exception:
                # scenario_runs drops the state changes when a later call fails.
                return env
            if _object_size(later) > MAX_SIZE:
                return None
        return env

    def fill(self, template: str) -> str | None:
        """Fill the placeholders of a template with variables in scope, or return None if one has no candidate."""
        chosen: dict[str, str] = {}
        r = self.rng

        def pick(match: re.Match) -> str:
            kind, index = match.group(1), match.group(2)
            key = kind + index
            if key in chosen:
                return chosen[key]
            if kind in SECOND:
                kind, index = SECOND[kind], kind
            if kind == "n":
                name = f"n{self.counter}"
                self.counter += 1
                chosen[key] = name
                return name
            literal = {"ch": CHARS, "key": KEYS, "lit": LITERALS, "r": ("0", "1", "2"), "k": ("1", "2", "3")}
            if kind in literal:
                chosen[key] = r.choice(literal[kind])
                return chosen[key]
            if kind == "z" and r.random() < 0.3:
                chosen[key] = r.choice(("2", "3", "-1"))
                return chosen[key]
            candidates = [
                name
                for name, value in self.env.items()
                if name not in ("x",) and not name.startswith("_") and kind in _value_kinds(value)
            ]
            if index and candidates:
                others = [c for c in candidates if c not in chosen.values()]
                candidates = others or candidates
            if not candidates:
                raise LookupError(kind)
            recent = [c for c in candidates if c.startswith("n")][-3:]
            chosen[key] = r.choice(recent) if recent and r.random() < 0.5 else r.choice(candidates)
            return chosen[key]

        try:
            text = PLACEHOLDER.sub(pick, template)
        except LookupError:
            return None
        return text

    def statement(self) -> str | None:
        """Return one random statement or block, or None when its template does not apply."""
        r = self.rng
        kind = r.choices(
            ("int", "float", "bool", "str", "list", "dict", "set", "tuple", "object", "mutate", "block", "tensor"),
            weights=(9, 5, 6, 9, 11, 6, 4, 4, 4, 14, 9, 7),
        )[0]
        table = {
            "int": INT_EXPR,
            "float": FLOAT_EXPR,
            "bool": BOOL_EXPR,
            "str": STR_EXPR,
            "list": LIST_EXPR,
            "dict": DICT_EXPR,
            "set": SET_EXPR,
            "tuple": TUPLE_EXPR,
            "object": OBJECT_EXPR,
        }
        if kind in table:
            return self.fill(f"$n = {r.choice(table[kind] + switched_templates(kind))}")
        if kind == "mutate":
            return self.fill(r.choice(MUTATE + switched_templates(kind)))
        if kind == "block":
            return self.fill(r.choice(BLOCKS))
        return self.fill(r.choice(TENSOR))

    def build(self) -> Program:
        """Grow the function, pick its state changes, and return the program."""
        r = self.rng
        bindings = [f"{key}_ = data[{key!r}]" for key in self.data]
        self.lines = list(bindings)
        env = self.execute(self.lines)
        if env is None:
            raise RuntimeError("bindings failed")
        self.env = env
        envs = [env]
        for _ in range(r.randint(4, 14)):
            for _ in range(10):
                saved = self.counter
                line = self.statement()
                if line is not None:
                    env = self.execute(self.lines + [line])
                    if env is not None:
                        self.lines.append(line)
                        self.env = env
                        envs.append(env)
                        break
                self.counter = saved
        ret = self.returned()
        self.changes = self.state_changes()
        source = self.source(self.lines, ret, self.scenario())
        if not self.scenario_runs(source):
            self.changes = []
            source = self.source(self.lines, ret, self.scenario())
        while len(envs) > 1 and not self.scenario_runs(source):
            self.lines.pop()
            envs.pop()
            self.env = envs[-1]
            ret = self.returned()
            source = self.source(self.lines, ret, self.scenario())
        configs = ["eager"]
        if r.random() < 0.15:
            configs.append("aot_eager")
        if r.random() < 0.04:
            configs.append("inductor")
        return Program(source, f"python-{self.seed}", {"configs": configs, "family": "python", "devices": ["cpu"]})

    def returned(self) -> str:
        """Return the return statement of fn: x and every value of the body that a snapshot can hold."""
        names = [n for n, v in self.env.items() if n.startswith("n") and _returnable(v)]
        # Dynamo compiles nothing without a tensor operation, therefore the function returns x + 1.
        return f"return x + 1, ({', '.join(names)}{',' if len(names) == 1 else ''})"

    def state_changes(self) -> list[str]:
        """Pick the changes of Python state that the scenario applies between calls."""
        r = self.rng
        options = [
            "STATE['scale'] = 3",
            "OPTIONS.append(5)",
            "COUNTER = 7",
            "Box.count = 0",
            "x = x * 2",
            "x = T.randn(6)",
            "STATE['calls'] = 10",
            "OPTIONS.clear()",
        ]
        for key, value in self.data.items():
            if isinstance(value, list):
                options += [f"data[{key!r}].append(4)", f"data[{key!r}] = data[{key!r}][1:]"]
                options += [f"data[{key!r}].sort()", f"data[{key!r}].insert(0, 9)", f"data[{key!r}].reverse()"]
            elif isinstance(value, bool):
                options.append(f"data[{key!r}] = not data[{key!r}]")
            elif isinstance(value, (int, float)):
                options += [f"data[{key!r}] = data[{key!r}] + 1", f"data[{key!r}] = float(data[{key!r}]) / 2"]
            elif isinstance(value, str):
                options.append(f"data[{key!r}] = data[{key!r}] + 'z'")
            elif isinstance(value, dict):
                options += [f"data[{key!r}]['c'] = 1", f"data[{key!r}].pop('a', None)", f"data[{key!r}].clear()"]
            elif isinstance(value, set):
                options += [f"data[{key!r}].add(42)", f"data[{key!r}].clear()"]
            elif isinstance(value, SourceValue):
                options += CHANGES_OF_KIND[value.kind].format(key=repr(key)).split("|")
        if r.random() < 0.3:
            return []
        return r.sample(options, min(len(options), r.randint(1, 3)))

    def scenario_runs(self, source: str) -> bool:
        """Return whether the full scenario runs uncompiled on the path of the check, observations included."""
        return run_program(Program(source), "cpu").leaves is not None


def _run_generated(source: str, call):
    namespace: dict = {"__name__": "torchparity_generation"}
    exec(compile(source, "<generator>", "exec"), namespace)
    torch.manual_seed(0)
    return call(namespace, TensorFactory("cpu"))


def _holds_iterator(value, depth: int = 0) -> bool:
    if type(value).__name__ in ITERATORS:
        return True
    if depth > 3 or not isinstance(value, (dict, list, tuple)):
        return False
    return any(_holds_iterator(item, depth + 1) for item in _elements_of(value))


def _object_size(value) -> int:
    seen: set[int] = set()
    stack = [value]
    total = 0
    while stack:
        item = stack.pop()
        total += 1
        if isinstance(item, (str, bytes)):
            total += len(item)
        elif isinstance(item, torch.Tensor):
            total += item.numel()
        elif id(item) in seen:
            continue
        elif isinstance(item, (dict, list, tuple, set, frozenset, collections.deque)):
            seen.add(id(item))
            stack += _elements_of(item)
    return total


def _elements_of(value) -> list:
    if isinstance(value, dict):
        return [*dict.keys(value), *dict.values(value)]
    # The base __iter__ skips the sorting __iter__ of MySet, which fails on mixed elements.
    if isinstance(value, set):
        return list(set.__iter__(value))
    if isinstance(value, frozenset):
        return list(frozenset.__iter__(value))
    return list(value)


def _returnable(value, depth: int = 0) -> bool:
    if depth > 4:
        return False
    if isinstance(value, (bool, int, float, complex, str, bytes, type(None), torch.Tensor, torch.Size, torch.dtype)):
        return True
    if isinstance(value, (list, tuple, set, frozenset)):
        return all(_returnable(v, depth + 1) for v in _elements_of(value))
    if isinstance(value, dict):
        return all(_returnable(k, depth + 1) and _returnable(v, depth + 1) for k, v in value.items())
    if type(value).__name__ in (
        "Epochs",
        "Box",
        "SubBox",
        "Point",
        "Color",
        "Level",
        "Slotted",
        "WithMeter",
        "Tracker",
        "MyError",
    ):
        return True
    return False


def generate(seed: int, device: str) -> Program:
    """Return the Python-semantics program of a seed; it always runs on the CPU."""
    return PythonProgramBuilder(seed).build()
