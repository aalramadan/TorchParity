import os
import re
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from torchparity.child_check import check_in_child
from torchparity.inductor_options import without_options
from torchparity.reduce import CRASH
from torchparity.triage import primary_target

TEMPLATES_VARIABLE = "TORCHPARITY_FOUND_BUG_TEMPLATES"
PRESENT, GONE, UNCLEAR = "present", "gone", "unclear"


@dataclass(frozen=True)
class FindingFacts:
    """The facts of a finding that a signature reads: its target, its error text, and its reduced source."""

    config: str
    kind: str
    leaf: str
    detail: str
    error: str
    source: str
    mismatches: tuple[dict, ...]

    @property
    def calls(self) -> set[str]:
        """Return the names that the source calls."""
        return set(re.findall(r"\b(\w+)\(", self.source))

    @property
    def body(self) -> str:
        """Return the source from the definition of fn on."""
        return self.source.split("def fn", 1)[-1]


def finding_facts(verdict: dict, source: str) -> FindingFacts | None:
    """Return the facts of a finding from its verdict and its reduced source, or None without a target."""
    target = primary_target(verdict)
    if target is None:
        return None
    flagged = [f for f in verdict.get("findings", []) if f.get("config") == target.config]
    mismatches = tuple(m for f in flagged for m in f.get("mismatches", []))
    error = " ".join(f.get("error", "") for f in verdict.get("findings", []) if f.get("kind") == "error")
    detail = next((m.get("detail", "") for m in mismatches if m.get("kind") == target.kind), "")
    return FindingFacts(without_options(target.config), target.kind, target.leaf, detail, error, source, mismatches)


def _values(detail: str) -> tuple[str, str] | None:
    found = re.fullmatch(r"(?:uncompiled|eager) (.*), compiled (.*)", detail, re.DOTALL)
    return (found.group(1), found.group(2)) if found else None


def _reordered(facts: FindingFacts) -> bool:
    """Return whether the compiled values are the uncompiled ones in another order."""
    pairs = [_values(m.get("detail", "")) for m in facts.mismatches if m.get("kind") == "python"]
    pairs = [p for p in pairs if p is not None]
    if len(pairs) == 1:
        uncompiled, compiled = pairs[0]
        return uncompiled != compiled and sorted(uncompiled) == sorted(compiled)
    return len(pairs) > 1 and Counter(p[0] for p in pairs) == Counter(p[1] for p in pairs)


def _format_spec(f: FindingFacts) -> bool:
    return f.kind == "python" and bool(re.search(r"\bformat\([^,()]+,", f.body))


def _set_order(f: FindingFacts) -> bool:
    return f.kind == "python" and bool(f.calls & {"set", "update", "add"} or "{" in f.body) and _reordered(f)


def _protocol_new_object(f: FindingFacts) -> bool:
    return f.kind == "python" and ("vars" in f.calls or ("runtime_checkable" in f.source and "isinstance" in f.calls))


def _max_int_float(f: FindingFacts) -> bool:
    return f.kind == "type" and f.leaf in ("int/float", "float/int") and bool(f.calls & {"min", "max"})


def _fstring_stale(f: FindingFacts) -> bool:
    fstring = re.search(r"f['\"][^'\"]*\{\w+\}", f.body)
    mutated = f.calls & {"pop", "append", "insert", "remove"}
    return f.kind == "python" and f.leaf == "str/str" and bool(fstring) and bool(mutated)


def _set_of_new_objects(f: FindingFacts) -> bool:
    found = re.search(r"AttributeError: '(\w+)' object has no attribute", f.error)
    classes = set(re.findall(r"^class (\w+)", f.source, re.MULTILINE))
    return f.kind.startswith("error:") and f.config == "eager" and bool(found) and found.group(1) in classes


def _pow_intenum(f: FindingFacts) -> bool:
    return f.kind.startswith("error:") and "RecursionError" in f.error and "pow" in f.calls


def _float_mod_discard(f: FindingFacts) -> bool:
    return f.kind.startswith("error:") and "ValueRangeError" in f.error


def _bf16_round_trip(f: FindingFacts) -> bool:
    cast = re.search(r"\.to\(torch\.(bfloat16|float16)\)\.(to\(|float\(\))", f.source)
    return f.config.startswith("inductor") and f.kind == "value" and bool(cast)


def _popitem_second_call(f: FindingFacts) -> bool:
    return f.kind == "python" and "popitem" in f.calls


def _max_int_tensor(f: FindingFacts) -> bool:
    tensor = re.search(r"compiled tensor \(\)", f.detail)
    return f.kind == "type" and bool(tensor) and (" in " in f.body or bool(f.calls & {"max", "min", "count"}))


def _div_one_alias(f: FindingFacts) -> bool:
    noop = re.search(r"[/*] 1\b", f.body)
    return f.config.startswith("inductor") and f.kind == "shape" and bool(noop) and "transpose_" in f.calls


def _strided_flatten_dynamic(f: FindingFacts) -> bool:
    inplace = re.search(r"\.\w+[a-z]_\(", f.body)
    reshaped = f.calls & {"flatten", "reshape", "view"}
    return f.kind == "value" and "dynamic" in f.config and bool(inplace) and bool(reshaped) and "::2" in f.source


def _format_code_dynamic(f: FindingFacts) -> bool:
    found = re.search(r"Unknown format code '\w' for object of type 'str'", f.error)
    return f.kind.startswith("error:") and bool(found)


def _as_strided_offset(f: FindingFacts) -> bool:
    absolute = re.search(r"\.as_strided\([^()]*\([^()]*\),\s*\([^()]*\),\s*\d+\)", f.body)
    return f.kind == "value" and bool(absolute)


@dataclass(frozen=True)
class FoundBug:
    """A bug of torch.compile that the project already found, with a probe and a signature of its findings."""

    id: str
    title: str
    issue: str
    config: str
    probe: str
    matches: Callable[[FindingFacts], bool]
    family: str = ""


FOUND_BUGS = (
    FoundBug(
        "format-spec",
        "format(value, spec) returns str(value) and drops the spec",
        "https://github.com/pytorch/pytorch/issues/209555",
        "eager",
        """import torch

def fn(x, n, v):
    return x + 1, format(n, "b"), format(v, ".2e")

def inputs(T):
    return T.randn(1), 10, -2.0
""",
        _format_spec,
        "python",
    ),
    FoundBug(
        "set-order",
        "Iterating over a set follows insertion order where CPython follows hash order",
        "https://github.com/pytorch/pytorch/issues/209556",
        "eager",
        """import torch

def fn(x, tags):
    tags.update([5, -3])
    return x + 1, list(tags)

def inputs(T):
    return T.randn(1), {0}
""",
        _set_order,
        "python",
    ),
    FoundBug(
        "protocol-new-object",
        "isinstance with a runtime_checkable Protocol and vars() miss the attributes of an object made inside fn",
        "https://github.com/pytorch/pytorch/issues/209557",
        "eager",
        """import typing

import torch

@typing.runtime_checkable
class HasValue(typing.Protocol):
    value: int

class Box:
    def __init__(self, value):
        self.value = value

def fn(x):
    return x + 1, isinstance(Box(3), HasValue), vars(Box(3))

def inputs(T):
    return (T.randn(1),)
""",
        _protocol_new_object,
        "python",
    ),
    FoundBug(
        "max-int-float",
        "max and min of an int and a float return a float once the ints are dynamic",
        "https://github.com/pytorch/pytorch/issues/209559",
        "eager",
        """import torch

def fn(x, a, b):
    return x + 1, max(a / 2, b), min(b, a * 1.0)

def scenario(f, T):
    x = T.randn(1)
    return [T.snap(f(x, a, b)) for a, b in ((9, 5), (8, 7), (2, 3))]
""",
        _max_int_float,
        "python",
    ),
    FoundBug(
        "fstring-stale",
        "An f-string of a list shows its contents from before a pop on the second call",
        "https://github.com/pytorch/pytorch/issues/209561",
        "eager",
        """import torch

def fn(x, nums):
    nums.pop(0)
    return x + 1, f"{nums}"

def scenario(f, T):
    x = T.randn(2)
    nums = [2, 6, 5]
    return [T.snap(f(x, nums)), T.snap(f(x, nums))]
""",
        _fstring_stale,
        "python",
    ),
    FoundBug(
        "set-of-new-objects",
        "A set of objects made inside fn calls __hash__ before their attributes exist",
        "https://github.com/pytorch/pytorch/issues/209562",
        "eager",
        """import torch

class Box:
    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return hash(self.value)

    def __eq__(self, other):
        return isinstance(other, Box) and self.value == other.value

def fn(x):
    return x + 1, {Box(0), Box(1)}

def inputs(T):
    return (T.randn(1),)
""",
        _set_of_new_objects,
        "python",
    ),
    FoundBug(
        "pow-intenum",
        "pow with an IntEnum base and a modulus raises RecursionError",
        "https://github.com/pytorch/pytorch/issues/209581",
        "eager",
        """import enum

import torch

class Level(enum.IntEnum):
    LOW = 1

def fn(x):
    return x + 1, pow(Level.LOW, 2, 7)

def inputs(T):
    return (T.randn(1),)
""",
        _pow_intenum,
        "python",
    ),
    FoundBug(
        "float-mod-discard",
        "set.discard of a value computed from a dynamic float modulo raises ValueRangeError",
        "",
        "eager",
        """import math

import torch

def fn(x, d, tags):
    r = d["scale"] % 0.75
    tags.discard(math.floor(r) + 0.25)
    return x + 1

def scenario(f, T):
    x = T.randn(1)
    return [T.snap(f(x, {"scale": scale}, set())) for scale in (1.5, 2.5)]
""",
        _float_mod_discard,
        "python",
    ),
    FoundBug(
        "bf16-round-trip",
        "Inductor drops an explicit float32 to bfloat16 to float32 round trip",
        "https://github.com/pytorch/pytorch/issues/209574",
        "inductor",
        """import torch

def fn(a):
    return (a.to(torch.bfloat16).float(),)

def inputs(T):
    return (T.randn(64),)
""",
        _bf16_round_trip,
    ),
    FoundBug(
        "popitem-second-call",
        "dict.popitem on an input dict has no effect on the second call",
        "https://github.com/pytorch/pytorch/issues/209575",
        "eager",
        """import torch

def fn(x, d):
    d.popitem()
    return x * 2

def scenario(f, T):
    x = T.randn(1)
    d = {"a": 1, "b": 2}
    f(x, d)
    first = T.snap(d)
    f(x, d)
    return [first, T.snap(d)]
""",
        _popitem_second_call,
        "python",
    ),
    FoundBug(
        "max-int-tensor",
        "max and the in operator over an int and 0-d tensors return a tensor in place of the Python value",
        "https://github.com/pytorch/pytorch/issues/209576",
        "eager",
        """import torch

def fn(x, nums):
    return x + 1, max(nums), 0 in nums

def inputs(T):
    return T.randn(1), [4, T.tensor(1.0)]
""",
        _max_int_tensor,
        "python",
    ),
    FoundBug(
        "div-one-alias",
        "Under Inductor, y = x / 1 follows a later x.transpose_() and returns the transposed shape",
        "https://github.com/pytorch/pytorch/issues/209577",
        "inductor",
        """import torch

def fn(x):
    y = x / 1
    x.transpose_(0, 1)
    return (y,)

def inputs(T):
    return (T.randn(3, 4),)
""",
        _div_one_alias,
    ),
    FoundBug(
        "strided-flatten-dynamic",
        "With dynamic shapes, flatten of a strided input after add_ reads elements outside the view",
        "https://github.com/pytorch/pytorch/issues/209578",
        "inductor-dynamic",
        """import torch

def fn(a):
    a.add_(2)
    return (a.flatten(0, 1),)

def inputs(T):
    return (T.randn(4, 6)[:, ::2],)
""",
        _strided_flatten_dynamic,
    ),
    FoundBug(
        "format-code-dynamic",
        "A format spec in an f-string on a dynamic number raises Unknown format code",
        "https://github.com/pytorch/pytorch/issues/197093",
        "eager",
        """import torch

def fn(x, d):
    return x + 1, f"{d['v']:.3f}"

def scenario(f, T):
    x = T.randn(1)
    return [T.snap(f(x, {"v": v})) for v in (1.5, 2.5, 3.5)]
""",
        _format_code_dynamic,
        "python",
    ),
    FoundBug(
        "as-strided-offset",
        "Under AOTAutograd, a write through as_strided with an absolute storage offset misses the base",
        "",
        "aot_eager",
        """import torch

def fn(x):
    v = x.as_strided((3,), (2,), 0)
    v += 7
    return (x.clone(),)

def scenario(f, T):
    base = T.randn(3, 4)
    out = f(base[1:])
    return [T.snap(out), T.snap(base)]
""",
        _as_strided_offset,
        "tensor",
    ),
)


def matching_bug(verdict: dict, source: str) -> FoundBug | None:
    """Return the found bug whose signature a finding matches, or None for a new one."""
    facts = finding_facts(verdict, source)
    if facts is None or facts.kind.startswith(CRASH):
        return None
    return next((bug for bug in FOUND_BUGS if bug.matches(facts)), None)


def probe_states(bugs=FOUND_BUGS, python_path: str = "", workers: int = 2) -> tuple[dict, dict[str, str]]:
    """Run the probe of each bug in child processes and return the build and whether each bug is present."""
    bugs = list(bugs)
    items = [{"source": bug.probe, "device": "cpu", "config": bug.config} for bug in bugs]
    chunks = [items[i::workers] for i in range(workers)]
    with ThreadPoolExecutor(workers) as threads:
        done = list(threads.map(lambda chunk: check_in_child(chunk, python_path), chunks))
    build = next((b for b, _ in done if b and "error" not in b), done[0][0] if done else {})
    results: dict[int, dict] = {}
    for i, (_, found) in enumerate(done):
        for j, result in enumerate(found):
            results[i + j * workers] = result
    states = {}
    for index, bug in enumerate(bugs):
        result = results.get(index, {})
        facts = finding_facts(result.get("verdict", {}), bug.probe) if result.get("verdict") else None
        if facts is not None and bug.matches(facts):
            states[bug.id] = PRESENT
        elif result.get("status") == "ok":
            states[bug.id] = GONE
        else:
            states[bug.id] = UNCLEAR
    return build, states


def switched_on() -> frozenset[str]:
    """Return the ids of the found bugs whose left-out generator templates this run switches on."""
    return frozenset(name for name in os.environ.get(TEMPLATES_VARIABLE, "").split(",") if name)
