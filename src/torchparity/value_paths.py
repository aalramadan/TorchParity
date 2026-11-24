import math
import re
from dataclasses import dataclass
from typing import Any

import torch

from torchparity.tensor_inputs import TensorSnapshot, slot_names, snapshot

_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
_MODULE = re.compile(r"torchparity_program_\d+")
_PLAIN = (str, bytes, int, float, bool)


@dataclass
class Leaf:
    """One observed value of a run, at a path such as ``out[0]`` or ``args[1].grad``."""

    path: str
    kind: str
    value: Any


def flatten(value: Any, path: str = "") -> list[Leaf]:
    """Return the leaves of a nested observation in a fixed order."""
    leaves: list[Leaf] = []
    _collect_leaves(value, path, leaves, depth=0)
    return leaves


def _collect_leaves(value: Any, path: str, leaves: list[Leaf], depth: int) -> None:
    if depth > 12:
        leaves.append(Leaf(path, "repr", "<too deep>"))
        return
    if isinstance(value, TensorSnapshot):
        leaves.append(Leaf(path, "tensor", value))
        return
    if isinstance(value, torch.Tensor):
        leaves.append(Leaf(path, "tensor", snapshot(value)))
        return
    if value is None or isinstance(value, (bool, int, str, bytes)):
        leaves.append(Leaf(path, "exact", value))
        return
    if isinstance(value, float):
        leaves.append(Leaf(path, "float", value))
        return
    if isinstance(value, complex):
        leaves.append(Leaf(path, "complex", value))
        return
    if isinstance(value, (torch.dtype, torch.device)):
        leaves.append(Leaf(path, "exact", str(value)))
        return
    if isinstance(value, torch.Size):
        leaves.append(Leaf(path, "exact", ("Size", tuple(value))))
        return
    if isinstance(value, BaseException):
        leaves.append(Leaf(path, "exact", ("exception", type(value).__name__, _normalize_repr(str(value)))))
        return
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        fields: tuple = value._fields  # pyright: ignore[reportAttributeAccessIssue]
        leaves.append(Leaf(path, "exact", ("namedtuple", type(value).__name__, fields)))
        for name in fields:
            _collect_leaves(getattr(value, name), f"{path}.{name}", leaves, depth + 1)
        return
    if isinstance(value, (list, tuple)):
        leaves.append(Leaf(path, "exact", (type(value).__name__, len(value))))
        for i, item in enumerate(value):
            _collect_leaves(item, f"{path}[{i}]", leaves, depth + 1)
        return
    if isinstance(value, dict):
        keys = [_key_text(k) for k in value]
        leaves.append(Leaf(path, "exact", (type(value).__name__, tuple(keys))))
        for key, item in value.items():
            _collect_leaves(item, f"{path}[{_key_text(key)}]", leaves, depth + 1)
        return
    if isinstance(value, (set, frozenset)):
        leaves.append(Leaf(path, "exact", (type(value).__name__, tuple(sorted(_key_text(v) for v in value)))))
        return
    attributes = getattr(value, "__dict__", None)
    names = slot_names(type(value))
    if names:
        found = {name: getattr(value, name, "<unset>") for name in names}
        attributes = found | attributes if isinstance(attributes, dict) else found
    if isinstance(attributes, dict) and not callable(value):
        leaves.append(Leaf(path, "exact", ("object", type(value).__name__, tuple(attributes))))
        for name, item in attributes.items():
            _collect_leaves(item, f"{path}.{name}", leaves, depth + 1)
        return
    leaves.append(Leaf(path, "repr", _normalize_repr(repr(value))))


def _key_text(value: Any) -> str:
    return repr(value) if isinstance(value, _PLAIN) else _normalize_repr(repr(value))


def _normalize_repr(text: str) -> str:
    return _MODULE.sub("program", _ADDRESS.sub("", text))


def same_float(a: float, b: float, rel: float = 1e-6, abs_: float = 1e-9) -> bool:
    """Return whether two Python floats agree, with NaN equal to NaN."""
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_)
