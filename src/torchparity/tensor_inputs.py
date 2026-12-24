import copy
import math
from collections import deque
from collections.abc import Collection, Iterator
from typing import Any

import torch

SPECIAL_VALUES = (0.0, -0.0, 1.0, -1.0, 0.5, -2.5, math.inf, -math.inf, math.nan, 1e4, -3e3)
# special: zeros of both signs, infinities, NaN, and extremes; limits: near the largest float or the integer limits.
PROFILES = ("special", "subnormal", "limits", "negative_zero")
# A step of a 16-bit dtype is so coarse that its movement would hide wrong values.
NUDGED = (torch.float32, torch.float64, torch.complex64, torch.complex128)


def tensor_device(device: str, configs: Collection[str] = ()) -> str:
    """Return the PyTorch device of the tensors of a check on a device under these configurations.

    TorchTPU adds the device tpu to PyTorch. torchax takes CPU tensors, also where it runs on a TPU.
    """
    return "cpu" if device == "tpu" and "torchtpu" not in configs else device


class TensorFactory:
    """Creates the input tensors of a program from the global CPU generator.

    Every run of a program draws the same values. A run of the float64 reference
    receives each floating tensor converted to float64 after its values are drawn
    in the requested dtype, therefore the reference starts from identical numbers.
    With a nudge, a seed, each value of a dtype in NUDGED moves by one step up or down.
    """

    def __init__(self, device: str = "cpu", reference: bool = False, nudge: int | None = None):
        self.device = device
        self.reference = reference
        self.steps = None if nudge is None else torch.Generator().manual_seed(nudge)

    def dtype(self, dtype: torch.dtype) -> torch.dtype:
        """Return the dtype that this run uses in place of the requested dtype."""
        if not self.reference:
            return dtype
        if dtype.is_complex:
            return torch.complex128
        if dtype.is_floating_point:
            return torch.float64
        return dtype

    def place(self, tensor: torch.Tensor, requires_grad: bool = False) -> torch.Tensor:
        """Move a CPU tensor to the run's device and dtype."""
        if self.steps is not None and tensor.dtype in NUDGED:
            up = torch.rand(tensor.shape, generator=self.steps) < 0.5
            tensor = tensor * (1 + torch.where(up, 1.0, -1.0).double() * torch.finfo(tensor.dtype).eps).to(tensor.dtype)
        tensor = tensor.to(device=self.device, dtype=self.dtype(tensor.dtype))
        if requires_grad:
            tensor.requires_grad_()
        return tensor

    def randn(self, *shape: int, dtype: torch.dtype = torch.float32, requires_grad: bool = False):
        """Return normal values in the requested dtype."""
        if dtype.is_complex:
            base = torch.randn(shape, dtype=torch.complex64)
        else:
            base = torch.randn(shape)
        return self.place(base.to(dtype), requires_grad)

    def rand(self, *shape: int, dtype: torch.dtype = torch.float32, requires_grad: bool = False):
        """Return uniform values in [0, 1) in the requested dtype."""
        return self.place(torch.rand(shape).to(dtype), requires_grad)

    def randint(self, low: int, high: int, *shape: int, dtype: torch.dtype = torch.int64):
        """Return integers in [low, high) in the requested dtype."""
        return self.place(torch.randint(low, high, shape).to(dtype))

    def perm(self, n: int, dtype: torch.dtype = torch.int64):
        """Return a random permutation of range(n), the indices of a write without duplicates."""
        return self.place(torch.randperm(n).to(dtype))

    def mask(self, *shape: int, p: float = 0.5):
        """Return a boolean tensor that is True with probability p."""
        return self.place(torch.rand(shape) < p)

    def special(
        self,
        *shape: int,
        dtype: torch.dtype = torch.float32,
        p: float = 0.4,
        requires_grad: bool = False,
        profile: str = "special",
    ):
        """Return normal values or small integers mixed with the values of a profile in PROFILES."""
        if profile not in PROFILES:
            raise ValueError(f"unknown value profile {profile!r}; known: {', '.join(PROFILES)}")
        if dtype.is_floating_point:
            picks = float_profile(profile, shape, dtype)
            chosen = torch.rand(shape) < p
            base = torch.randn(shape).double()
        else:
            info = torch.iinfo(dtype)
            limits = (info.min, info.min + 1, info.max - 1, info.max, 0, 1, max(info.min, -1))
            picks = torch.tensor(limits, dtype=torch.int64)[torch.randint(0, len(limits), shape)]
            chosen = torch.rand(shape) < p
            base = torch.randint(max(info.min, -4), 5, shape)
        return self.place(torch.where(chosen, picks, base).to(dtype), requires_grad)

    def tensor(self, data, dtype: torch.dtype = torch.float32, requires_grad: bool = False):
        """Return a tensor with the given literal values."""
        return self.place(torch.tensor(data, dtype=dtype), requires_grad)

    def like(self, tensor: torch.Tensor):
        """Return normal values with the shape and dtype of a tensor, for gradients."""
        base = torch.randn(tuple(tensor.shape), dtype=torch.float64)
        # Values on the bfloat16 and float16 grids cast exactly to every dtype, float64 included.
        base = base.to(torch.bfloat16).to(torch.float16)
        return base.to(device=tensor.device, dtype=tensor.dtype)

    def snap(self, value):
        """Copy a value at this point of the scenario, tensors detached and cloned."""
        return snapshot(value)


def float_profile(profile: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Return values of a profile for a floating dtype: special values, subnormals, near the limits, or zeros."""
    info = torch.finfo(dtype)
    if profile == "special":
        values = torch.tensor(SPECIAL_VALUES, dtype=torch.float64)
        return values[torch.randint(0, len(SPECIAL_VALUES), shape)]
    signs = torch.where(torch.rand(shape) < 0.5, -1.0, 1.0).double()
    if profile == "subnormal":
        return signs * torch.rand(shape).double() * info.tiny
    if profile == "limits":
        # A quarter to a half of the largest value, so that one doubling still fits the dtype.
        return signs * (0.25 + torch.rand(shape).double() / 4) * info.max
    return signs * 0.0


def snapshot(value, _active: frozenset = frozenset()):
    """Copy a nested value, with every tensor detached, cloned, and moved to the CPU."""
    if isinstance(value, torch.Tensor):
        copy_ = value.detach().clone().cpu()
        copy_.requires_grad_(False)
        type_name = "Tensor" if type(value) is torch.nn.Parameter else type(value).__name__
        return TensorSnapshot(copy_, value.requires_grad, type_name, value.device.type)
    if isinstance(
        value,
        (
            int,
            float,
            complex,
            str,
            bytes,
            bool,
            type(None),
            torch.dtype,
            torch.device,
            torch.Size,
            TensorSnapshot,
            OpaqueSnapshot,
        ),
    ):
        return value
    if id(value) in _active:
        return "<cycle>"
    # Reading an iterator would consume it, and Dynamo may return another iterator type for a generator.
    if isinstance(value, Iterator):
        return OpaqueSnapshot("<iterator>")
    active = _active | {id(value)}
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        make: Any = type(value)
        return make(*(snapshot(v, active) for v in value))
    if isinstance(value, (list, tuple)):
        items = [snapshot(v, active) for v in value]
        try:
            return type(value)(items)
        except Exception:
            return items
    if type(value) is deque:
        return deque((snapshot(v, active) for v in value), value.maxlen)
    if type(value) is dict:
        return {k: snapshot(v, active) for k, v in value.items()}
    if isinstance(value, dict):
        return _copy_mapping(value, active)
    if isinstance(value, (set, frozenset)):
        return type(value)(value)
    clone = _copy_object(value, active)
    if clone is not None:
        return clone
    try:
        return copy.deepcopy(value)
    except Exception:
        return OpaqueSnapshot(repr(value))


def _copy_object(value, active: frozenset):
    names = slot_names(type(value))
    attributes = getattr(value, "__dict__", None)
    if callable(value) or not (isinstance(attributes, dict) or names):
        return None
    try:
        clone = copy.copy(value)
        if clone is value:
            return None
        for name in [*names, *getattr(clone, "__dict__", {})]:
            if hasattr(clone, name):
                object.__setattr__(clone, name, snapshot(getattr(clone, name), active))
        return clone
    except Exception:
        return None


def slot_names(cls: type) -> list[str]:
    """Return the slot names of a class and its bases, base classes first."""
    names: list[str] = []
    for klass in reversed(cls.__mro__):
        slots = klass.__dict__.get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{klass.__name__.lstrip('_')}{name}"
            if name not in ("__dict__", "__weakref__") and name not in names:
                names.append(name)
    return names


def _copy_mapping(value, active: frozenset):
    try:
        clone = copy.copy(value)
        for key in list(clone.keys()):
            clone[key] = snapshot(clone[key], active)
        return clone
    except Exception:
        return {k: snapshot(v, active) for k, v in value.items()}


class TensorSnapshot:
    """A tensor copied at a point of a scenario, with the facts the comparison needs."""

    __slots__ = ("tensor", "requires_grad", "type_name", "device")

    def __init__(self, tensor: torch.Tensor, requires_grad: bool, type_name: str, device: str):
        self.tensor = tensor
        self.requires_grad = requires_grad
        self.type_name = type_name
        self.device = device

    def __repr__(self) -> str:
        return f"TensorSnapshot(shape={tuple(self.tensor.shape)}, dtype={self.tensor.dtype})"


class OpaqueSnapshot:
    """The repr of a value that cannot be copied, such as a generator, compared without its address."""

    __slots__ = ("text",)

    def __init__(self, text: str):
        self.text = text

    def __repr__(self) -> str:
        return self.text
