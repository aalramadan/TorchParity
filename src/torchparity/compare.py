import math
from dataclasses import dataclass

import torch

from torchparity.tensor_inputs import TensorSnapshot
from torchparity.value_paths import Leaf, normalize_repr

ULPS = 12.0
SCALE_ULPS = 4.0
SPREAD = 3.0
NOISE = 6.0
NOISE_QUANTILE = 0.9
FLOOR = 1.0
FAR_STEPS = 64.0
FAR_SHARE = 1e-2
CANCELLED = 2.0**-20
GROSS = {torch.float16: 5e-2, torch.bfloat16: 5e-2}
GROSS_DEFAULT = 1e-2
# A TPU holds a float64 number as two float32 numbers, which keep about 48 of its 53 bits and the range of float32.
TPU_FLOAT64_STEPS = 2.0**5
_FLOAT32 = torch.finfo(torch.float32)
_REAL = {torch.complex64: torch.float32, torch.complex128: torch.float64}
_NARROWER = {torch.float64: torch.float32, torch.complex128: torch.complex64}


@dataclass
class Mismatch:
    """A difference between the eager run and a compiled run at one observed path.

    A difference of values also names how many elements differ, out of how many, and the worst one with its
    uncompiled, compiled, and float64 values, its error, and its allowance.
    """

    path: str
    kind: str
    severity: str
    detail: str
    dtype: str = ""
    count: int | None = None
    total: int | None = None
    index: list[int] | None = None
    uncompiled: int | float | None = None
    compiled: int | float | None = None
    float64: int | float | None = None
    error: float | None = None
    allowed: float | None = None

    def to_dict(self) -> dict:
        """Return the mismatch as a plain dictionary that strict JSON holds, null where a field has no number."""
        return {
            "path": self.path,
            "kind": self.kind,
            "severity": self.severity,
            "detail": self.detail,
            "dtype": self.dtype or None,
            "count": self.count,
            "total": self.total,
            "index": self.index,
            "uncompiled": _number(self.uncompiled),
            "compiled": _number(self.compiled),
            "float64": _number(self.float64),
            "error": _number(self.error),
            "allowed": _number(self.allowed),
        }


def _number(value) -> int | float | None:
    """Return a value as a JSON number, or None for a missing, infinite, or NaN value."""
    if value is None or isinstance(value, int):
        return int(value) if isinstance(value, bool) else value
    return value if math.isfinite(value) else None


def _element(e: torch.Tensor, c: torch.Tensor, r: torch.Tensor | None, index: tuple[int, ...], count: int) -> dict:
    """Return the fields of a Mismatch that name the element at an index and how many elements differ."""
    return {
        "count": count,
        "total": e.numel(),
        "index": list(index),
        "uncompiled": _item(e[index]),
        "compiled": _item(c[index]),
        "float64": _item(r[index]) if r is not None else None,
    }


def _item(value: torch.Tensor) -> int | float:
    item = value.item()
    return int(item) if isinstance(item, bool) else item


def compare_runs(
    eager: list[Leaf],
    compiled: list[Leaf],
    reference: list[Leaf] | None,
    values: bool = True,
    nudged: list[list[Leaf]] | None = None,
) -> list[Mismatch]:
    """Compare the leaves of a compiled run with those of the eager run, judged by the float64 run.

    Without values, tensors are compared by dtype, shape, type, and requires_grad alone, and Python numbers by type.
    The nudged runs are uncompiled runs whose inputs moved by one step. They show how much the program
    amplifies a rounding error, which one uncompiled run may show too small and a float64 program never shows.
    """
    by_path = {leaf.path: leaf for leaf in reference} if reference is not None else {}
    moved = [{leaf.path: leaf for leaf in run} for run in nudged or []]
    found: list[Mismatch] = []
    for e, c in zip(eager, compiled, strict=False):
        if e.path != c.path:
            break
        r = by_path.get(e.path)
        mismatch = compare_leaf(e, c, r, values, [run[e.path] for run in moved if e.path in run])
        if mismatch is not None:
            if reference is not None and r is None:
                mismatch.detail += "; the float64 run has no leaf at this path"
            found.append(mismatch)
    if [leaf.path for leaf in eager] != [leaf.path for leaf in compiled]:
        found.append(_structure(eager, compiled))
    return found


def exceeds_float32(leaves: list[Leaf]) -> bool:
    """Return whether a finite float64 number of a run lies beyond the range of float32, that of float64 on a TPU."""
    return any(bool((_finite_float64(leaf).abs() > _FLOAT32.max).any()) for leaf in leaves)


def _finite_float64(leaf: Leaf) -> torch.Tensor:
    numbers = torch.empty(0)
    if leaf.kind in ("float", "complex"):
        numbers = _number_tensor(leaf.value)
    elif leaf.kind == "tensor" and leaf.value.tensor.dtype in _NARROWER:
        numbers = leaf.value.tensor
        numbers = torch.view_as_real(numbers) if numbers.is_complex() else numbers
    return numbers[torch.isfinite(numbers)]


def explained_by_tpu(mismatch: Mismatch) -> bool:
    """Return whether the float64 arithmetic of a TPU explains a difference between finite float64 numbers.

    It rounds to fewer bits than a CPU and flushes numbers below the smallest normal number of float32 to zero.
    """
    if mismatch.error is None or mismatch.allowed is None:
        return False
    if mismatch.dtype not in ("float64", "complex128") and mismatch.kind != "python":
        return False
    values = torch.tensor([mismatch.uncompiled, mismatch.compiled], dtype=torch.float64)
    # Two numbers of float32 were judged by the steps of float32, which a TPU keeps.
    if bool((values.float().double() == values).all()):
        return False
    return mismatch.error <= max(TPU_FLOAT64_STEPS * mismatch.allowed, ULPS * _FLOAT32.tiny)


def _structure(eager: list[Leaf], compiled: list[Leaf]) -> Mismatch:
    for e, c in zip(eager, compiled, strict=False):
        if e.path != c.path:
            detail = f"uncompiled has {e.path} ({_leaf_summary(e)}), compiled has {c.path} ({_leaf_summary(c)})"
            return Mismatch(e.path, "structure", "gross", detail)
    longer, name = (eager, "uncompiled") if len(eager) > len(compiled) else (compiled, "compiled")
    extra = longer[min(len(eager), len(compiled))]
    return Mismatch(extra.path, "structure", "gross", f"only the {name} run has {extra.path} ({_leaf_summary(extra)})")


def _leaf_summary(leaf: Leaf) -> str:
    if leaf.kind == "tensor":
        t = leaf.value.tensor
        return f"tensor {tuple(t.shape)} {str(t.dtype).replace('torch.', '')}"
    text = repr(leaf.value)
    return text if len(text) <= 80 else text[:77] + "..."


def compare_leaf(
    e: Leaf, c: Leaf, r: Leaf | None, values: bool = True, nudged: list[Leaf] | None = None
) -> Mismatch | None:
    """Compare one leaf of the eager run with the same leaf of a compiled run."""
    if e.kind != c.kind:
        if _zero_grad_for_none(e, c):
            return None
        return _number_and_tensor(e, c) or Mismatch(
            e.path, "type", "gross", f"uncompiled {_leaf_summary(e)}, compiled {_leaf_summary(c)}"
        )
    if e.kind == "tensor":
        ref = r.value if r is not None and r.kind == "tensor" else None
        found = compare_tensor(
            e.path, e.value, c.value, ref, values, [n.value for n in nudged or [] if n.kind == "tensor"]
        )
        if found is not None:
            found.dtype = str(e.value.tensor.dtype).removeprefix("torch.")
        return found
    if e.kind in ("float", "complex"):
        return _compare_number(e, c, r, nudged) if values else None
    # Each run loads the program module afresh, therefore its classes match by name.
    if type(e.value).__qualname__ != type(c.value).__qualname__:
        return Mismatch(
            e.path,
            "type",
            "gross",
            f"uncompiled {type(e.value).__qualname__} {_leaf_summary(e)}, "
            f"compiled {type(c.value).__qualname__} {_leaf_summary(c)}",
        )
    if e.value != c.value and (values or not isinstance(e.value, int)):
        # str() of an iterator holds its memory address, which differs in every run.
        if isinstance(e.value, str) and normalize_repr(e.value) == normalize_repr(c.value):
            return None
        return Mismatch(e.path, "python", "gross", f"uncompiled {_leaf_summary(e)}, compiled {_leaf_summary(c)}")
    return None


def _compare_number(e: Leaf, c: Leaf, r: Leaf | None, nudged: list[Leaf] | None = None) -> Mismatch | None:
    reference = r if r is not None and r.kind == e.kind else None
    et, ct = _number_tensor(e.value), _number_tensor(c.value)
    rt = _number_tensor(reference.value) if reference is not None else None
    detail = f"uncompiled {e.value!r}, compiled {c.value!r}"
    # A complex number is judged as its real and imaginary parts, which its index names.
    parts = list(range(et.numel())) if e.kind == "complex" else None
    bad = _nonfinite_difference(torch.float64, et, ct, rt)
    if bad is not None:
        part = _first_index(bad)[0]
        return Mismatch(e.path, "python", "gross", detail, **_number_element(et, ct, rt, parts, part, bad))
    finite = _finite(et, ct, rt)
    dtype = _judged_dtype(torch.float64, et, ct)
    noise = _nudged_error(dtype, et, [_number_tensor(n.value) for n in nudged or [] if n.kind == e.kind])
    beyond = _beyond_rounding(dtype, et[finite], ct[finite], rt[finite] if rt is not None else None, noise[finite])
    if beyond is not None:
        elements, worst, error, allowed, severity = beyond
        detail += f"; error {error:.3g}, allowed {allowed:.3g}"
        if reference is not None:
            detail += f", float64 {reference.value!r}"
        part = int(finite.nonzero()[worst, 0])
        fields = _number_element(et, ct, rt, parts, part, elements)
        return Mismatch(e.path, "python", severity, detail, error=error, allowed=allowed, **fields)
    signs = _signed_zeros(et[finite], ct[finite], rt[finite] if rt is not None else None)
    if signs.any():
        part = int(finite.nonzero()[int(signs.nonzero()[0, 0]), 0])
        return Mismatch(e.path, "signed-zero", "precision", detail, **_number_element(et, ct, rt, parts, part, signs))
    return None


def _number_element(
    e: torch.Tensor, c: torch.Tensor, r: torch.Tensor | None, parts: list[int] | None, part: int, bad: torch.Tensor
) -> dict:
    """Return the fields of a Mismatch for a Python number, whose index names the part of a complex one."""
    fields = _element(e, c, r, (part,), int(bad.sum()))
    fields["index"] = [part] if parts is not None else []
    return fields


def _number_and_tensor(e: Leaf, c: Leaf) -> Mismatch | None:
    """Return a value difference where a one-element tensor stands for a Python number of another value.

    A tensor that holds the same value is left to the type difference.
    """
    number, tensor = (e, c) if c.kind == "tensor" else (c, e)
    if tensor.kind != "tensor" or number.kind not in ("exact", "float") or type(number.value) not in (bool, int, float):
        return None
    t = tensor.value.tensor
    if t.numel() != 1 or t.is_complex():
        return None
    held = _item(t)
    error, allowed = _number_gap(number.value, held, t.dtype)
    if error <= allowed:
        return None
    detail = f"uncompiled {_leaf_summary(e)}, compiled {_leaf_summary(c)}"
    detail += f" holding {held!r}" if tensor is c else f"; uncompiled holds {held!r}"
    values = (number.value, held) if number is e else (held, number.value)
    fields = {"count": 1, "total": 1, "index": [], "uncompiled": values[0], "compiled": values[1]}
    dtype = str(t.dtype).removeprefix("torch.")
    return Mismatch(e.path, "value", "gross", detail, dtype, error=error, allowed=allowed, **fields)


def _number_gap(value: bool | int | float, held: int | float, dtype: torch.dtype) -> tuple[float, float]:
    """Return the gap between a Python number and the value of a tensor, and the gap that rounding allows."""
    if not (isinstance(value, float) or isinstance(held, float)):
        return float(abs(value - held)), 0.0
    a, b = float(value), float(held)
    if a == b or (math.isnan(a) and math.isnan(b)):
        return 0.0, 0.0
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.inf, 0.0
    eps = torch.finfo(dtype if dtype.is_floating_point else torch.float64).eps
    return abs(a - b), ULPS * eps * max(abs(a), abs(b))


def _number_tensor(value: float | complex) -> torch.Tensor:
    if isinstance(value, complex):
        return torch.tensor([value.real, value.imag], dtype=torch.float64)
    return torch.tensor([value], dtype=torch.float64)


def _zero_grad_for_none(e: Leaf, c: Leaf) -> bool:
    """Return whether a compiled run filled zeros where eager left a gradient None, the open issue #131794."""
    if "['grads']" not in e.path or e.kind != "exact" or e.value is not None or c.kind != "tensor":
        return False
    return not bool(c.value.tensor.count_nonzero())


def compare_tensor(
    path: str,
    e: TensorSnapshot,
    c: TensorSnapshot,
    r: TensorSnapshot | None,
    values: bool = True,
    nudged: list[TensorSnapshot] | None = None,
) -> Mismatch | None:
    """Compare two tensors; a value difference counts only if the float64 run sides with eager."""
    et, ct = e.tensor, c.tensor
    if et.dtype != ct.dtype:
        return Mismatch(path, "dtype", "gross", f"uncompiled {et.dtype}, compiled {ct.dtype}")
    if et.shape != ct.shape:
        if not _same_values_within_rounding(et, ct):
            return Mismatch(path, "shape", "gross", f"uncompiled {tuple(et.shape)}, compiled {tuple(ct.shape)}")
        values = False
    if e.device != c.device:
        return Mismatch(path, "device", "gross", f"uncompiled on {e.device}, compiled on {c.device}")
    if e.type_name != c.type_name:
        return Mismatch(path, "type", "gross", f"uncompiled {e.type_name}, compiled {c.type_name}")
    if e.requires_grad != c.requires_grad:
        return Mismatch(
            path,
            "requires_grad",
            "gross",
            f"uncompiled requires_grad={e.requires_grad}, compiled requires_grad={c.requires_grad}",
        )
    if et.numel() == 0 or not values:
        return None
    rt = r.tensor if r is not None and r.tensor.shape == et.shape else None
    if not (et.is_floating_point() or et.is_complex()):
        return _compare_exact(path, et, ct, rt)
    if rt is not None and rt.dtype != (torch.complex128 if et.is_complex() else torch.float64):
        rt = None
    moved = [n.tensor for n in nudged or [] if (n.tensor.shape, n.tensor.dtype) == (et.shape, et.dtype)]
    if et.is_complex():
        et, ct = torch.view_as_real(et), torch.view_as_real(ct)
        rt = torch.view_as_real(rt) if rt is not None else None
        moved = [torch.view_as_real(n) for n in moved]
    et, ct = et.double(), ct.double()
    dtype = _judged_dtype(e.tensor.dtype, et, ct)
    bad = _nonfinite_difference(e.tensor.dtype, et, ct, rt)
    return _compare_float(path, dtype, et, ct, rt, bad, _nudged_error(dtype, et, [n.double() for n in moved]))


def _judged_dtype(dtype: torch.dtype, e: torch.Tensor, c: torch.Tensor) -> torch.dtype:
    """Return float32 for float64 values that all lie on the float32 grid, as .item() of a float32 tensor gives.

    Values that all lie on the bfloat16 grid as well, such as 0.5 or a power of two, keep the float64 rule.
    """
    narrower = _NARROWER.get(dtype)
    if narrower is None:
        return dtype
    values = torch.cat((e.reshape(-1), c.reshape(-1)))
    values = values[torch.isfinite(values)]
    on_float32 = bool((values.float().double() == values).all())
    short = bool((values.bfloat16().double() == values).all())
    return narrower if on_float32 and not short else dtype


def _same_values_within_rounding(e: torch.Tensor, c: torch.Tensor) -> bool:
    """Return whether 1-D floating tensors of two lengths hold the same values within rounding.

    The output of unique, for one, gains or loses an element where values round apart or together.
    """
    if e.dim() != 1 or c.dim() != 1 or not e.is_floating_point():
        return False
    eps = torch.finfo(e.dtype).eps
    e, c = e.double(), c.double()
    if _nonfinite_classes(e).unique().tolist() != _nonfinite_classes(c).unique().tolist():
        return False
    e, c = e[torch.isfinite(e)], c[torch.isfinite(c)]
    if not (e.numel() and c.numel()):
        return e.numel() == c.numel()
    # Repeated values that only one run has are no rounding effect, as when unique keeps a duplicate.
    if e.numel() - e.unique().numel() != c.numel() - c.unique().numel():
        return False
    return _matched(e, c, eps) and _matched(c, e, eps)


def _matched(values: torch.Tensor, others: torch.Tensor, eps: float) -> bool:
    """Return whether each value lies within the rounding allowance of the nearest of the others."""
    others = others.sort().values
    above = torch.searchsorted(others, values).clamp(max=others.numel() - 1)
    below = (above - 1).clamp(min=0)
    nearest = torch.minimum((others[above] - values).abs(), (others[below] - values).abs())
    allowed = ULPS * eps * (values.abs() + nearest) + SCALE_ULPS * eps * _scale(values)
    return bool((nearest <= allowed).all())


def _compare_exact(path: str, et: torch.Tensor, ct: torch.Tensor, rt: torch.Tensor | None) -> Mismatch | None:
    differ = et != ct
    if not differ.any():
        return None
    reference = rt if rt is not None and rt.dtype == et.dtype else None
    bad = differ & (reference == et) if reference is not None else differ
    if not bad.any():
        return None
    index = _first_index(bad)
    fields = _element(et, ct, reference, index, int(bad.sum()))
    return Mismatch(
        path,
        "value",
        "gross",
        f"{int(bad.sum())} of {et.numel()} elements differ; at {index} uncompiled {et[index].item()}, "
        f"compiled {ct[index].item()}",
        error=float(abs(fields["compiled"] - fields["uncompiled"])),
        allowed=0.0,
        **fields,
    )


def _nonfinite_classes(t: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(t.shape, dtype=torch.int8)
    out[torch.isnan(t)] = 1
    out[t == float("inf")] = 2
    out[t == float("-inf")] = 3
    return out


def _nonfinite_difference(
    dtype: torch.dtype, e: torch.Tensor, c: torch.Tensor, r: torch.Tensor | None
) -> torch.Tensor | None:
    """Return where NaN or infinity differ and the float64 run sides with the uncompiled run, or None.

    A float64 value beyond the range of the dtype sides with an overflow against a finite compiled value that
    does not round it. Such an overflow may also become NaN, since infinities cancel in another order.
    """
    ce, cc = _nonfinite_classes(e), _nonfinite_classes(c)
    bad = ce != cc
    if r is not None:
        real = _REAL.get(dtype, dtype)
        overflow = torch.isfinite(c) & ((c - r).abs() > ULPS * torch.finfo(real).eps * r.abs())
        bad &= (_nonfinite_classes(r) == ce) | (overflow & (_nonfinite_classes(r.to(real)) == ce))
    return bad if bad.any() else None


def _finite(e: torch.Tensor, c: torch.Tensor, r: torch.Tensor | None) -> torch.Tensor:
    finite = torch.isfinite(e) & torch.isfinite(c)
    return finite & torch.isfinite(r) if r is not None else finite


def _nudged_error(dtype: torch.dtype, e: torch.Tensor, nudged: list[torch.Tensor]) -> torch.Tensor:
    """Return how far each element moves among the nudged runs, or 0 where it takes another path there."""
    error = torch.zeros_like(e)
    # A movement below this size is the rounding of terms that cancelled, however small the result.
    rounding = torch.tensor(math.sqrt(torch.finfo(_REAL.get(dtype, dtype)).eps))
    for n in nudged:
        gap = (n - e).abs()
        small = gap <= torch.maximum(FAR_SHARE * (e.abs() + _scale(e)), rounding)
        error = torch.maximum(error, torch.where(small & torch.isfinite(gap), gap, 0.0))
    return error


def _beyond_rounding(
    dtype: torch.dtype, e: torch.Tensor, c: torch.Tensor, r: torch.Tensor | None, nudged: torch.Tensor
) -> tuple[torch.Tensor, int, float, float, str] | None:
    """Return the elements beyond rounding, the worst one with its error and allowance, and the severity."""
    error, allowed = _error_and_allowance(dtype, e, c, r, nudged)
    beyond = error > allowed
    if not beyond.any():
        return None
    worst = int(torch.argmax(torch.where(beyond, error / allowed.clamp_min(1e-300), -1.0)))
    target = r if r is not None else e
    share = GROSS.get(dtype, GROSS_DEFAULT)
    gross = error > share * target.abs() + share * _scale(target)
    severity = "gross" if bool((gross & beyond).any()) else "precision"
    return beyond, worst, float(error[worst]), float(allowed[worst]), severity


def _compare_float(
    path: str,
    dtype: torch.dtype,
    e: torch.Tensor,
    c: torch.Tensor,
    r: torch.Tensor | None,
    bad: torch.Tensor | None,
    nudged: torch.Tensor,
) -> Mismatch | None:
    if bad is not None:
        index = _first_index(bad)
        return Mismatch(
            path,
            "nonfinite",
            "gross",
            f"{int(bad.sum())} of {e.numel()} elements differ in NaN or infinity; at {index} "
            f"uncompiled {e[index].item()}, compiled {c[index].item()}",
            **_element(e, c, r, index, int(bad.sum())),
        )
    finite = _finite(e, c, r)
    if not finite.any():
        return None
    ef, cf = e[finite], c[finite]
    rf = r[finite] if r is not None else None
    places = finite.nonzero()
    beyond = _beyond_rounding(dtype, ef, cf, rf, nudged[finite])
    if beyond is None:
        signs = _signed_zeros(ef, cf, rf)
        if not signs.any():
            return None
        index = tuple(int(i) for i in places[int(signs.nonzero()[0, 0])])
        detail = (
            f"{int(signs.sum())} of {e.numel()} zeros differ in sign; at {index} uncompiled {e[index].item()}, "
            f"compiled {c[index].item()}"
        )
        return Mismatch(path, "signed-zero", "precision", detail, **_element(e, c, r, index, int(signs.sum())))
    elements, worst, error, allowed, severity = beyond
    index = tuple(int(i) for i in places[worst])
    detail = (
        f"{int(elements.sum())} of {e.numel()} elements differ beyond the rounding of "
        f"{str(dtype).removeprefix('torch.')}; at {index} uncompiled {e[index].item():.9g}, "
        f"compiled {c[index].item():.9g}"
    )
    if r is not None:
        detail += f", float64 {r[index].item():.9g}"
    detail += f"; error {error:.3g}, allowed {allowed:.3g}"
    if r is None:
        detail += "; no float64 reference"
    fields = _element(e, c, r, index, int(elements.sum()))
    return Mismatch(path, "value", severity, detail, error=error, allowed=allowed, **fields)


def _error_and_allowance(
    dtype: torch.dtype, e: torch.Tensor, c: torch.Tensor, r: torch.Tensor | None, nudged: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the error of each compiled element and the error that rounding allows there.

    The allowance adds steps of the dtype at the element to fewer steps at the median magnitude of the tensor.
    Each product is formed before the sum, therefore values near the largest float keep a finite allowance.
    """
    eps = torch.finfo(_REAL.get(dtype, dtype)).eps
    direct_error = (c - e).abs()
    direct_allowed = ULPS * eps * torch.maximum(e.abs(), c.abs()) + SCALE_ULPS * eps * _scale(e)
    if r is None:
        return direct_error, torch.maximum(direct_allowed, NOISE * nudged)
    eager_error = torch.maximum((e - r).abs(), nudged)
    error = (c - r).abs()
    scale = _scale(r)
    share = max(FAR_STEPS * eps, FAR_SHARE)
    far = eager_error > share * r.abs() + share * scale
    allowed = (
        SPREAD * eager_error
        + NOISE * _upper_quantile(eager_error[~far])
        + ULPS * eps * r.abs()
        + SCALE_ULPS * eps * scale
    )
    cancelled = ((r != 0) & (r.abs() <= CANCELLED * e.abs())) | (far & (eager_error == nudged))
    noise = NOISE * _error_at_smaller_elements(r, torch.where(far & ~cancelled, 0.0, eager_error), cancelled)
    # Where float64 lies far from the uncompiled run, which rounding amplified or another path of float64 gives,
    # a compiled value passes that is no farther from it, or near the uncompiled value on a unit floor.
    far_error = torch.minimum(direct_error, error)
    floored = direct_allowed + ULPS * eps * FLOOR
    far_allowed = torch.where(error <= eager_error, torch.maximum(floored, far_error), floored)
    return torch.where(far, far_error, error), torch.maximum(torch.where(far, far_allowed, allowed), noise)


def _error_at_smaller_elements(r: torch.Tensor, eager_error: torch.Tensor, cancelled: torch.Tensor) -> torch.Tensor:
    """Return, for each element, the largest uncompiled error among the elements of no larger float64 magnitude.

    Terms that cancel leave the rounding of the terms, not of the small result. Where float64 cancels them to
    almost nothing, every element below that rounding counts as equally small.
    """
    level = float(eager_error[cancelled].max()) if cancelled.any() else 0.0
    magnitude, order = r.abs().clamp_min(level).sort()
    largest = eager_error[order].cummax(0).values
    out = torch.empty_like(largest)
    out[order] = largest[torch.searchsorted(magnitude, magnitude, right=True) - 1]
    return out


def _signed_zeros(e: torch.Tensor, c: torch.Tensor, r: torch.Tensor | None) -> torch.Tensor:
    differ = (e == 0) & (c == 0) & (torch.signbit(e) != torch.signbit(c))
    if r is not None:
        differ &= (r == 0) & (torch.signbit(r) == torch.signbit(e))
    return differ


def _scale(t: torch.Tensor) -> float:
    """Return the median magnitude of the nonzero elements, which one outlier cannot move, or FLOOR without any."""
    magnitudes = t.abs()[t != 0]
    return float(magnitudes.median()) if magnitudes.numel() else FLOOR


def _upper_quantile(t: torch.Tensor) -> float:
    """Return the value below which NOISE_QUANTILE of the elements lie, or 0 for an empty tensor."""
    if not t.numel():
        return 0.0
    return float(t.reshape(-1).kthvalue(int(NOISE_QUANTILE * (t.numel() - 1)) + 1).values)


def _first_index(mask: torch.Tensor) -> tuple[int, ...]:
    return tuple(int(i) for i in mask.nonzero()[0])
