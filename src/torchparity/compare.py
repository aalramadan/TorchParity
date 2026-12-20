from dataclasses import dataclass

import torch

from torchparity.tensor_inputs import TensorSnapshot
from torchparity.value_paths import Leaf, same_float

TOLERANCE = {
    torch.float64: 1e-4,
    torch.float32: 1e-4,
    torch.float16: 1e-3,
    torch.bfloat16: 1e-2,
    torch.complex128: 1e-4,
    torch.complex64: 1e-4,
}
GROSS = {torch.float16: 5e-2, torch.bfloat16: 5e-2}
GROSS_DEFAULT = 1e-2
MULTIPLIER = 3.0


@dataclass
class Mismatch:
    """A difference between the eager run and a compiled run at one observed path."""

    path: str
    kind: str
    severity: str
    detail: str
    dtype: str = ""

    def to_dict(self) -> dict:
        """Return the mismatch as a plain dictionary, with the dtype of a tensor leaf."""
        found = {"path": self.path, "kind": self.kind, "severity": self.severity, "detail": self.detail}
        if self.dtype:
            found["dtype"] = self.dtype
        return found


def compare_runs(
    eager: list[Leaf], compiled: list[Leaf], reference: list[Leaf] | None, values: bool = True
) -> list[Mismatch]:
    """Compare the leaves of a compiled run with those of the eager run, judged by the float64 run.

    Without values, tensors are compared by dtype, shape, type, and requires_grad alone.
    """
    by_path = {leaf.path: leaf for leaf in reference} if reference is not None else {}
    found: list[Mismatch] = []
    for e, c in zip(eager, compiled, strict=False):
        if e.path != c.path:
            break
        r = by_path.get(e.path)
        mismatch = compare_leaf(e, c, r, values)
        if mismatch is not None:
            if reference is not None and r is None:
                mismatch.detail += "; the float64 run has no leaf at this path"
            found.append(mismatch)
    if [leaf.path for leaf in eager] != [leaf.path for leaf in compiled]:
        found.append(_structure(eager, compiled))
    return found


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


def compare_leaf(e: Leaf, c: Leaf, r: Leaf | None, values: bool = True) -> Mismatch | None:
    """Compare one leaf of the eager run with the same leaf of a compiled run."""
    if e.kind != c.kind:
        if _zero_grad_for_none(e, c):
            return None
        return Mismatch(e.path, "type", "gross", f"uncompiled {_leaf_summary(e)}, compiled {_leaf_summary(c)}")
    if e.kind == "tensor":
        ref = r.value if r is not None and r.kind == "tensor" else None
        found = compare_tensor(e.path, e.value, c.value, ref, values)
        if found is not None:
            found.dtype = str(e.value.tensor.dtype).removeprefix("torch.")
        return found
    if e.kind in ("float", "complex") and r is not None and r.kind == e.kind:
        return _compare_number(e, c, r)
    if e.kind in ("float", "complex"):
        if _same_number(e, c):
            return None
        return Mismatch(e.path, "python", "gross", f"uncompiled {e.value!r}, compiled {c.value!r}")
    # Each run loads the program module afresh, therefore its classes match by name.
    if type(e.value).__qualname__ != type(c.value).__qualname__:
        return Mismatch(
            e.path,
            "type",
            "gross",
            f"uncompiled {type(e.value).__qualname__} {_leaf_summary(e)}, "
            f"compiled {type(c.value).__qualname__} {_leaf_summary(c)}",
        )
    if e.value != c.value:
        return Mismatch(e.path, "python", "gross", f"uncompiled {_leaf_summary(e)}, compiled {_leaf_summary(c)}")
    return None


def _compare_number(e: Leaf, c: Leaf, r: Leaf) -> Mismatch | None:
    if _same_number(e, c):
        return None
    dtype = torch.complex128 if e.kind == "complex" else torch.float64
    et, ct, rt = (torch.tensor([leaf.value], dtype=dtype) for leaf in (e, c, r))
    if e.kind == "complex":
        et, ct, rt = torch.view_as_real(et), torch.view_as_real(ct), torch.view_as_real(rt)
    found = _compare_float(e.path, dtype, et, ct, rt, tolerate=False)
    if found is not None:
        found.kind = "python"
    return found


def _same_number(e: Leaf, c: Leaf) -> bool:
    if e.kind == "complex":
        return same_float(e.value.real, c.value.real) and same_float(e.value.imag, c.value.imag)
    return same_float(e.value, c.value, rel=1e-5, abs_=1e-7)


def _zero_grad_for_none(e: Leaf, c: Leaf) -> bool:
    """Return whether a compiled run filled zeros where eager left a gradient None, the open issue #131794."""
    if "['grads']" not in e.path or e.kind != "exact" or e.value is not None or c.kind != "tensor":
        return False
    return not bool(c.value.tensor.count_nonzero())


def compare_tensor(
    path: str, e: TensorSnapshot, c: TensorSnapshot, r: TensorSnapshot | None, values: bool = True
) -> Mismatch | None:
    """Compare two tensors; a value difference counts only if the float64 run sides with eager."""
    et, ct = e.tensor, c.tensor
    if et.dtype != ct.dtype:
        return Mismatch(path, "dtype", "gross", f"uncompiled {et.dtype}, compiled {ct.dtype}")
    if et.shape != ct.shape:
        return Mismatch(path, "shape", "gross", f"uncompiled {tuple(et.shape)}, compiled {tuple(ct.shape)}")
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
    if et.is_complex():
        et, ct = torch.view_as_real(et), torch.view_as_real(ct)
        rt = torch.view_as_real(rt) if rt is not None else None
    return _compare_float(path, e.tensor.dtype, et.double(), ct.double(), rt.double() if rt is not None else None)


def _compare_exact(path: str, et: torch.Tensor, ct: torch.Tensor, rt: torch.Tensor | None) -> Mismatch | None:
    differ = et != ct
    if not differ.any():
        return None
    bad = differ & (rt == et) if rt is not None and rt.dtype == et.dtype else differ
    if not bad.any():
        return None
    index = _first_index(bad)
    return Mismatch(
        path,
        "value",
        "gross",
        f"{int(bad.sum())} of {et.numel()} elements differ; at {index} uncompiled {et[index].item()}, "
        f"compiled {ct[index].item()}",
    )


def _nonfinite_classes(t: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(t.shape, dtype=torch.int8)
    out[torch.isnan(t)] = 1
    out[t == float("inf")] = 2
    out[t == float("-inf")] = 3
    return out


def _compare_float(
    path: str,
    dtype: torch.dtype,
    e: torch.Tensor,
    c: torch.Tensor,
    r: torch.Tensor | None,
    tolerate: bool = True,
) -> Mismatch | None:
    tol = TOLERANCE.get(dtype, 1e-4)
    ce, cc = _nonfinite_classes(e), _nonfinite_classes(c)
    cr = _nonfinite_classes(r) if r is not None else None
    differ = ce != cc
    if differ.any():
        bad = differ & (cr == ce) if cr is not None else differ
        if bad.any():
            index = _first_index(bad)
            return Mismatch(
                path,
                "nonfinite",
                "gross",
                f"{int(bad.sum())} of {e.numel()} elements differ in NaN or infinity; at {index} "
                f"uncompiled {e[index].item()}, compiled {c[index].item()}",
            )
    finite = (ce == 0) & (cc == 0)
    if cr is not None:
        finite &= cr == 0
    if not finite.any():
        return None
    ef, cf = e[finite], c[finite]
    if tolerate and torch.allclose(cf, ef, atol=tol, rtol=tol):
        return None
    if r is not None:
        rf = r[finite]
        eager_error = _rmse(ef, rf)
        compiled_error = _rmse(cf, rf)
        if compiled_error <= MULTIPLIER * eager_error + tol / 10:
            return None
        scale = max(float(rf.abs().max()), 1e-6)
        worst = float((cf - rf).abs().max()) / scale
        detail = (
            f"RMSE against float64: compiled {compiled_error:.3g}, uncompiled {eager_error:.3g}; "
            f"largest compiled error {worst:.3g} of the largest magnitude"
        )
    else:
        scale = max(float(ef.abs().max()), 1e-6)
        worst = float((cf - ef).abs().max()) / scale
        detail = f"no float64 reference; largest difference {worst:.3g} of the largest magnitude"
    gap = (c - e).abs() > tol * (1 + e.abs())
    gap &= finite
    index = _first_index(gap) if gap.any() else _first_index(finite)
    severity = "gross" if worst > GROSS.get(dtype, GROSS_DEFAULT) else "precision"
    detail += f"; at {index} uncompiled {e[index].item():.6g}, compiled {c[index].item():.6g}"
    if r is not None:
        detail += f", float64 {r[index].item():.6g}"
    return Mismatch(path, "value", severity, detail)


def _rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((a - b) ** 2)))


def _first_index(mask: torch.Tensor) -> tuple[int, ...]:
    return tuple(int(i) for i in mask.nonzero()[0])
