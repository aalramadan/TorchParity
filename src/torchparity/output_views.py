import torch


def output_values(graph) -> list:
    """Return the traced value of each output of a graph."""
    output = next(node for node in reversed(graph.graph.nodes) if node.op == "output")
    return [getattr(node, "meta", {}).get("val") for node in output.args[0]]


def output_views(values: list) -> list[tuple[int, list[int], list[int], int] | None]:
    """Return, for each output that views the storage of another output, that output and the size, stride, and offset.

    The other output holds the whole storage from its start in order, which a backend without views of outputs,
    such as ONNX Runtime or JAX, returns as its own tensor.
    """
    owners: dict[int, int] = {}
    for i, value in enumerate(values):
        if isinstance(value, torch.Tensor) and _static(value) and value.storage_offset() == 0 and value.is_contiguous():
            owner = owners.setdefault(value.untyped_storage()._cdata, i)
            if value.numel() > values[owner].numel():
                owners[value.untyped_storage()._cdata] = i
    views: list[tuple[int, list[int], list[int], int] | None] = []
    for i, value in enumerate(values):
        owner = owners.get(value.untyped_storage()._cdata) if isinstance(value, torch.Tensor) else None
        if owner is None or owner == i or not _static(value) or value.dtype != values[owner].dtype:
            views.append(None)
            continue
        last = value.storage_offset() + sum((n - 1) * s for n, s in zip(value.shape, value.stride(), strict=True) if n)
        fits = value.numel() > 0 and last < values[owner].numel()
        views.append((owner, list(value.shape), list(value.stride()), value.storage_offset()) if fits else None)
    return views


def _static(value: torch.Tensor) -> bool:
    return all(isinstance(n, int) for n in (*value.shape, *value.stride(), value.storage_offset()))


def shared_view(outputs: list[torch.Tensor], i: int, view: tuple[int, list[int], list[int], int]) -> torch.Tensor:
    """Return output i as a view of the output that holds its storage, where the two hold the same values."""
    owner, size, stride, offset = view
    out = outputs[i]
    base = outputs[owner]
    if base.numel() != base.untyped_storage().nbytes() // base.element_size() or not base.is_contiguous():
        return out
    shared = base.as_strided(size, stride, offset)
    # A compiled view of other values is a difference of values, which a copy keeps visible.
    same = shared.shape == out.shape and bool(((shared == out) | (shared.isnan() & out.isnan())).all())
    return shared if same else out
