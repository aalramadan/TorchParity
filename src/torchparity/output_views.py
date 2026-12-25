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
        span = 1 + sum((n - 1) * s for n, s in zip(value.shape, value.stride(), strict=True)) if value.numel() else 0
        fits = value.storage_offset() + span <= values[owner].numel()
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
    return _view_or_copy(base.as_strided(size, stride, offset), out)


def input_views(values: list, inputs: list) -> list[tuple[int, list[int], list[int], int] | None]:
    """Return, for each output that views an input, that input and the size, stride, and offset from its start.

    AOTAutograd leaves some of these views, such as a part of a split with a gradient, to the compiled graph.
    """
    tensors = [(i, t) for i, t in enumerate(inputs) if isinstance(t, torch.Tensor) and _static(t)]
    owners = {t.untyped_storage()._cdata: (i, t.storage_offset(), t.dtype) for i, t in reversed(tensors)}
    views: list[tuple[int, list[int], list[int], int] | None] = []
    for value in values:
        static = isinstance(value, torch.Tensor) and _static(value)
        owner, start, dtype = owners.get(value.untyped_storage()._cdata, (None, 0, None)) if static else (None, 0, None)
        if owner is None or value.dtype != dtype:
            views.append(None)
        else:
            views.append((owner, list(value.shape), list(value.stride()), value.storage_offset() - start))
    return views


def view_of_input(args, out: torch.Tensor, view: tuple[int, list[int], list[int], int]) -> torch.Tensor:
    """Return an output as a view of the input that holds its storage, where the two hold the same values."""
    owner, size, stride, offset = view
    arg = args[owner]
    if offset == 0 and size == list(arg.shape) and stride == list(arg.stride()):
        return _view_or_copy(arg, out)
    return _view_or_copy(arg.as_strided(size, stride, arg.storage_offset() + offset), out)


def _view_or_copy(shared: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # A compiled view of other values is a difference of values, which a copy keeps visible.
    return shared if shared.shape == out.shape and shared.dtype == out.dtype and same_values(shared, out) else out


def same_values(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return whether two tensors of one shape and dtype hold the same values, with NaN equal to NaN."""
    if a.is_complex():
        return same_values(torch.view_as_real(a.resolve_conj()), torch.view_as_real(b.resolve_conj()))
    same = (a == b) & (a.signbit() == b.signbit())
    return bool((same | (a.isnan() & b.isnan())).all())
