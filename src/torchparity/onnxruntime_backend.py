import torch
from functorch.compile import make_boxed_func  # pyright: ignore[reportPrivateImportUsage]
from torch._dynamo.backends.common import aot_autograd


def _export_to_onnxruntime(graph, example_inputs):
    """Export one functional graph to ONNX and return a function that runs the model in ONNX Runtime."""
    program = torch.onnx.export(graph, tuple(example_inputs), dynamo=True, verbose=False)
    assert program is not None
    values = _output_values(graph)
    complex_outputs = [isinstance(value, torch.Tensor) and value.is_complex() for value in values]
    views = _output_views(values)

    def run(*args):
        outputs = list(program(*args))
        if len(outputs) != len(complex_outputs):
            return outputs
        # ONNX holds a complex tensor as its real view, with the real and imaginary parts in a last dimension of 2.
        outputs = [
            torch.view_as_complex(out.contiguous()) if is_complex else out
            for out, is_complex in zip(outputs, complex_outputs, strict=True)
        ]
        return [
            _shared(outputs, i, view) if view else out for i, (out, view) in enumerate(zip(outputs, views, strict=True))
        ]

    return make_boxed_func(run)


def _output_values(graph) -> list:
    """Return the traced value of each output of a graph."""
    output = next(node for node in reversed(graph.graph.nodes) if node.op == "output")
    return [getattr(node, "meta", {}).get("val") for node in output.args[0]]


def _output_views(values: list) -> list[tuple[int, list[int], list[int], int] | None]:
    """Return, for each output that views the storage of another output, that output and the size, stride, and offset.

    The other output holds the whole storage from its start in order, which ONNX Runtime keeps as its own tensor.
    """
    owners: dict[int, int] = {}
    for i, value in enumerate(values):
        if isinstance(value, torch.Tensor) and _static(value) and value.storage_offset() == 0 and value.is_contiguous():
            owners.setdefault(value.untyped_storage()._cdata, i)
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


def _shared(outputs: list[torch.Tensor], i: int, view: tuple[int, list[int], list[int], int]) -> torch.Tensor:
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


# AOTAutograd keeps the mutations of the inputs and the outputs that view inputs, which an ONNX model cannot express.
_AUTOGRAD_BACKEND = aot_autograd(fw_compiler=_export_to_onnxruntime)


def onnxruntime_backend(graph, example_inputs):
    """Compile a graph of Dynamo with ONNX Runtime, the backend that a reproduction script imports by this name."""
    return _AUTOGRAD_BACKEND(graph, example_inputs)
