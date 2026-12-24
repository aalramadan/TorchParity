import torch
from functorch.compile import make_boxed_func  # pyright: ignore[reportPrivateImportUsage]
from torch._dynamo.backends.common import aot_autograd

from torchparity.output_views import output_values, output_views, shared_view
from torchparity.prim_decompositions import PRIM_DECOMPOSITIONS


def _export_to_onnxruntime(graph, example_inputs):
    """Export one functional graph to ONNX and return a function that runs the model in ONNX Runtime."""
    program = torch.onnx.export(graph, tuple(example_inputs), dynamo=True, verbose=False)
    assert program is not None
    values = output_values(graph)
    complex_outputs = [isinstance(value, torch.Tensor) and value.is_complex() for value in values]
    views = output_views(values)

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
            shared_view(outputs, i, view) if view else out
            for i, (out, view) in enumerate(zip(outputs, views, strict=True))
        ]

    return make_boxed_func(run)


# AOTAutograd keeps the mutations of the inputs and the outputs that view inputs, which an ONNX model cannot express.
_AUTOGRAD_BACKEND = aot_autograd(fw_compiler=_export_to_onnxruntime, decompositions=PRIM_DECOMPOSITIONS)


def onnxruntime_backend(graph, example_inputs):
    """Compile a graph of Dynamo with ONNX Runtime, the backend that a reproduction script imports by this name."""
    return _AUTOGRAD_BACKEND(graph, example_inputs)
