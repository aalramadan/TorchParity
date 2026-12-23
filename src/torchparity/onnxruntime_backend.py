import torch
from functorch.compile import make_boxed_func  # pyright: ignore[reportPrivateImportUsage]
from torch._dynamo.backends.common import aot_autograd


def _export_to_onnxruntime(graph, example_inputs):
    """Export one functional graph to ONNX and return a function that runs the model in ONNX Runtime."""
    program = torch.onnx.export(graph, tuple(example_inputs), dynamo=True, verbose=False)
    assert program is not None
    complex_outputs = _complex_outputs(graph)

    def run(*args):
        outputs = list(program(*args))
        if len(outputs) != len(complex_outputs):
            return outputs
        # ONNX holds a complex tensor as its real view, with the real and imaginary parts in a last dimension of 2.
        return [
            torch.view_as_complex(out.contiguous()) if is_complex else out
            for out, is_complex in zip(outputs, complex_outputs, strict=True)
        ]

    return make_boxed_func(run)


def _complex_outputs(graph) -> list[bool]:
    """Return, for each output of a graph, whether its value is a complex tensor."""
    output = next(node for node in reversed(graph.graph.nodes) if node.op == "output")
    values = [getattr(node, "meta", {}).get("val") for node in output.args[0]]
    return [isinstance(value, torch.Tensor) and value.is_complex() for value in values]


# AOTAutograd keeps the mutations of the inputs and the views among the outputs, which an ONNX model cannot express.
_AUTOGRAD_BACKEND = aot_autograd(fw_compiler=_export_to_onnxruntime)


def onnxruntime_backend(graph, example_inputs):
    """Compile a graph of Dynamo with ONNX Runtime, the backend that a reproduction script imports by this name."""
    return _AUTOGRAD_BACKEND(graph, example_inputs)
