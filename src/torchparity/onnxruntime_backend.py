import torch
from functorch.compile import make_boxed_func  # pyright: ignore[reportPrivateImportUsage]
from torch._dynamo.backends.common import aot_autograd


def _export_to_onnxruntime(graph, example_inputs):
    """Export one functional graph to ONNX and return a function that runs the model in ONNX Runtime."""
    program = torch.onnx.export(graph, tuple(example_inputs), dynamo=True, verbose=False)
    assert program is not None

    def run(*args):
        return list(program(*args))

    return make_boxed_func(run)


# AOTAutograd keeps the mutations of the inputs and the views among the outputs, which an ONNX model cannot express.
_AUTOGRAD_BACKEND = aot_autograd(fw_compiler=_export_to_onnxruntime)


def onnxruntime_backend(graph, example_inputs):
    """Compile a graph of Dynamo with ONNX Runtime, the backend that a reproduction script imports by this name."""
    return _AUTOGRAD_BACKEND(graph, example_inputs)
