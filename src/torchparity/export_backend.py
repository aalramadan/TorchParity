import torch
from functorch.compile import make_boxed_func  # pyright: ignore[reportPrivateImportUsage]
from torch._dynamo.backends.common import aot_autograd


def _run_exported(graph, example_inputs):
    """Export one functional graph, lower it to the core ATen operators, and return a function that runs it."""
    module = torch.export.export(graph, tuple(example_inputs), strict=False).run_decompositions().module()

    def run(*args):
        return list(module(*args))

    return make_boxed_func(run)


# An exported program returns new tensors where the program returns views of its inputs; AOTAutograd keeps the views.
_AUTOGRAD_BACKEND = aot_autograd(fw_compiler=_run_exported)


def export_backend(graph, example_inputs):
    """Run a graph of Dynamo as its exported program, lowered to the core ATen operators like a deployed model."""
    return _AUTOGRAD_BACKEND(graph, example_inputs)
