import tempfile
from pathlib import Path

import torch
from functorch.compile import make_boxed_func  # pyright: ignore[reportPrivateImportUsage]
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses.fake_tensor import unset_fake_temporarily


def _real_like(value):
    if isinstance(value, torch.Tensor):
        return torch.empty_strided(value.size(), value.stride(), dtype=value.dtype, device=value.device)
    return value


def _compile_with_aotinductor(graph, example_inputs):
    """Export one functional graph, compile it ahead of time with AOTInductor, and return a function that runs it."""
    # Inside the tracing of Dynamo, AOTInductor reuses its fake mode and fails on the tensor constants of the graph.
    with unset_fake_temporarily(), torch._guards.tracing(None):
        inputs = tuple(_real_like(value) for value in example_inputs)
        program = torch.export.export(graph, inputs, strict=False)
        with tempfile.TemporaryDirectory(prefix="torchparity-aoti-") as folder:
            package = torch._inductor.aoti_compile_and_package(program, package_path=str(Path(folder) / "graph.pt2"))
            runner = torch._inductor.aoti_load_package(package)

    def run(*args):
        return list(runner(*args))

    return make_boxed_func(run)


# AOTAutograd keeps the mutations of the inputs and the views among the outputs, which a package cannot express.
_AUTOGRAD_BACKEND = aot_autograd(fw_compiler=_compile_with_aotinductor)


def aotinductor_backend(graph, example_inputs):
    """Compile a graph of Dynamo with AOTInductor, the backend that a reproduction script imports by this name."""
    return _AUTOGRAD_BACKEND(graph, example_inputs)
