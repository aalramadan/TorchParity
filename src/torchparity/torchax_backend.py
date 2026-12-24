import os
from functools import cache, partial

import jax
import torch
from functorch.compile import make_boxed_func  # pyright: ignore[reportPrivateImportUsage]
from jax.experimental import topologies
from jax.sharding import SingleDeviceSharding
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses.fake_tensor import unset_fake_temporarily

from torchparity.output_views import input_views, output_values, output_views, shared_view, view_of_input
from torchparity.prim_decompositions import PRIM_DECOMPOSITIONS

try:
    import torchax
    import torchax.interop
    from torchax.ops import mappings
except ImportError:
    raise
except Exception as exc:
    # A release of torchax may register operators that a newer PyTorch has removed.
    raise ImportError(f"torchax failed at import: {type(exc).__name__}: {exc}") from exc

# libtpu takes a lock file per process; the offline TPU compiles of several workers load it at once.
os.environ.setdefault("ALLOW_MULTIPLE_LIBTPU_LOAD", "1")
torchax.enable_accuracy_mode()
# torchax reports its device as an available accelerator without streams, which Dynamo of PyTorch 2.16 asks for.
torchax.device_module.is_available = lambda: False
# torchax turns off the fast path of attention at import; the uncompiled runs keep the default of PyTorch.
torch.backends.mha.set_fastpath_enabled(True)
_ENV = torchax.default_env()
# torchax names its own device jax and treats a CPU tensor as one that leaves JAX.
_JAX = torch.device("jax")


class TpuCompileFailed(Exception):
    """The TPU compiler rejected a graph that JAX compiles for the device of the values."""


def torchax_backend(graph, example_inputs, options: dict | None = None):
    """Run each graph of Dynamo through torchax under jax.jit and return torch tensors.

    The option platform names the JAX platform that computes the values, the default platform without it.
    The option topology also compiles each graph for one chip of that TPU topology and computes on the JAX CPU.
    """
    compiler = partial(_compile_graph, **(options or {}))
    # Without its updates in the graph, AOTAutograd rejects an update of a view of a leaf, which inductor accepts.
    compile_graph = aot_autograd(
        fw_compiler=compiler, decompositions=PRIM_DECOMPOSITIONS, keep_inference_input_mutations=True
    )
    return compile_graph(graph, example_inputs)


def _compile_graph(graph, example_inputs, platform: str | None = None, topology: str | None = None):
    """Compile an ATen graph with jax.jit for one JAX device and return a function that runs it on torch tensors."""
    device = jax.devices("cpu" if topology else platform)[0]
    values = output_values(graph)
    of_outputs = output_views(values)
    of_inputs = input_views(values, [n.meta.get("val") for n in graph.graph.nodes if n.op == "placeholder"])
    updated = _return_updates(graph)
    jitted = jax.jit(partial(_run_graph, graph))
    # The fake tensors of Dynamo would stand in for the tensor constants of the graph.
    with unset_fake_temporarily():
        _place_in_jax(graph)
        compiled = jitted.lower(*_specs(example_inputs, device)).compile()
        if topology:
            try:
                jitted.lower(*_specs(example_inputs, tpu_chip(topology))).compile()
            except Exception as exc:
                raise TpuCompileFailed(f"the TPU compile for {topology} failed: {type(exc).__name__}: {exc}") from exc

    traced = [(t.dtype, tuple(t.shape)) for t in example_inputs]

    def run(*args):
        _check_types(args, traced)
        arrays = [jax.device_put(mappings.t2j(a, use_dlpack=False), device) for a in args]
        results, _ENV.prng_key = compiled(jax.device_put(_ENV.prng_key, device), *arrays)
        # The NumPy view of a JAX array is read-only and shares its buffer.
        outputs = [None if out is None else mappings.j2t(out, use_dlpack=False).clone() for out in results]
        for i, value in zip(updated, outputs[len(values) :], strict=True):
            args[i].copy_(value)
        returned = outputs[: len(values)]
        for i, (of_input, of_output) in enumerate(zip(of_inputs, of_outputs, strict=True)):
            if of_input:
                returned[i] = view_of_input(args, outputs[i], of_input)
            elif of_output:
                returned[i] = shared_view(outputs, i, of_output)
        return returned

    return make_boxed_func(run)


def _check_types(args, traced) -> None:
    """Fail for an input of another dtype or shape than its trace, which a graph that ran before returned."""
    for i, (arg, (dtype, shape)) in enumerate(zip(args, traced, strict=True)):
        if arg.dtype != dtype:
            raise TypeError(f"input {i} of the graph is {arg.dtype}, compiled for {dtype}")
        if tuple(arg.shape) != shape:
            raise TypeError(f"input {i} of the graph has the shape {tuple(arg.shape)}, compiled for {shape}")


@cache
def tpu_chip(topology: str):
    """Return the first chip of a TPU topology, such as v5e:1x1, which libtpu describes without a TPU."""
    return topologies.get_topology_desc(topology_name=topology, platform="tpu").devices[0]


def _specs(inputs, device) -> list[jax.ShapeDtypeStruct]:
    """Return the shapes and dtypes of the PRNG key of torchax and of the inputs of a graph, placed on a device."""
    sharding = SingleDeviceSharding(device)
    key = jax.ShapeDtypeStruct(_ENV.prng_key.shape, _ENV.prng_key.dtype, sharding=sharding)
    shapes = [jax.ShapeDtypeStruct(tuple(t.shape), mappings.t2j_dtype(t.dtype), sharding=sharding) for t in inputs]
    return [key, *shapes]


def _return_updates(graph) -> list[int]:
    """Return the new values of updated inputs as further outputs of a graph and list the positions of those inputs."""
    inputs = [node for node in graph.graph.nodes if node.op == "placeholder"]
    updates = [
        node for node in graph.graph.nodes if node.target is torch.ops.aten.copy_.default and node.args[0] in inputs
    ]
    output = next(node for node in reversed(graph.graph.nodes) if node.op == "output")
    output.args = ((*output.args[0], *(node.args[1] for node in updates)),)
    positions = [inputs.index(node.args[0]) for node in updates]
    for node in updates:
        node.replace_all_uses_with(node.args[1])
        graph.graph.erase_node(node)
    return positions


def _place_in_jax(graph) -> None:
    """Turn the tensor constants of a graph into tensors of torchax and create its CPU tensors in JAX."""
    for node in graph.graph.nodes:
        value = getattr(graph, node.target, None) if node.op == "get_attr" else None
        if type(value) is torch.Tensor:
            setattr(graph, node.target, _ENV.to_xla(value))
        device = node.kwargs.get("device")
        if isinstance(device, torch.device) and device.type == "cpu":
            node.update_kwarg("device", _JAX)
    graph.recompile()


def _run_graph(graph, key, *arrays):
    """Run an ATen graph on JAX arrays through torchax and return its outputs and the next PRNG key."""
    with _ENV.override_property(prng=key):
        outputs = torchax.interop.call_torch(graph, *arrays)
        return outputs, _ENV.prng_key
