import importlib.util
import os
import random
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch._dynamo import compiled_autograd

from torchparity.aotinductor_backend import aotinductor_backend
from torchparity.export_backend import export_backend
from torchparity.inductor_options import OPTIONS_CONFIG, named_options
from torchparity.onnxruntime_backend import onnxruntime_backend


@dataclass(frozen=True)
class Config:
    """One way to compile a program: a backend with its mode, flags, Inductor options, and grad mode."""

    name: str
    backend: str | Callable = "inductor"
    mode: str | None = None
    dynamic: bool | None = None
    options: tuple[tuple[str, Any], ...] = field(default_factory=tuple)
    cuda_only: bool = False
    inference: bool = False
    cpu_only: bool = False
    tpu_only: bool = False
    # Compiled code that draws its own random numbers cannot match the values of the uncompiled run.
    own_random: bool = False
    # The compiled code sets each number below the smallest normal number of its type to zero, as XLA and IREE do.
    flushes_subnormals: bool = False
    # Each output of the compiled code is a tensor of its own, also where the program returns a view.
    returns_copies: bool = False
    fullgraph: bool = False
    compiled_autograd: bool = False
    # A call of the compiled code that fails leaves the runtime of the process broken for every later call.
    restart_after_failed_call: bool = False

    def compile(self, target):
        """Return the compiled form of a function or module."""
        return torch.compile(target, **self.compile_arguments())

    def compile_arguments(self) -> dict:
        """Return the arguments that torch.compile gets beside the target."""
        kwargs: dict = {"backend": self.backend}
        if self.mode is not None:
            kwargs["mode"] = self.mode
        if self.dynamic is not None:
            kwargs["dynamic"] = self.dynamic
        if self.options:
            # OpenVINO reads its properties from a dict under "config", which a frozen Config cannot hold.
            kwargs["options"] = {k: dict(v) if k == "config" else v for k, v in self.options}
        if self.fullgraph:
            kwargs["fullgraph"] = True
        return kwargs

    def run_context(self) -> AbstractContextManager:
        """Return the context of a compiled run, which captures each backward pass under compiled autograd."""
        if not self.compiled_autograd:
            return nullcontext()
        options = {"options": dict(self.options)} if self.options else {}
        return compiled_autograd._enable(partial(torch.compile, backend=self.backend, **options))

    def with_fallback_random(self) -> "Config":
        """Return this Inductor configuration with the random numbers of the uncompiled run."""
        return replace(
            self, options=(*(o for o in self.options if o[0] != "fallback_random"), ("fallback_random", True))
        )


# The package registers the torchax backend with Dynamo by this name; Dynamo imports it only when a run uses it.
TORCHAX_BACKEND = "torchparity_torchax"
TPU_TOPOLOGY_VARIABLE = "TORCHPARITY_TPU_TOPOLOGY"

CONFIGS = {
    c.name: c
    for c in (
        Config("eager", backend="eager"),
        Config("aot_eager", backend="aot_eager"),
        Config("aot_eager_decomp_partition", backend="aot_eager_decomp_partition"),
        Config("inductor"),
        Config("inductor-dynamic", dynamic=True),
        Config("inductor-max-autotune", mode="max-autotune-no-cudagraphs"),
        Config("inductor-cudagraphs", mode="reduce-overhead", cuda_only=True),
        Config("inductor-cpp-wrapper", options=(("cpp_wrapper", True),)),
        Config("inductor-freezing", options=(("freezing", True),), inference=True),
        Config("inductor-fallback-random", options=(("fallback_random", True),)),
        Config("inductor-fullgraph", fullgraph=True),
        Config("inductor-compiled-autograd", compiled_autograd=True),
        # Each program draws its options from its seed, and the name of the configuration then holds them.
        Config(OPTIONS_CONFIG),
        Config("inductor-halide", options=(("cpu_backend", "halide"), ("cuda_backend", "halide"))),
        Config(
            "openvino",
            backend="openvino",
            options=(("device", "CPU"), ("config", (("INFERENCE_PRECISION_HINT", "f32"),))),
            cpu_only=True,
            inference=True,
            own_random=True,
            returns_copies=True,
        ),
        Config(
            "onnxruntime",
            backend=onnxruntime_backend,
            dynamic=False,
            cpu_only=True,
            inference=True,
            own_random=True,
        ),
        Config("export", backend=export_backend, dynamic=False, inference=True, own_random=True),
        Config("aotinductor", backend=aotinductor_backend, dynamic=False, inference=True, own_random=True),
        Config("tvm", backend="tvm", dynamic=False, cpu_only=True, inference=True, own_random=True),
        Config(
            "iree",
            backend="iree_turbine",
            dynamic=False,
            cpu_only=True,
            inference=True,
            own_random=True,
            flushes_subnormals=True,
            returns_copies=True,
            restart_after_failed_call=True,
        ),
        Config(
            "torchax",
            backend=TORCHAX_BACKEND,
            dynamic=False,
            cpu_only=True,
            own_random=True,
            flushes_subnormals=True,
        ),
        Config(
            "torchax-tpu",
            backend=TORCHAX_BACKEND,
            dynamic=False,
            options=(("topology", os.environ.get(TPU_TOPOLOGY_VARIABLE, "v5e:1x1")),),
            cpu_only=True,
            own_random=True,
            flushes_subnormals=True,
        ),
        Config("torchtpu", backend="tpu", dynamic=False, tpu_only=True, own_random=True),
    )
}


def _halide_schedulers() -> Path | None:
    """Return the folder of the installed halide package that holds its schedulers."""
    package = importlib.util.find_spec("halide")
    folders = package.submodule_search_locations or () if package else ()
    return next((file.parent for f in folders for file in Path(f).glob("lib*/libautoschedule_*.so")), None)


# Inductor finds the schedulers of Halide 22 through this variable alone.
if schedulers := _halide_schedulers():
    os.environ.setdefault("HALIDE_LIB", str(schedulers))
# A check on a TPU runs TorchTPU there where its configurations name it, and torchax for any other configuration.
ON_TPU = {
    "torchax": replace(CONFIGS["torchax"], options=(("platform", "tpu"),)),
    "torchtpu": CONFIGS["torchtpu"],
}

LOCALIZATION = ("eager", "aot_eager", "aot_eager_decomp_partition", "inductor")
SAMPLED = "inductor-compiled-autograd"
SAMPLED_SHARE = 0.05


def find_config(name: str | None) -> Config | None:
    """Return the configuration with this name, which may hold drawn options, or None for an unknown name."""
    name = name or ""
    options = named_options(name)
    return CONFIGS.get(name) if options is None else replace(CONFIGS[OPTIONS_CONFIG], name=name, options=options)


def config_on(name: str, device: str) -> Config:
    """Return the configuration that a check of this name runs on a device."""
    if device == "tpu":
        return ON_TPU.get(name, ON_TPU["torchax"])
    return find_config(name) or CONFIGS[name]


def resolve_configs(names: list[str], device: str) -> list[Config]:
    """Return the configurations with these names that apply to the device."""
    unknown = [n for n in names if find_config(n) is None]
    if unknown:
        raise ValueError(f"unknown configurations: {', '.join(unknown)}; known: {', '.join(CONFIGS)}")
    if device == "tpu":
        if set(ON_TPU) <= set(names):
            raise ValueError("a TPU serves torchax or torchtpu, one at a time; name one of them")
        return [ON_TPU["torchtpu" if "torchtpu" in names else "torchax"]]
    return [
        c
        for c in (config_on(n, device) for n in names)
        if not (c.tpu_only or (c.cuda_only if device != "cuda" else c.cpu_only))
    ]


def sampled_configs(names: list[str], seed: int) -> list[str]:
    """Add compiled autograd, which the generators never pick, to a small share of the seeds of a fuzzing run."""
    rng = random.Random(f"sampled-configs-{seed}")
    if "inductor" not in names or SAMPLED in names or rng.random() >= SAMPLED_SHARE:
        return names
    return [*names, SAMPLED]
