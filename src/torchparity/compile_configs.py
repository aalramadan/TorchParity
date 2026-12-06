import random
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial

import torch
from torch._dynamo import compiled_autograd


@dataclass(frozen=True)
class Config:
    """One way to compile a program: a backend with its mode, flags, Inductor options, and grad mode."""

    name: str
    backend: str | Callable = "inductor"
    mode: str | None = None
    dynamic: bool | None = None
    options: tuple[tuple[str, object], ...] = field(default_factory=tuple)
    cuda_only: bool = False
    inference: bool = False
    fullgraph: bool = False
    compiled_autograd: bool = False

    def compile(self, target):
        """Return the compiled form of a function or module."""
        kwargs: dict = {"backend": self.backend}
        if self.mode is not None:
            kwargs["mode"] = self.mode
        if self.dynamic is not None:
            kwargs["dynamic"] = self.dynamic
        if self.options:
            kwargs["options"] = dict(self.options)
        if self.fullgraph:
            kwargs["fullgraph"] = True
        return torch.compile(target, **kwargs)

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
    )
}

LOCALIZATION = ("eager", "aot_eager", "aot_eager_decomp_partition", "inductor")
SAMPLED = "inductor-compiled-autograd"
SAMPLED_SHARE = 0.05


def resolve_configs(names: list[str], device: str) -> list[Config]:
    """Return the configurations with these names that apply to the device."""
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        raise ValueError(f"unknown configurations: {', '.join(unknown)}; known: {', '.join(CONFIGS)}")
    return [CONFIGS[n] for n in names if not (CONFIGS[n].cuda_only and device != "cuda")]


def sampled_configs(names: list[str], seed: int) -> list[str]:
    """Add compiled autograd, which the generators never pick, to a small share of the seeds of a fuzzing run."""
    rng = random.Random(f"sampled-configs-{seed}")
    if "inductor" not in names or SAMPLED in names or rng.random() >= SAMPLED_SHARE:
        return names
    return [*names, SAMPLED]
