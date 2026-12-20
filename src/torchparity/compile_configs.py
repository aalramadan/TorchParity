from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from torchparity.onnxruntime_backend import onnxruntime_backend


@dataclass(frozen=True)
class Config:
    """One way to compile a program: a backend with its mode, dynamic flag, Inductor options, and grad mode."""

    name: str
    backend: str | Callable = "inductor"
    mode: str | None = None
    dynamic: bool | None = None
    options: tuple[tuple[str, object], ...] = field(default_factory=tuple)
    cuda_only: bool = False
    cpu_only: bool = False
    inference: bool = False
    # Compiled code that draws its own random numbers cannot match the values that eager draws.
    own_random: bool = False

    def compile(self, target):
        """Return the compiled form of a function or module."""
        kwargs: dict = {"backend": self.backend}
        if self.mode is not None:
            kwargs["mode"] = self.mode
        if self.dynamic is not None:
            kwargs["dynamic"] = self.dynamic
        if self.options:
            # OpenVINO reads its properties from a dict under "config", which a frozen Config cannot hold.
            kwargs["options"] = {k: dict(v) if k == "config" else v for k, v in self.options}
        return torch.compile(target, **kwargs)


CONFIGS = {
    c.name: c
    for c in (
        Config("eager", backend="eager"),
        Config("aot_eager", backend="aot_eager"),
        Config("aot_eager_decomp_partition", backend="aot_eager_decomp_partition"),
        Config("inductor", own_random=True),
        Config("inductor-dynamic", dynamic=True, own_random=True),
        Config("inductor-max-autotune", mode="max-autotune-no-cudagraphs", cuda_only=True, own_random=True),
        Config("inductor-cudagraphs", mode="reduce-overhead", cuda_only=True, own_random=True),
        Config("inductor-cpp-wrapper", options=(("cpp_wrapper", True),), cpu_only=True, own_random=True),
        Config("inductor-freezing", options=(("freezing", True),), inference=True, own_random=True),
        Config("inductor-fallback-random", options=(("fallback_random", True),)),
        Config(
            "openvino",
            backend="openvino",
            options=(("device", "CPU"), ("config", (("INFERENCE_PRECISION_HINT", "f32"),))),
            cpu_only=True,
            inference=True,
            own_random=True,
        ),
        Config(
            "onnxruntime",
            backend=onnxruntime_backend,
            dynamic=False,
            cpu_only=True,
            inference=True,
            own_random=True,
        ),
    )
}

LOCALIZATION = ("eager", "aot_eager", "aot_eager_decomp_partition", "inductor")


def resolve_configs(names: list[str], device: str) -> list[Config]:
    """Return the configurations with these names that apply to the device."""
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        raise ValueError(f"unknown configurations: {', '.join(unknown)}; known: {', '.join(CONFIGS)}")
    return [
        CONFIGS[n]
        for n in names
        if not (CONFIGS[n].cuda_only and device != "cuda") and not (CONFIGS[n].cpu_only and device != "cpu")
    ]
