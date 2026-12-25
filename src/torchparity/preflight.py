"""Checks before a run that this machine has the requested devices and can compile for each configuration.

The compile check runs a trivial program in a child process with an empty Inductor cache.
"""

import functools
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import torch

from torchparity.child_check import child_environment
from torchparity.compile_configs import TPU_TOPOLOGY_VARIABLE, config_on, resolve_configs
from torchparity.device_access import jax_platforms
from torchparity.process_groups import child_group, end_with_parent
from torchparity.tensor_inputs import tensor_device

DEVICES: dict[str, Callable[[], bool]] = {
    "cpu": lambda: True,
    "cuda": lambda: torch.cuda.is_available(),
    "tpu": lambda: tpu_problem() is None,
}
# A child process asks for the TPU and leaves it free for the workers; the lock file that libtpu keeps after the
# offline TPU compiles would otherwise hide whether a TPU is there.
TPU_CHECKS = {
    "JAX": "import jax\njax.devices('tpu')\n",
    "TorchTPU": "import sys\nimport torch\nimport torch_tpu\n"
    "if not hasattr(torch, 'tpu'):\n    sys.exit('no TPU found')\ntorch.ones(1, device='tpu').cpu()\n",
}
# Every generated program compiles under Inductor; the tensor generator samples these configurations on these
# devices only after they pass the preflight of the run.
GENERATED = "inductor"
OPTIONAL = {"inductor-cpp-wrapper": ("cpu", "cuda"), "inductor-max-autotune": ("cuda",)}
UNAVAILABLE_VARIABLE = "TORCHPARITY_UNAVAILABLE_CONFIGS"
# A backend of Dynamo alone needs no compiler; options and modes of Inductor that need more than Inductor itself.
NO_COMPILER = ("eager", "aot_eager", "aot_eager_decomp_partition")
OWN_TOOLCHAIN = ("cpp_wrapper", "cpu_backend", "cuda_backend")
KEY_VARIABLES = (
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "CUDA_HOME",
    "CUDA_PATH",
    "HALIDE_LIB",
    "CC",
    "CXX",
    "PATH",
    TPU_TOPOLOGY_VARIABLE,
)
# TVM translates no Tensor.t(), therefore the product takes the square input twice.
TRIVIAL = "def trivial(x):\n    return (x @ x).sin() + 1\n"
MISSING_PIECES = (
    ("Python.h", "the header files of Python (Python.h): install python3-dev, or put the folder of Python.h on CPATH"),
    ("CUDA_HOME", "CUDA_HOME, the folder of the CUDA toolkit, such as /usr/local/cuda"),
    ("env HALIDE_LIB", "HALIDE_LIB, the folder lib64 of the installed halide package"),
    ("InvalidCxxCompiler", "a C++ compiler, such as g++"),
    ("No such file or directory: 'g++'", "a C++ compiler, such as g++"),
    (
        "torchax failed at import",
        "a torchax that imports with this PyTorch, which its last release may lag behind: "
        "pip install --upgrade --pre torchax",
    ),
    ("JAX TPU support not installed", "libtpu, the TPU compiler of JAX: pip install 'jax[tpu]'"),
    ("device string: tpu", "TorchTPU with a TPU that it supports: pip install 'torchparity[torchtpu]'"),
)
PACKAGE_ERRORS = ("No module named", "ModuleNotFoundError", "ImportError", "InvalidBackend", "not installed")
EXTRAS = {
    "openvino": "openvino",
    "onnxruntime": "onnxruntime",
    "tvm": "tvm",
    "iree": "iree",
    "inductor-halide": "halide",
    "torchax": "torchax",
    "torchax-tpu": "torchax",
}


class PreflightFailed(Exception):
    """This machine cannot compile for a configuration that a command needs; the message names the missing piece."""


def requested_devices(text: str) -> tuple[str, ...]:
    """Return the available devices of a comma-separated list, or raise ValueError that names the problem."""
    requested = tuple(dict.fromkeys(d.strip() for d in text.split(",") if d.strip()))
    unknown = [d for d in requested if d not in DEVICES]
    if unknown:
        raise ValueError(f"unknown devices: {', '.join(unknown)}; known: {', '.join(DEVICES)}")
    if not requested:
        raise ValueError(f"--devices names no device; known: {', '.join(DEVICES)}")
    available = tuple(d for d in requested if DEVICES[d]())
    if not available:
        raise ValueError(f"none of the requested devices is available: {'; '.join(map(unavailable, requested))}")
    return available


def unavailable(device: str) -> str:
    """Return a device that this machine lacks, with what a TPU needs."""
    if device != "tpu":
        return device
    return (
        f"tpu: neither JAX nor TorchTPU sees a TPU ({tpu_problem()}); a machine with a TPU needs "
        "pip install 'torchparity[torchax]' or 'torchparity[torchtpu]'"
    )


@functools.cache
def tpu_problem(timeout: float = 300.0) -> str | None:
    """Return why neither JAX nor TorchTPU sees a TPU on this machine, or None where one of them opens it."""
    environment = dict(os.environ, ALLOW_MULTIPLE_LIBTPU_LOAD="1", JAX_PLATFORMS=jax_platforms("tpu"))
    problems = []
    for library, script in TPU_CHECKS.items():
        try:
            process = subprocess.run(
                [sys.executable, "-c", script], env=environment, capture_output=True, text=True, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            problems.append(f"{library}: no answer within {timeout:.0f} s")
            continue
        if process.returncode == 0:
            return None
        lines = [line.strip() for line in process.stderr.splitlines() if line.strip()]
        problems.append(f"{library}: {lines[-1] if lines else 'no message'}")
    return "; ".join(problems)


def toolchain(name: str) -> str | None:
    """Return the configuration whose trivial compile shows whether this machine compiles for name, or None."""
    config = config_on(name, "cpu")
    if config.backend in NO_COMPILER:
        return None
    if config.backend != "inductor":
        return name
    own = any(key in OWN_TOOLCHAIN for key, _ in config.options) or "max-autotune" in (config.mode or "")
    return name if own else GENERATED


def pair(device: str, name: str) -> str:
    """Return the key of a device and a configuration, as the preflight records it."""
    return f"{device}:{name}"


def required_pairs(devices: tuple[str, ...], names: tuple[str, ...]) -> list[str]:
    """Return the device:config pairs to compile for configurations on the devices where each applies."""
    found = [
        pair(device, toolchain(config.name))
        for name in names
        for device in devices
        for config in resolve_configs([name], device)
        if toolchain(config.name)
    ]
    return list(dict.fromkeys(found))


def optional_pairs(devices: tuple[str, ...]) -> list[str]:
    """Return the device:config pairs of the configurations that the generators sample after a passed preflight."""
    return [pair(device, name) for name, on in OPTIONAL.items() for device in devices if device in on]


def sampled(device: str, name: str) -> bool:
    """Return whether a generator may pick a configuration on a device, which the preflight of the run did not drop."""
    return pair(device, name) not in os.environ.get(UNAVAILABLE_VARIABLE, "").split(",")


def environment_key(build: dict) -> dict:
    """Return what a cached preflight depends on: the PyTorch build and the variables that find the compilers."""
    return {"build": build, "environment": {name: os.environ.get(name) for name in KEY_VARIABLES}}


def missing_piece(name: str, error: str) -> str:
    """Return what this machine lacks, by the error of a trivial compile under a configuration."""
    for marker, piece in MISSING_PIECES:
        if marker in error:
            return piece
    if any(marker in error for marker in PACKAGE_ERRORS):
        extra = EXTRAS.get(name)
        return f"the package of {name}" + (f": pip install 'torchparity[{extra}]'" if extra else "")
    last = next((line.strip() for line in reversed(error.splitlines()) if line.strip()), "no message")
    return f"a working {name}, which failed with: {last[:300]}"


def problem_line(key: str, error: str) -> str:
    """Return one line on a failed device:config pair that names the missing piece."""
    device, name = key.split(":", 1)
    return f"{name} cannot compile on {device}; this machine lacks {missing_piece(name, error)}"


def failed_pairs(keys: list[str], timeout: float = 900.0) -> dict[str, str]:
    """Compile a trivial program for each device:config pair in a child process; return the error of each failure."""
    on_tpu = [key for key in keys if key.startswith("tpu:")]
    if 0 < len(on_tpu) < len(keys):
        # Without a TPU, a process that asks JAX for one fails for every platform.
        return failed_pairs([key for key in keys if key not in on_tpu], timeout) | failed_pairs(on_tpu, timeout)
    if not keys:
        return {}
    with tempfile.TemporaryDirectory(prefix="torchparity-preflight-") as folder:
        out = Path(folder) / "results.jsonl"
        environment = child_environment(device="tpu" if on_tpu else "cpu")
        environment["TORCHINDUCTOR_CACHE_DIR"] = str(Path(folder) / "inductor-cache")
        command = [sys.executable, "-m", "torchparity.preflight", str(out), *keys]
        try:
            with child_group(
                command, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
            ) as process:
                _, stderr = process.communicate(timeout=timeout)
            ended = f"the check process ended with exit code {process.returncode}: {stderr[-2000:]}"
        except subprocess.TimeoutExpired:
            ended = f"no result within {timeout:.0f} s"
        lines = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    errors = {line["pair"]: line["error"] for line in lines}
    # A pair without a line was cut short by a crash or a timeout of the child.
    return {key: errors.get(key, ended) for key in keys if errors.get(key, ended) is not None}


def compile_error(key: str) -> str | None:
    """Compile and run the trivial program under a device:config pair; return the text of its error or None."""
    device, name = key.split(":", 1)
    (config,) = resolve_configs([name], device)
    torch._dynamo.reset()
    namespace: dict = {}
    # A function from a file of an installed package could be skipped by Dynamo, which would compile nothing.
    exec(compile(TRIVIAL, "<torchparity preflight>", "exec"), namespace)
    try:
        x = torch.randn(16, 16, device=tensor_device(device, [name]))
        with torch.set_grad_enabled(not config.inference), config.run_context():
            config.compile(namespace["trivial"])(x)
    except Exception as exc:
        return error_text(exc)
    return None


def error_text(exc: BaseException) -> str:
    """Return the messages of an exception and of its causes, with the output of a failed compiler command."""
    parts = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}")
        output = getattr(current, "stderr", None) or getattr(current, "output", None)
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        if isinstance(output, str):
            parts.append(output)
        current = getattr(current, "inner_exception", None) or current.__cause__ or current.__context__
    return "\n".join(parts)[-20000:]


def main(argv: list[str]) -> int:
    """Compile the trivial program for each device:config pair and append one result line per pair to a file."""
    out, *keys = argv
    end_with_parent()
    os.environ["TMPDIR"] = str(Path(out).parent)
    with Path(out).open("a") as results:
        for key in keys:
            results.write(json.dumps({"pair": key, "error": compile_error(key)}) + "\n")
            results.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
