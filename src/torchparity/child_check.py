import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import torch
import torch._inductor.runtime.cache_dir_utils as inductor_cache

from torchparity.check_program import check_program, default_scenario, run_program, seed_everything
from torchparity.compile_configs import CONFIGS, Config, find_config, resolve_configs
from torchparity.device_access import jax_platforms
from torchparity.process_groups import child_group, end_with_parent, raise_if_stopped
from torchparity.program_loader import Program, build_target, load_module, unload_module
from torchparity.run_folder import running_build, same_build
from torchparity.tensor_inputs import TensorFactory, tensor_device

PACKAGE = str(Path(__file__).resolve().parents[1])
FRAME = re.compile(r'^\s+File "(?P<file>[^"]+)", line (?P<line>\d+) in (?P<function>\S+)')


CHECK_MODULE = "torchparity.child_check"
KILLED = "killed"
KILL_CODES = (-9, 137)


def child_environment(python_path: str = "", device: str = "cpu") -> dict:
    """Return the environment of a child that imports the PyTorch on python_path and checks programs on a device."""
    paths = [p for p in (python_path, os.environ.get("PYTHONPATH", ""), PACKAGE) if p]
    # Set iteration order depends on the hash seed; workers fix it at 0 and a finding repeats only with the same.
    environment = {"PYTHONHASHSEED": "0", **os.environ}
    return dict(
        environment,
        PYTHONPATH=os.pathsep.join(paths),
        PYTHONFAULTHANDLER="1",
        JAX_PLATFORMS=jax_platforms(device),
    )


def check_in_child(
    items: list[dict], python_path: str = "", timeout: float = 600.0, module: str = CHECK_MODULE
) -> tuple[dict, list[dict]]:
    """Check each program under its configuration in child processes; return the build and one result per item.

    An item holds source, device, config, and optionally invalid_inputs. A result holds the verdict, the
    innermost exception of a compile error, or the signal and the stack of a child that died. Another module
    whose main answers the items in the same way can take the place of the check.
    """
    results: list[dict] = []
    build: dict = {}
    retried = False
    while True:
        lines, ended = _run_child(items[len(results) :], python_path, timeout, module)
        if lines:
            build = build or lines[0]
            results += lines[1:]
        # A child that dies after its last answer, at exit or by timeout, leaves no item unchecked.
        if ended is None or len(results) >= len(items):
            return build, results
        if not lines:
            # The child died before it imported torch; every remaining item would end the same way.
            return build or {"error": ended["detail"]}, results + [ended] * (len(items) - len(results))
        if ended["status"] == KILLED and not retried:
            retried = True
            continue
        retried = False
        results.append(ended)
        if len(results) >= len(items):
            return build, results


def build_of(python_path: str = "", timeout: float = 300.0) -> dict:
    """Return the version, git commit, and folder of the PyTorch that a child process imports from python_path."""
    return check_in_child([], python_path, timeout)[0]


def resolve_builds(items: list[str]) -> dict[str, dict]:
    """Return the build of each NAME=PATHS item, refusing a path that is missing or holds the running PyTorch."""
    builds = {}
    here = running_build()
    for item in items:
        if "=" not in item:
            raise ValueError(f"--build takes NAME=PATHS, not {item}")
        name, paths = item.split("=", 1)
        missing = [p for p in paths.split(os.pathsep) if not Path(p).exists()]
        if missing:
            raise ValueError(f"--build {name}: no such folder: {', '.join(missing)}")
        build = build_of(paths)
        if "error" in build:
            raise ValueError(f"--build {name}: PyTorch does not import from {paths}: {build['error']}")
        if same_build(build, here):
            raise ValueError(
                f"--build {name}: {paths} gives the PyTorch that this command runs ({here['torch']} in "
                f"{here['path']}); name the folder that holds the other build"
            )
        builds[name] = {"paths": paths, **build}
    return builds


def _run_child(items: list[dict], python_path: str, timeout: float, module: str) -> tuple[list[dict], dict | None]:
    folder = Path(tempfile.mkdtemp(prefix="torchparity-child-"))
    jobs, out, err = folder / "jobs.json", folder / "results.jsonl", folder / "stderr.txt"
    jobs.write_text(json.dumps(items))
    command = [sys.executable, "-X", "faulthandler", "-m", module, str(jobs), str(out)]
    environment = child_environment(python_path, "tpu" if any(i["device"] == "tpu" for i in items) else "cpu")
    try:
        with (
            err.open("w") as stderr,
            child_group(command, env=environment, stdout=subprocess.DEVNULL, stderr=stderr) as process,
        ):
            timed_out = _wait(process, out, timeout)
        lines = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
        if timed_out:
            return lines, {"status": "timeout", "detail": f"no result within {timeout:.0f} s"}
        if process.returncode == 0:
            return lines, None
        return lines, died(process.returncode, err.read_text(errors="replace"))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _wait(process: subprocess.Popen, out: Path, timeout: float) -> bool:
    done = 0
    deadline = time.time() + timeout
    while True:
        raise_if_stopped()
        try:
            process.wait(timeout=1.0)
            return False
        except subprocess.TimeoutExpired:
            pass
        count = out.read_text().count("\n") if out.exists() else 0
        if count > done:
            done, deadline = count, time.time() + timeout
        elif time.time() > deadline:
            return True


def died(code: int, stderr: str) -> dict:
    """Return the result of a child process that ended with a signal or an error before its last result."""
    name = signal.Signals(-code).name if code < 0 and -code in {s.value for s in signal.Signals} else ""
    last = next((line for line in reversed(stderr.splitlines()) if line.strip()), "")
    if code in KILL_CODES:
        # The kernel kills with SIGKILL when memory runs out; the program did not crash.
        return {"status": KILLED, "exit": code, "signal": name, "frames": [], "detail": "killed, likely out of memory"}
    return {
        "status": "crash",
        "exit": code,
        "signal": name,
        "frames": fault_frames(stderr),
        "detail": f"the process died with {name}" if name else f"the process ended with exit code {code}: {last}",
    }


def fault_frames(stderr: str) -> list[str]:
    """Return the frames of the crashing thread that the fault handler printed, innermost first, as file:function."""
    frames = []
    inside = False
    for line in stderr.splitlines():
        if line.startswith(("Current thread", "Thread 0x")) and "most recent call first" in line:
            if frames:
                break
            inside = line.startswith("Current thread")
            continue
        found = FRAME.match(line)
        if inside and found:
            frames.append(f"{Path(found['file']).name}:{found['function']}")
        elif inside and frames and not line.strip():
            break
    return frames


def innermost_exception(exc: BaseException) -> dict:
    """Return the type, first message line, and raising frame of the innermost exception of a chain."""
    seen = {id(exc)}
    while True:
        # Dynamo raises its wrappers "from None"; their cause often sits only in __context__.
        inner = getattr(exc, "inner_exception", None) or exc.__cause__ or exc.__context__
        if not isinstance(inner, BaseException) or id(inner) in seen:
            break
        seen.add(id(inner))
        exc = inner
    lines = [line for line in str(exc).strip().splitlines() if line.strip()]
    frames = traceback.extract_tb(exc.__traceback__)
    where = f"{Path(frames[-1].filename).name}:{frames[-1].name}" if frames else ""
    return {"type": type(exc).__name__, "message": lines[0][:300] if lines else "", "where": where}


def compiled_exception(program: Program, device: str, config: Config) -> dict | None:
    """Run a program compiled under a configuration and return its innermost exception, or None when it ran."""
    torch._dynamo.reset()
    device = tensor_device(device, [config.name])
    module = load_module(program, device)
    try:
        with torch.set_grad_enabled(not config.inference), config.run_context():
            seed_everything(0)
            f = config.compile(build_target(module))
            T = TensorFactory(device)
            if hasattr(module, "scenario"):
                module.scenario(f, T)
            else:
                default_scenario(module, f, T)
    except Exception as exc:
        return innermost_exception(exc)
    finally:
        unload_module(module)
    return None


def item_configs(item: dict) -> list[Config]:
    """Return the configuration of an item, given by name or by its fields, if it applies to the device."""
    named = item["config"]
    if isinstance(named, dict):
        config = Config(**{**named, "options": tuple(tuple(o) for o in named.get("options", ()))})
        named_backend = config.backend if isinstance(config.backend, str) else ""
        return resolve_configs([named_backend], item["device"]) and [config] if named_backend in CONFIGS else [config]
    return resolve_configs([named], item["device"]) if find_config(named) else []


def config_fields(config: Config) -> dict:
    """Return the fields of a configuration as an item of check_in_child accepts them."""
    return {
        "name": config.name,
        "backend": config.backend,
        "mode": config.mode,
        "dynamic": config.dynamic,
        "options": [list(o) for o in config.options],
        "inference": config.inference,
        "fullgraph": config.fullgraph,
        "compiled_autograd": config.compiled_autograd,
    }


def check_item(item: dict) -> dict:
    """Check one program under one configuration, with the innermost exception of a compile error.

    A configuration of None runs the program once without compilation.
    """
    if item["config"] is None:
        plain = run_program(Program(item["source"], "program"), item["device"])
        return {"status": "ok" if plain.leaves is not None else "invalid", "detail": plain.error or ""}
    configs = item_configs(item)
    if not configs:
        return {"status": "skipped", "detail": f"{item['config']} does not apply to {item['device']}"}
    program = Program(item["source"], "program")
    verdict = check_program(program, item["device"], configs, invalid_inputs=item.get("invalid_inputs", False))
    result = {"status": verdict.status, "verdict": verdict.to_dict()}
    if any(f.get("kind") == "error" for f in verdict.findings):
        result["cause"] = compiled_exception(program, item["device"], configs[0])
    return result


def main(argv: list[str], answer: Callable[[dict], dict] = check_item) -> int:
    """Check the jobs of a JSON file, or answer them otherwise, and append one result line per job to a file."""
    end_with_parent()
    items = json.loads(Path(argv[0]).read_text())
    # The parent removes the folder of the jobs, also after a crash; Inductor keeps its usual cache.
    inductor_cache.cache_dir()
    tempfile.tempdir = os.environ["TMPDIR"] = str(Path(argv[0]).resolve().parent)
    with Path(argv[1]).open("a") as out:
        out.write(json.dumps(running_build()) + "\n")
        out.flush()
        for item in items:
            out.write(json.dumps(answer(item)) + "\n")
            out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
