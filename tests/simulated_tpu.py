import os
from pathlib import Path

# Python runs sitecustomize.py at the start of every process that finds it on its path.
SITECUSTOMIZE = """import fcntl
import importlib.abc
import importlib.util
import os
import sys

platforms = os.environ.get("JAX_PLATFORMS", "tpu,cpu")
os.environ["JAX_PLATFORMS"] = "cpu"
held = []


def open_chip():
    if held:
        return
    chip = open({lock!r}, "a")
    try:
        fcntl.flock(chip, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise RuntimeError(
            "Unable to initialize backend 'tpu': UNKNOWN: TPU initialization failed: "
            "The TPU is already in use by process with pid 1."
        ) from None
    held.append(chip)


class SimulatedTpu(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "jax":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec("jax")
        run_module = spec.loader.exec_module

        def exec_module(module):
            run_module(module)
            devices = module.devices
            if "tpu" in platforms:
                open_chip()
            module.devices = lambda name=None: devices("cpu" if name == "tpu" and held else name)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, SimulatedTpu())
"""


def simulate_tpu(folder: Path, monkeypatch) -> None:
    """Give the processes started from now on a TPU that one of them can open at a time and the JAX CPU computes for."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sitecustomize.py").write_text(SITECUSTOMIZE.replace("{lock!r}", repr(str(folder / "chip.lock"))))
    paths = [str(folder), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in paths if p))
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
