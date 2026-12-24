import atexit
import itertools
import shutil
import sys
import tempfile
import types
from dataclasses import dataclass, field
from pathlib import Path

_counter = itertools.count()
_folder: Path | None = None


@dataclass
class Program:
    """The source of a test program with its name and the facts of its origin."""

    source: str
    name: str = "program"
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> "Program":
        """Read a program from a Python file."""
        path = Path(path)
        return cls(path.read_text(), path.stem)


def _program_folder() -> Path:
    global _folder
    if _folder is None:
        _folder = Path(tempfile.mkdtemp(prefix="torchparity-"))
        atexit.register(shutil.rmtree, _folder, ignore_errors=True)
    return _folder


def load_module(program: Program, device: str | None = None) -> types.ModuleType:
    """Execute the program source as a fresh module, registered in sys.modules.

    With a device, the run is on that one, also where the program names another in its constant DEVICE.
    """
    name = f"torchparity_program_{next(_counter)}"
    path = _program_folder() / f"{name}.py"
    path.write_text(program.source)
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    try:
        exec(compile(program.source, str(path), "exec"), module.__dict__)
    except BaseException:
        unload_module(module)
        raise
    if device is not None and isinstance(getattr(module, "DEVICE", None), str):
        module.DEVICE = device
    return module


def unload_module(module: types.ModuleType) -> None:
    """Remove a program module from sys.modules and delete its file."""
    sys.modules.pop(module.__name__, None)
    Path(module.__file__ or "").unlink(missing_ok=True)


def build_target(module: types.ModuleType):
    """Return the callable that a program compiles: build(), fn, or Model()."""
    if hasattr(module, "build"):
        return module.build()
    if hasattr(module, "fn"):
        return module.fn
    if hasattr(module, "Model"):
        return module.Model()
    raise AttributeError("a program defines build(), fn, or Model")
