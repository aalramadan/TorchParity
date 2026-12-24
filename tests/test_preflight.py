import importlib.util
import os
import tomllib
from pathlib import Path

import pytest

from torchparity import preflight
from torchparity.preflight import (
    failed_pairs,
    missing_piece,
    problem_line,
    requested_devices,
    required_pairs,
    sampled,
    toolchain,
)

COMPILER_PACKAGES = {"openvino": "openvino", "onnxruntime": "onnxruntime", "tvm": "tvm", "iree": "iree"}
HIDDEN_PACKAGE = 'raise ImportError("hidden for a test")\n'
BROKEN_TORCHAX = "raise AttributeError(\"The underlying op of 'aten.prod' has no overload name 'dim_Dimname'\")\n"
PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"
needs_torchax = pytest.mark.skipif(
    importlib.util.find_spec("torchax") is None or importlib.util.find_spec("libtpu") is None,
    reason="the torchax extra with libtpu is not installed",
)


def installed_entry_points(folder: Path) -> Path:
    """Write the metadata of torchparity with the entry points of pyproject.toml, as an install of the package does."""
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    info = folder / f"torchparity-{project['version']}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: torchparity\nVersion: {project['version']}\n")
    groups = project["entry-points"].items()
    (info / "entry_points.txt").write_text(
        "".join(f"[{group}]\n" + "".join(f"{k} = {v}\n" for k, v in names.items()) for group, names in groups)
    )
    return folder


def child_path(monkeypatch, *folders: Path) -> None:
    paths = [str(f) for f in folders] + [os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in paths if p))


def test_toolchain_checks_inductor_once_and_each_compiler_of_its_own():
    assert toolchain("eager") is None and toolchain("aot_eager") is None
    assert toolchain("inductor-dynamic") == "inductor" and toolchain("inductor-freezing") == "inductor"
    assert toolchain("inductor-cpp-wrapper") == "inductor-cpp-wrapper"
    assert toolchain("inductor-max-autotune") == "inductor-max-autotune"
    assert toolchain("inductor-halide") == "inductor-halide" and toolchain("openvino") == "openvino"
    assert toolchain("torchax") == "torchax" and toolchain("torchax-tpu") == "torchax-tpu"


def test_required_pairs_keep_each_configuration_on_the_devices_where_it_applies():
    assert required_pairs(("cpu", "cuda"), ("openvino", "aot_eager", "inductor", "inductor-dynamic")) == [
        "cpu:openvino",
        "cpu:inductor",
        "cuda:inductor",
    ]


def test_required_pairs_check_torchax_for_every_configuration_on_a_tpu():
    assert required_pairs(("cpu", "tpu"), ("inductor", "openvino")) == ["cpu:inductor", "tpu:torchax", "cpu:openvino"]


@pytest.mark.parametrize(
    ("name", "error", "piece"),
    [
        (
            "inductor",
            "CppCompileError: C++ compile error\nfatal error: Python.h: No such file or directory",
            "Python.h",
        ),
        ("inductor-cpp-wrapper", "OSError: CUDA_HOME environment variable is not set", "CUDA_HOME"),
        ("openvino", "ModuleNotFoundError: No module named 'openvino'", "pip install 'torchparity[openvino]'"),
        ("inductor-halide", "RuntimeError: halide python bindings not installed", "torchparity[halide]"),
        ("inductor", "RuntimeError: something else\n", "failed with: RuntimeError: something else"),
        ("torchax", "ModuleNotFoundError: No module named 'jax'", "pip install 'torchparity[torchax]'"),
        ("torchax", "InvalidBackend: Invalid backend: 'torchparity_torchax'", "pip install 'torchparity[torchax]'"),
        (
            "torchax",
            "ImportError: torchax failed at import: AttributeError: The underlying op of 'aten.prod' has no overload",
            "pip install --upgrade --pre torchax",
        ),
        ("torchax-tpu", "RuntimeError: JAX TPU support not installed; cannot generate TPU topology", "jax[tpu]"),
        (
            "inductor-halide",
            "RuntimeError: Can't find libautoschedule_adams2019.so, set env HALIDE_LIB to the directory containing it",
            "folder lib64 of the installed halide package",
        ),
    ],
)
def test_missing_piece_names_what_the_machine_lacks(name, error, piece):
    assert piece in missing_piece(name, error)


def test_problem_line_names_the_configuration_and_the_device():
    line = problem_line("cuda:inductor-cpp-wrapper", "CUDA_HOME environment variable is not set")
    assert line.startswith("inductor-cpp-wrapper cannot compile on cuda; this machine lacks CUDA_HOME")


def test_failed_pairs_name_a_hidden_package_and_pass_a_configuration_that_needs_none(tmp_path, monkeypatch):
    (tmp_path / "openvino").mkdir()
    (tmp_path / "openvino" / "__init__.py").write_text(HIDDEN_PACKAGE)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in (str(tmp_path), os.environ.get("PYTHONPATH")) if p))
    failures = failed_pairs(["cpu:aot_eager", "cpu:openvino"])
    assert list(failures) == ["cpu:openvino"]
    assert "the package of openvino" in problem_line("cpu:openvino", failures["cpu:openvino"])


def test_every_installed_compiler_translates_the_trivial_program():
    keys = [f"cpu:{name}" for name, package in COMPILER_PACKAGES.items() if importlib.util.find_spec(package)]
    assert failed_pairs(keys) == {}


def test_sampled_leaves_out_only_the_pairs_that_the_preflight_of_the_run_named(monkeypatch):
    monkeypatch.setenv(preflight.UNAVAILABLE_VARIABLE, "cuda:inductor-cpp-wrapper")
    assert not sampled("cuda", "inductor-cpp-wrapper")
    assert sampled("cpu", "inductor-cpp-wrapper") and sampled("cuda", "inductor-max-autotune")


@needs_torchax
def test_failed_pairs_name_the_fix_of_a_torchax_that_fails_at_import(tmp_path, monkeypatch):
    (tmp_path / "torchax").mkdir()
    (tmp_path / "torchax" / "__init__.py").write_text(BROKEN_TORCHAX)
    child_path(monkeypatch, installed_entry_points(tmp_path / "installed"), tmp_path)
    failures = failed_pairs(["cpu:torchax"])
    line = problem_line("cpu:torchax", failures["cpu:torchax"])
    assert "a torchax that imports with this PyTorch" in line and "pip install --upgrade --pre torchax" in line


def test_failed_pairs_name_the_extra_of_a_missing_torchax(tmp_path, monkeypatch):
    (tmp_path / "torchax").mkdir()
    (tmp_path / "torchax" / "__init__.py").write_text(HIDDEN_PACKAGE)
    child_path(monkeypatch, installed_entry_points(tmp_path / "installed"), tmp_path)
    failures = failed_pairs(["cpu:torchax"])
    assert "pip install 'torchparity[torchax]'" in problem_line("cpu:torchax", failures["cpu:torchax"])


def test_failed_pairs_name_the_extra_of_a_missing_torchtpu(monkeypatch):
    # Without the import of TorchTPU, PyTorch knows no device tpu, as on a machine without the package.
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    assert preflight.required_pairs(("tpu",), ("torchtpu",)) == ["tpu:torchtpu"]
    failures = failed_pairs(["tpu:torchtpu"])
    assert "pip install 'torchparity[torchtpu]'" in problem_line("tpu:torchtpu", failures["tpu:torchtpu"])


@needs_torchax
def test_failed_pairs_pass_torchax_on_the_cpu_and_send_a_tpu_check_to_the_tpu(tmp_path, monkeypatch):
    child_path(monkeypatch, installed_entry_points(tmp_path))
    failures = failed_pairs(["cpu:torchax", "cpu:torchax-tpu", "tpu:torchax"])
    if "tpu:torchax" not in failures:
        pytest.skip("JAX sees a TPU")
    assert list(failures) == ["tpu:torchax"]
    assert "Unable to initialize backend 'tpu'" in failures["tpu:torchax"]


@pytest.fixture
def hidden_jax(tmp_path, monkeypatch):
    """Hide JAX from the child processes and return the folder that they search first."""
    (tmp_path / "jax").mkdir()
    (tmp_path / "jax" / "__init__.py").write_text(HIDDEN_PACKAGE)
    (tmp_path / "torch_tpu").mkdir()
    child_path(monkeypatch, tmp_path)
    preflight.tpu_problem.cache_clear()
    yield tmp_path
    preflight.tpu_problem.cache_clear()


def test_a_tpu_that_neither_jax_nor_torchtpu_sees_is_unavailable(hidden_jax):
    (hidden_jax / "torch_tpu" / "__init__.py").write_text("")
    assert not preflight.DEVICES["tpu"]()
    assert preflight.tpu_problem() == "JAX: ImportError: hidden for a test; TorchTPU: no TPU found"


def test_a_tpu_that_torchtpu_alone_sees_is_available(hidden_jax):
    (hidden_jax / "torch_tpu" / "__init__.py").write_text(
        "import torch\ntorch.tpu = torch.cuda\ntorch.ones = lambda size, device: torch.zeros(size)\n"
    )
    assert preflight.DEVICES["tpu"]()


def test_requested_devices_name_what_a_missing_tpu_needs(monkeypatch):
    monkeypatch.setattr(preflight, "tpu_problem", lambda: "JAX: RuntimeError: Backend 'tpu' failed to initialize")
    with pytest.raises(ValueError, match="none of the requested devices is available: tpu") as raised:
        requested_devices("tpu")
    assert "sees a TPU (JAX: RuntimeError: Backend 'tpu' failed to initialize)" in str(raised.value)
    assert "pip install 'torchparity[torchax]' or 'torchparity[torchtpu]'" in str(raised.value)
    assert requested_devices("cpu,tpu") == ("cpu",)
