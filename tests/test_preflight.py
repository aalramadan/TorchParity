import os

import pytest

from torchparity import preflight
from torchparity.preflight import failed_pairs, missing_piece, problem_line, required_pairs, sampled, toolchain

HIDDEN_PACKAGE = 'raise ImportError("hidden for a test")\n'


def test_toolchain_checks_inductor_once_and_each_compiler_of_its_own():
    assert toolchain("eager") is None and toolchain("aot_eager") is None
    assert toolchain("inductor-dynamic") == "inductor" and toolchain("inductor-freezing") == "inductor"
    assert toolchain("inductor-cpp-wrapper") == "inductor-cpp-wrapper"
    assert toolchain("inductor-max-autotune") == "inductor-max-autotune"
    assert toolchain("inductor-halide") == "inductor-halide" and toolchain("openvino") == "openvino"


def test_required_pairs_keep_each_configuration_on_the_devices_where_it_applies():
    assert required_pairs(("cpu", "cuda"), ("openvino", "aot_eager", "inductor", "inductor-dynamic")) == [
        "cpu:openvino",
        "cpu:inductor",
        "cuda:inductor",
    ]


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


def test_sampled_leaves_out_only_the_pairs_that_the_preflight_of_the_run_named(monkeypatch):
    monkeypatch.setenv(preflight.UNAVAILABLE_VARIABLE, "cuda:inductor-cpp-wrapper")
    assert not sampled("cuda", "inductor-cpp-wrapper")
    assert sampled("cpu", "inductor-cpp-wrapper") and sampled("cuda", "inductor-max-autotune")
