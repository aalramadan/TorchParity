import warnings

import pytest
import torch
import torch._inductor.config

from torchparity.inductor_options import OPTIONS_CONFIG, draw_options, options_name
from torchparity.worker import (
    FIRST_JOB_ALLOWANCE_MB,
    MAX_RESIDENT_MB,
    _call_broke_the_process,
    _cuda_failed,
    _environment_failure,
    memory_limit,
    restore_torch_settings,
    run_job,
    torch_settings,
)
from torchparity.worker_pool import WorkerPool

CUDA_FAILURE = """import torch

def fn(x):
    return x + 1

def inputs(T):
    return T.randn(3)

def scenario(f, T):
    if hasattr(f, "_torchdynamo_orig_callable"):
        raise RuntimeError("CUDA error: device-side assert triggered")
    return [T.snap(f(T.randn(3)))]
"""


def test_worker_restarts_after_a_cuda_error_of_a_compiled_run(tmp_path):
    pool = WorkerPool(1, tmp_path, timeout=120)
    results = []
    try:
        pool.run(iter([{"id": 0, "source": CUDA_FAILURE, "device": "cpu", "configs": ["eager"]}]), results.append)
    finally:
        pool.close()
    verdict = results[0]["verdict"]
    assert verdict["status"] == "error"
    assert "CUDA error" in verdict["findings"][0]["error"]
    assert results[0]["recycle"] is True


def test_worker_restarts_only_after_errors_that_leave_cuda_unusable():
    def verdict(error):
        return {"eager_error": None, "findings": [{"config": "inductor", "kind": "error", "error": error}]}

    assert _cuda_failed(verdict("RuntimeError: CUDA error: device-side assert triggered"))
    assert _cuda_failed(verdict("AcceleratorError: an illegal memory access was encountered"))
    assert not _cuda_failed(verdict("NotImplementedError: Could not run 'aten::foo' from the 'CUDA' backend"))


def test_a_missing_toolchain_in_a_compile_error_counts_as_a_failure_of_the_machine():
    def verdict(error):
        return {"eager_error": None, "findings": [{"config": "inductor-cpp-wrapper", "kind": "error", "error": error}]}

    assert _environment_failure(verdict("OSError: CUDA_HOME environment variable is not set. Please set it"))
    assert _environment_failure(verdict("CppCompileError: fatal error: Python.h: No such file or directory"))
    assert not _environment_failure(verdict("InductorError: LoweringException: AssertionError"))


@pytest.mark.parametrize(
    "error",
    [
        "RuntimeError: Unable to initialize backend 'tpu': UNKNOWN: The TPU is already in use by process with pid 7.",
        "RuntimeError: failed to retrieve the PjRt client: the XLA compiler failed with: no TPU",
    ],
)
def test_a_tpu_that_a_check_cannot_open_counts_as_a_failure_of_the_machine(error):
    finding = {"config": "torchax", "kind": "error", "error": error}
    assert _environment_failure({"eager_error": None, "findings": [finding]})


def test_worker_restarts_after_a_failed_call_of_iree_but_not_after_a_failed_compile():
    def verdict(config, error):
        return {"eager_error": None, "findings": [{"config": config, "kind": "error", "error": error}]}

    failed_call = "IndexError: Error invoking function: c/runtime/src/iree/hal/buffer_view.c:47: OUT_OF_RANGE"
    assert _call_broke_the_process(verdict("iree", failed_call))
    assert not _call_broke_the_process(verdict("iree", "BackendCompilerFailed: RuntimeError: JIT compilation failed"))
    assert not _call_broke_the_process(verdict("inductor", failed_call))
    assert not _call_broke_the_process({"eager_error": None, "findings": [{"config": "iree", "kind": "mismatch"}]})


def test_the_memory_limit_of_a_worker_leaves_out_what_its_first_job_set_up_up_to_a_bound():
    # Resident memory of a worker after the import and after its first check, measured on the CPU and on CUDA.
    assert memory_limit(717, 822) == MAX_RESIDENT_MB + 105
    assert memory_limit(716, 1266) == MAX_RESIDENT_MB + 550
    assert memory_limit(716, 9000) == MAX_RESIDENT_MB + FIRST_JOB_ALLOWANCE_MB
    assert memory_limit(900, 800) == MAX_RESIDENT_MB


def test_restoring_the_settings_sets_back_only_what_a_program_changed_without_warnings():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        saved = torch_settings()
        before = torch._inductor.config.max_autotune
        torch._inductor.config.max_autotune = not before
        restore_torch_settings(saved)
    assert torch._inductor.config.max_autotune == before
    assert torch_settings() == saved
    assert [str(w.message) for w in caught] == []


@pytest.mark.parametrize(
    "error",
    [
        "InternalTorchDynamoError: MemoryError: std::bad_alloc (at guards.py:6281)",
        "BackendCompilerFailed: RuntimeError: Resource temporarily unavailable (at graph.py:1113)",
    ],
)
def test_a_lack_of_memory_or_threads_in_the_compiler_counts_as_a_failure_of_the_machine(error):
    verdict = {"status": "error", "findings": [{"config": "eager", "kind": "error", "error": error}]}
    assert _environment_failure(verdict) == error


def test_a_job_draws_the_options_of_its_seed_and_names_them_in_its_verdict(tmp_path):
    source = "import torch\n\ndef fn(x):\n    return (x + 1,)\n\ndef inputs(T):\n    return (T.randn(3),)\n"
    job = {"id": 0, "source": source, "device": "cpu", "configs": [OPTIONS_CONFIG]}
    for seed in (3, None):
        verdict = run_job({**job, "seed": seed}, tmp_path / "current.py")["verdict"]
        name = options_name(draw_options(source if seed is None else seed))
        assert verdict["status"] == "ok" and list(verdict["compiled"]) == [name]
        assert (tmp_path / "stage.txt").read_text() == name
