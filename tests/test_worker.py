from torchparity.worker import _call_broke_the_process, _cuda_failed, _environment_failure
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


def test_worker_restarts_after_a_failed_call_of_iree_but_not_after_a_failed_compile():
    def verdict(config, error):
        return {"eager_error": None, "findings": [{"config": config, "kind": "error", "error": error}]}

    failed_call = "IndexError: Error invoking function: c/runtime/src/iree/hal/buffer_view.c:47: OUT_OF_RANGE"
    assert _call_broke_the_process(verdict("iree", failed_call))
    assert not _call_broke_the_process(verdict("iree", "BackendCompilerFailed: RuntimeError: JIT compilation failed"))
    assert not _call_broke_the_process(verdict("inductor", failed_call))
    assert not _call_broke_the_process({"eager_error": None, "findings": [{"config": "iree", "kind": "mismatch"}]})
