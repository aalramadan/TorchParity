from torchparity.worker import _cuda_failed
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
