import pytest
import torch

from torchparity.onnxruntime_backend import onnxruntime_backend


def test_complex_outputs_come_back_as_complex_tensors():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")

    def fn(a, z):
        return torch.complex(a, 2 * a), z * 2, a.sum()

    a = torch.randn(2, 2)
    z = torch.randn(3, dtype=torch.complex64)
    found = torch.compile(fn, backend=onnxruntime_backend, dynamic=False)(a, z)
    for got, want in zip(found, fn(a, z), strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape
        torch.testing.assert_close(got, want)
