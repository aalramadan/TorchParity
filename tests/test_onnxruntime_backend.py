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


def test_an_output_that_views_another_output_shares_its_storage():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")

    def fn(a):
        v0 = torch.outer(a, a)
        return v0.t().unbind(0)[0], v0, v0 + 1

    a = torch.randn(4)
    with torch.no_grad():
        found = torch.compile(fn, backend=onnxruntime_backend, dynamic=False)(a)
    storages = [out.untyped_storage().data_ptr() for out in found]
    assert storages[0] == storages[1] != storages[2]
    for got, want in zip(found, fn(a), strict=True):
        assert got.stride() == want.stride()
        torch.testing.assert_close(got, want)


def test_an_update_that_dynamo_writes_as_a_prim_of_inductor_reaches_onnx():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")

    def fn(p, step):
        p.addcdiv_(step, step.abs() + 1, value=-0.5)
        p.addcmul_(step, step, value=0.25)
        return p

    p, step = torch.randn(4), torch.randn(4)
    found = torch.compile(fn, backend=onnxruntime_backend, dynamic=False)(p.clone(), step)
    torch.testing.assert_close(found, fn(p.clone(), step))
