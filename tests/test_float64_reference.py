import torch

from torchparity.float64_reference import CastRecord, record_casts, to_float64


def eager_casts(fn, *args) -> CastRecord:
    casts = CastRecord()
    with record_casts(casts):
        fn(*args)
    return casts


def test_float64_run_computes_casts_in_float64_and_keeps_their_rounding():
    def fn(x):
        return x.to(torch.float32) / 3, x.float().half(), torch.softmax(x, 0, dtype=torch.float32)

    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    third, half, soft = to_float64(fn, eager_casts(fn, x.float()))(x)
    assert third.dtype == half.dtype == soft.dtype == torch.float64
    assert torch.equal(third, x / 3)
    assert torch.equal(half, x.half().double())
    assert torch.equal(soft, torch.softmax(x, 0).float().double())


def test_float64_run_creates_tensors_in_float64():
    def fn(x):
        return x @ torch.ones(2, 2), torch.zeros(2, dtype=torch.bfloat16)

    product, zeros = to_float64(fn, CastRecord())(torch.ones(1, 2, dtype=torch.float64))
    assert product.dtype == zeros.dtype == torch.float64


def test_float64_run_aliases_a_cast_that_returns_its_input_in_eager():
    def fn(x):
        y = x.to(torch.float32)
        y.mul_(2)
        return y

    casts = eager_casts(fn, torch.ones(2))
    x = torch.tensor([1.0, 2.0], dtype=torch.float64)
    assert to_float64(fn, casts)(x) is x
    assert torch.equal(x, torch.tensor([2.0, 4.0], dtype=torch.float64))
    assert casts.complete()


def test_float64_run_copies_a_cast_that_copies_in_eager():
    def fn(x):
        y = x.to(torch.float32)
        y.mul_(2)
        return y

    casts = eager_casts(fn, torch.ones(2, dtype=torch.bfloat16))
    x = torch.tensor([1.0, 2.0], dtype=torch.float64)
    assert to_float64(fn, casts)(x) is not x
    assert torch.equal(x, torch.tensor([1.0, 2.0], dtype=torch.float64))
    assert casts.complete()


def test_float64_run_that_takes_another_branch_than_eager_is_incomplete():
    def fn(x):
        return x.float() if x.dtype == torch.float32 else x

    casts = eager_casts(fn, torch.ones(2))
    to_float64(fn, casts)(torch.ones(2, dtype=torch.float64))
    assert not casts.complete()


def test_float64_run_leaves_random_draws_in_their_dtype():
    def fn():
        return torch.rand(3), torch.rand(3, dtype=torch.float16)

    plain, half = to_float64(fn, CastRecord())()
    assert plain.dtype == torch.float32
    assert half.dtype == torch.float16


def test_float64_mode_is_active_only_inside_calls():
    f = to_float64(lambda: torch.ones(1), CastRecord())
    assert f().dtype == torch.float64
    assert torch.ones(1).dtype == torch.float32
    assert torch.ones(1).to(torch.float32).dtype == torch.float32


def test_float64_run_converts_modules_and_exposes_them_as_orig_mod():
    model = torch.nn.Linear(2, 2)
    f = to_float64(model, CastRecord())
    assert f._orig_mod is model
    assert model.weight.dtype == torch.float64
    assert f(torch.ones(1, 2, dtype=torch.float64)).dtype == torch.float64
