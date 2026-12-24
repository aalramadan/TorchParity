import dataclasses
import enum

import pytest
import torch

from torchparity.compare import compare_runs
from torchparity.tensor_inputs import TensorFactory, TensorSnapshot, snapshot, tensor_device
from torchparity.value_paths import flatten


@dataclasses.dataclass
class Out:
    t: object


class Base:
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a


class Derived(Base):
    __slots__ = ("b",)

    def __init__(self, a, b):
        super().__init__(a)
        self.b = b


class Color(enum.Enum):
    RED = 1


class Sub(torch.Tensor):
    pass


def type_name(t):
    copy = snapshot(t)
    assert isinstance(copy, TensorSnapshot)
    return copy.type_name


def test_snapshot_survives_a_list_that_contains_itself():
    items: list = [1]
    items.append(items)
    assert snapshot(items) == [1, "<cycle>"]


def test_snapshot_copies_tensors_at_that_moment():
    t = torch.zeros(2)
    copy = snapshot(t)
    t.add_(1)
    assert isinstance(copy, TensorSnapshot) and copy.tensor.sum() == 0


def test_snapshot_copies_objects_attribute_by_attribute():
    x = torch.randn(3, requires_grad=True)
    copy = snapshot(Out(x * 2))
    assert isinstance(copy, Out) and isinstance(copy.t, TensorSnapshot)
    assert torch.equal(copy.t.tensor, (x * 2).detach())


def test_snapshot_copies_the_slots_of_base_classes():
    copy = snapshot(Derived(torch.ones(1), torch.zeros(1)))
    assert isinstance(copy, Derived)
    assert isinstance(copy.a, TensorSnapshot) and isinstance(copy.b, TensorSnapshot)


def test_snapshot_leaves_the_original_object_and_enum_members_unchanged():
    out = Out(torch.ones(2))
    snapshot(out)
    assert isinstance(out.t, torch.Tensor)
    assert snapshot(Color.RED) is Color.RED and Color.RED.value == 1


def test_objects_holding_equal_tensors_from_different_graphs_compare_equal():
    x = torch.randn(3, requires_grad=True)
    eager = flatten(snapshot(Out(x * 2)))
    compiled = flatten(snapshot(Out(x * 4 / 2)))
    assert compare_runs(eager, compiled, None) == []


def test_tensor_snapshot_records_the_tensor_subclass():
    assert type_name(torch.ones(2).as_subclass(Sub)) == "Sub"
    assert type_name(torch.ones(2)) == "Tensor"
    assert type_name(torch.nn.Parameter(torch.ones(2))) == "Tensor"


def test_tensor_snapshot_holds_no_stride_or_contiguity():
    copy = snapshot(torch.ones(2, 3).t())
    assert not hasattr(copy, "stride") and not hasattr(copy, "contiguous")


def test_reference_factory_draws_the_same_values_in_float64():
    torch.manual_seed(0)
    plain = TensorFactory("cpu").randn(4, dtype=torch.bfloat16)
    torch.manual_seed(0)
    wide = TensorFactory("cpu", reference=True).randn(4, dtype=torch.bfloat16)
    assert wide.dtype == torch.float64
    assert torch.equal(wide, plain.double())


def test_reference_gradient_seeds_equal_the_eager_seeds():
    for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.complex64):
        torch.manual_seed(0)
        eager = TensorFactory("cpu").like(torch.zeros(256, dtype=dtype))
        torch.manual_seed(0)
        wide = TensorFactory("cpu", reference=True).like(torch.zeros(256, dtype=torch.float64))
        assert eager.dtype == dtype
        assert torch.equal(wide, eager.real.double()), dtype


def drawn(profile: str, dtype: torch.dtype) -> torch.Tensor:
    torch.manual_seed(0)
    return TensorFactory().special(400, dtype=dtype, profile=profile)


def test_the_special_profile_draws_the_values_of_the_plain_special_call():
    torch.manual_seed(0)
    plain = TensorFactory().special(400, dtype=torch.float16)
    assert torch.equal(plain.nan_to_num(), drawn("special", torch.float16).nan_to_num())


def test_value_profiles_draw_subnormals_limits_and_negative_zeros():
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        info = torch.finfo(dtype)
        sub = drawn("subnormal", dtype).double()
        assert ((sub != 0) & (sub.abs() < info.tiny)).any()
        limits = drawn("limits", dtype).double()
        assert limits.isfinite().all() and (limits.abs() > info.max / 8).any()
        zeros = drawn("negative_zero", dtype)
        assert ((zeros == 0) & zeros.signbit()).any()
    ints = drawn("limits", torch.int8)
    assert {127, -128} <= set(ints.tolist())


def test_an_unknown_value_profile_is_refused():
    with pytest.raises(ValueError, match="profile"):
        TensorFactory().special(3, profile="huge")


def test_a_tpu_check_keeps_its_tensors_on_the_cpu_unless_it_runs_torchtpu():
    assert tensor_device("tpu") == tensor_device("tpu", ["inductor", "torchax"]) == "cpu"
    assert tensor_device("tpu", ["torchtpu"]) == "tpu"
    assert tensor_device("cuda", ["inductor"]) == "cuda" and tensor_device("cpu", ["torchax"]) == "cpu"


def test_a_nudge_moves_values_by_one_step_and_draws_the_same_numbers():
    def draw(nudge):
        torch.manual_seed(0)
        T = TensorFactory("cpu", nudge=nudge)
        doubles, special = T.randn(100, dtype=torch.float64), T.tensor([0.0, float("inf")], dtype=torch.float64)
        return doubles, special, T.randn(5, dtype=torch.float16), T.randn(100)

    plain, moved = draw(None), draw(1)
    for i in (0, 3):
        gap = ((moved[i] - plain[i]) / plain[i]).abs()
        assert 0 < gap.max() <= 2 * torch.finfo(plain[i].dtype).eps
    assert torch.equal(plain[1], moved[1]) and torch.equal(plain[2], moved[2])
    assert not torch.equal(draw(2)[0], moved[0])
