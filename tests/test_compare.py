import ast
import enum
import json
import math
from pathlib import Path

import pytest
import torch

from torchparity.compare import compare_runs, compare_tensor, exceeds_float32, explained_by_tpu
from torchparity.tensor_inputs import TensorSnapshot, snapshot
from torchparity.value_paths import Leaf, flatten


class Sub(torch.Tensor):
    pass


def snap(t, requires_grad=False):
    copy = snapshot(t.detach().requires_grad_(requires_grad))
    assert isinstance(copy, TensorSnapshot)
    return copy


def level_class():
    class Level(enum.IntEnum):
        LOW = 1

    return Level


def test_identical_tensors_pass():
    t = torch.randn(4, 4)
    assert compare_tensor("out", snap(t), snap(t.clone()), None) is None


def test_dtype_and_shape_differences_are_gross():
    t = torch.randn(4)
    dtype = compare_tensor("out", snap(t), snap(t.double()), None)
    shape = compare_tensor("out", snap(t), snap(t[:3]), None)
    assert dtype is not None and shape is not None
    assert dtype.kind == "dtype" and dtype.severity == "gross"
    assert shape.kind == "shape" and shape.severity == "gross"


def test_compiled_error_beyond_eager_error_is_flagged():
    ref = torch.linspace(-1, 1, 64, dtype=torch.float64)
    eager = ref.float()
    compiled = eager.clone()
    compiled[5] += 0.5
    found = compare_tensor("out", snap(eager), snap(compiled), snap(ref))
    assert found is not None and found.kind == "value" and found.severity == "gross"


def test_compiled_result_closer_to_float64_passes():
    ref = torch.linspace(-1, 1, 64, dtype=torch.float64) / 3
    compiled = ref.float()
    eager = (ref.to(torch.bfloat16)).float()
    assert compare_tensor("out", snap(eager.to(torch.bfloat16)), snap(compiled.to(torch.bfloat16)), snap(ref)) is None


def test_nan_where_eager_and_reference_are_finite_is_flagged():
    eager = torch.ones(3)
    compiled = eager.clone()
    compiled[1] = math.nan
    found = compare_tensor("out", snap(eager), snap(compiled), snap(eager.double()))
    assert found is not None and found.kind == "nonfinite"


def test_eager_overflow_with_finite_reference_is_not_flagged():
    eager = torch.tensor([1.0, math.inf])
    compiled = torch.tensor([1.0, 3.0e38])
    reference = torch.tensor([1.0, 3.0e38], dtype=torch.float64)
    assert compare_tensor("out", snap(eager), snap(compiled), snap(reference)) is None


def test_a_value_that_replaces_an_overflow_of_the_dtype_is_flagged():
    for dtype, large in ((torch.float32, 1e60), (torch.float16, 9e4), (torch.bfloat16, 1e39)):
        eager = torch.tensor([math.inf, 1.0], dtype=dtype)
        reference = snap(torch.tensor([large, 1.0], dtype=torch.float64))
        found = compare_tensor("out", snap(eager), snap(torch.tensor([3.0, 1.0], dtype=dtype)), reference)
        assert found is not None and found.kind == "nonfinite", dtype
        # The variance of huge values overflows to infinity or cancels two infinities, depending on the order.
        assert compare_tensor("out", snap(eager), snap(torch.tensor([math.nan, 1.0], dtype=dtype)), reference) is None
    largest = torch.finfo(torch.float16).max
    eager = torch.tensor([math.inf, 1.0], dtype=torch.float16)
    reference = snap(torch.tensor([largest + 20, 1.0], dtype=torch.float64))
    assert compare_tensor("out", snap(eager), snap(torch.tensor([largest, 1.0]).half()), reference) is None


def test_integer_difference_counts_only_when_reference_agrees_with_eager():
    eager = torch.tensor([0, 1, 2])
    compiled = torch.tensor([0, 2, 2])
    agrees = compare_tensor("out", snap(eager), snap(compiled), snap(eager.clone()))
    unstable = compare_tensor("out", snap(eager), snap(compiled), snap(compiled.clone()))
    assert agrees is not None and agrees.kind == "value"
    assert unstable is None


def test_requires_grad_difference_is_flagged():
    t = torch.randn(3)
    found = compare_tensor("out", snap(t, True), snap(t, False), None)
    assert found is not None and found.kind == "requires_grad"


def test_structure_difference_names_the_first_path():
    eager = [Leaf("[0]", "exact", 1), Leaf("[1]", "exact", 2)]
    compiled = [Leaf("[0]", "exact", 1)]
    found = compare_runs(eager, compiled, None)
    assert found[0].kind == "structure" and "[1]" in found[0].detail


def test_python_values_compare_exactly_and_floats_with_tolerance():
    eager = [Leaf("a", "exact", "abc"), Leaf("b", "float", 0.1 + 0.2)]
    same = [Leaf("a", "exact", "abc"), Leaf("b", "float", 0.3)]
    other = [Leaf("a", "exact", "abd"), Leaf("b", "float", 0.3)]
    assert compare_runs(eager, same, None) == []
    assert [m.path for m in compare_runs(eager, other, None)] == ["a"]


def test_zero_gradient_where_eager_has_none_is_not_flagged():
    eager = [Leaf("[1]['grads'][0]", "exact", None)]
    zeros = [Leaf("[1]['grads'][0]", "tensor", snap(torch.zeros(3)))]
    ones = [Leaf("[1]['grads'][0]", "tensor", snap(torch.ones(3)))]
    assert compare_runs(eager, zeros, None) == []
    assert compare_runs(eager, ones, None)[0].kind == "type"


def test_integer_elements_are_flagged_where_the_reference_agrees_with_eager():
    eager = torch.tensor([0, 1, 2, 3])
    compiled = torch.tensor([0, 9, 2, 7])
    reference = torch.tensor([0, 1, 2, 4])
    found = compare_tensor("out", snap(eager), snap(compiled), snap(reference))
    assert found is not None and found.detail.startswith("1 of 4 elements differ; at (1,)")
    masks = [
        torch.tensor(v) for v in ([True, False, False, False], [False, False, False, True], [True, False, False, True])
    ]
    found = compare_tensor("out", *(snap(m) for m in masks))
    assert found is not None and "at (0,)" in found.detail


def test_reference_leaves_are_matched_by_path():
    torch.manual_seed(0)
    ref = torch.randn(256, dtype=torch.float64)
    eager = (ref + 0.01 * torch.randn(256, dtype=torch.float64)).half()
    compiled = (ref + 0.01 * torch.randn(256, dtype=torch.float64)).half()
    eager_leaves = [Leaf("['torch.float16']", "tensor", snap(eager))]
    reference = [Leaf("['torch.float64']", "exact", 1), Leaf("['torch.float16']", "tensor", snap(ref))]
    assert compare_runs(eager_leaves, [Leaf("['torch.float16']", "tensor", snap(compiled))], None) != []
    assert compare_runs(eager_leaves, [Leaf("['torch.float16']", "tensor", snap(compiled))], reference) == []


def test_a_mismatch_without_a_reference_leaf_at_its_path_says_so():
    found = compare_runs([Leaf("['a']", "float", 1.0)], [Leaf("['a']", "float", 2.0)], [Leaf("['b']", "float", 1.0)])
    assert len(found) == 1 and "no leaf at this path" in found[0].detail


def test_reference_tensor_outside_float64_is_not_used_as_reference():
    eager = torch.linspace(-1, 1, 64)
    compiled = eager + 0.5
    assert compare_tensor("out", snap(eager), snap(compiled), snap(compiled.clone())) is not None


def test_python_float_within_three_times_the_uncompiled_error_passes():
    eager = [Leaf("a", "float", 0.1 + 0.2), Leaf("b", "complex", complex(1.0, 1e-3 + 1e-12))]
    compiled = [Leaf("a", "float", 0.3 - 2e-16), Leaf("b", "complex", complex(1.0, 1e-3 - 2e-12))]
    reference = [Leaf("a", "float", 0.3), Leaf("b", "complex", complex(1.0, 1e-3))]
    assert compare_runs(eager, compiled, reference) == []


def test_python_floats_follow_the_float64_rule_with_and_without_a_reference():
    eager = [Leaf("a", "float", 1 / 3), Leaf("b", "float", 1e-6)]
    compiled = [Leaf("a", "float", 1 / 3 * (1 + 5e-6)), Leaf("b", "float", 9e-6)]
    for reference in (None, eager):
        assert [m.path for m in compare_runs(eager, compiled, reference)] == ["a", "b"]


def test_python_float_far_from_float64_is_flagged_with_both_values():
    found = compare_runs([Leaf("a", "float", 1.0)], [Leaf("a", "float", 1.5)], [Leaf("a", "float", 1.0)])
    assert len(found) == 1 and found[0].kind == "python" and found[0].severity == "gross"
    assert found[0].detail.startswith("uncompiled 1.0, compiled 1.5; error 0.5")
    assert found[0].detail.endswith("float64 1.0")


def test_exact_leaves_of_different_types_are_flagged():
    level = level_class()
    pairs = [(True, 1), (1, True), (level.LOW, 1), ("a", b"a")]
    for e, c in pairs:
        found = compare_runs([Leaf("a", "exact", e)], [Leaf("a", "exact", c)], None)
        assert [m.kind for m in found] == ["type"], (e, c)
    assert compare_runs([Leaf("a", "exact", level.LOW)], [Leaf("a", "exact", level_class().LOW)], None) == []


def test_structure_difference_names_the_path_where_the_runs_diverge():
    found = compare_runs(flatten([1.5, [1, 2]]), flatten([1, [1]]), None)
    structure = [m for m in found if m.kind == "structure"]
    assert len(structure) == 1 and structure[0].path == "[1][1]"


def test_tensor_subclass_against_plain_tensor_is_flagged():
    t = torch.ones(2)
    found = compare_tensor("out", snap(t.as_subclass(Sub)), snap(t), None)
    assert found is not None and found.kind == "type"


def test_tensor_mismatches_name_the_dtype_of_the_leaf():
    t = torch.ones(4, dtype=torch.float16)
    found = compare_runs([Leaf("out", "tensor", snap(t))], [Leaf("out", "tensor", snap(t * 3))], None)
    assert found[0].to_dict()["dtype"] == "float16"


def test_python_float_that_float64_confirms_keeps_the_exact_tolerance():
    for eager, compiled in ((1.0, 1.00005), (2.5e-05, -2.5e-05), (123.456, 123.46)):
        found = compare_runs([Leaf("a", "float", eager)], [Leaf("a", "float", compiled)], [Leaf("a", "float", eager)])
        assert [m.path for m in found] == ["a"], (eager, compiled)


def test_tensor_on_another_device_is_flagged():
    t = torch.ones(3)
    found = compare_tensor(
        "out", TensorSnapshot(t, False, "Tensor", "cuda"), TensorSnapshot(t, False, "Tensor", "cpu"), None
    )
    assert found is not None and found.kind == "device" and found.severity == "gross"


FLOATING = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
COMPLEX = (torch.complex64, torch.complex128)


def steps_up(t: torch.Tensor, count: int) -> torch.Tensor:
    if t.is_complex():
        return torch.complex(steps_up(t.real, count), t.imag)
    for _ in range(count):
        t = torch.nextafter(t, torch.full_like(t, math.inf))
    return t


def test_a_few_steps_of_the_dtype_pass_at_every_magnitude():
    for dtype in FLOATING + COMPLEX:
        for size in (1e-3, 1.0, 1e3):
            eager = (torch.linspace(0.5, 2, 32, dtype=torch.float64) * size).to(dtype)
            compiled = steps_up(eager, 4)
            assert compare_tensor("out", snap(eager), snap(compiled), None) is None, (dtype, size)
            reference = snap(eager.to(torch.complex128 if dtype in COMPLEX else torch.float64))
            assert compare_tensor("out", snap(eager), snap(compiled), reference) is None, (dtype, size)


def test_a_small_gradient_that_comes_back_halved_or_zero_is_flagged_in_every_dtype():
    for dtype, size in ((torch.float16, 1e-2), (torch.bfloat16, 1e-1), (torch.float32, 1e-5), (torch.float64, 1e-12)):
        eager = torch.full((8,), size, dtype=dtype)
        reference = snap(eager.double())
        for compiled in (eager / 2, torch.zeros_like(eager)):
            found = compare_tensor("grad", snap(eager), snap(compiled), reference)
            assert found is not None and found.kind == "value", dtype


def test_one_wrong_element_in_a_large_tensor_is_flagged_in_every_dtype():
    for dtype in FLOATING + COMPLEX:
        eager = torch.randn(4096, generator=torch.Generator().manual_seed(0), dtype=torch.float64).to(dtype)
        compiled = eager.clone()
        compiled[17] += 0.25
        reference = snap(eager.to(torch.complex128 if dtype in COMPLEX else torch.float64))
        found = compare_tensor("out", snap(eager), snap(compiled), reference)
        assert found is not None and found.detail.startswith("1 of "), dtype


def test_a_cancelled_element_passes_within_three_times_the_uncompiled_error():
    reference = torch.tensor([1e-9, 1.0, -2.0, 3.0], dtype=torch.float64)
    eager = reference.float()
    eager[0] = 4e-6
    within, beyond = eager.clone(), eager.clone()
    within[0] = -1e-5
    beyond[0] = 2e-4
    assert compare_tensor("out", snap(eager), snap(within), snap(reference)) is None
    assert compare_tensor("out", snap(eager), snap(beyond), snap(reference)) is not None


def test_without_float64_a_difference_below_the_floor_of_the_dtype_passes():
    for dtype in FLOATING:
        eps = torch.finfo(dtype).eps
        eager = torch.zeros(4, dtype=dtype)
        assert compare_tensor("out", snap(eager), snap(eager + 4 * eps), None) is None, dtype
        assert compare_tensor("out", snap(eager), snap(eager + 64 * eps), None) is not None, dtype


def test_a_tensor_of_zeros_allows_the_floor_also_with_float64():
    eager = torch.zeros(4)
    compiled = eager.clone()
    compiled[3] = 6.4e-8
    assert compare_tensor("out", snap(eager), snap(compiled), snap(eager.double())) is None


def test_an_element_where_float64_took_another_path_falls_back_to_the_direct_comparison():
    reference = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    eager = torch.tensor([5.0, 2.0, 3.0])
    agreeing = eager.clone()
    agreeing[0] = steps_up(agreeing[0], 2)
    wrong = eager.clone()
    wrong[0] = 8.0
    assert compare_tensor("out", snap(eager), snap(agreeing), snap(reference)) is None
    assert compare_tensor("out", snap(eager), snap(wrong), snap(reference)) is not None


def test_signed_zeros_differ_where_float64_agrees_with_the_uncompiled_sign():
    for dtype in FLOATING:
        eager = torch.tensor([0.0, 1.0], dtype=dtype)
        compiled = torch.tensor([-0.0, 1.0], dtype=dtype)
        found = compare_tensor("out", snap(eager), snap(compiled), snap(eager.double()))
        assert found is not None and found.kind == "signed-zero" and found.severity == "precision", dtype


def test_float16_nextafter_that_returns_its_input_is_flagged_by_the_sign_of_zero():
    x = torch.tensor([[-0.0, -1.0], [0.0, 2.0], [1.0, -2.0]], dtype=torch.float16).t()
    eager = torch.nextafter(x, torch.zeros_like(x))
    found = compare_tensor("out", snap(eager), snap(x), snap(eager.double()))
    assert found is not None and found.kind == "signed-zero"


def test_strings_that_differ_in_memory_addresses_only_are_equal():
    uncompiled = "('stream', <list_iterator object at 0x70488e4c4340>)"
    compiled = "('stream', <list_iterator object at 0x7047e1848670>)"
    # Dynamo writes three dots in place of the address of an iterator.
    dots = "('stream', <list_iterator object at 0x...>)"
    assert not compare_runs(flatten([uncompiled]), flatten([compiled]), None)
    assert not compare_runs(flatten([uncompiled]), flatten([dots]), None)
    assert compare_runs(flatten([uncompiled + "a"]), flatten([compiled + "b"]), None)
    assert compare_runs(flatten(["Point(x=3)"]), flatten(["<str object at 0x7047e1848670>"]), None)


def test_one_large_element_does_not_hide_negated_values_in_16_bit_tensors():
    for dtype in (torch.float16, torch.bfloat16):
        eager = torch.randn(64, generator=torch.Generator().manual_seed(0)).to(dtype)
        eager[0] = 1e4
        compiled = -eager
        compiled[0] = eager[0]
        for reference in (snap(eager.double()), None):
            found = compare_tensor("out", snap(eager), snap(compiled), reference)
            assert found is not None and found.severity == "gross", (dtype, reference is None)


def test_a_small_element_wrong_by_a_tenth_is_flagged_beside_larger_ones():
    generator = torch.Generator().manual_seed(0)
    spread = torch.randn(4096, generator=generator, dtype=torch.float64).mul(1.5).exp()
    heavy = (torch.randn(4096, generator=generator, dtype=torch.float64) * spread).half()
    normal = (torch.randn(64, generator=generator) * 1.5).bfloat16()
    for eager, index, wrong in ((heavy, 100, 0.165), (normal, 5, -0.05)):
        eager[index] = 0.15 if eager is heavy else 0.05
        compiled = eager.clone()
        compiled[index] = wrong
        found = compare_tensor("out", snap(eager), snap(compiled), snap(eager.double()))
        assert found is not None and found.detail.startswith(f"1 of {eager.numel()} "), eager.dtype


def test_without_float64_negated_or_zeroed_small_outputs_are_flagged():
    small = torch.full((8,), 0.02, dtype=torch.bfloat16)
    tiny = torch.full((8,), 1e-6)
    for eager, compiled in ((small, -small), (small, torch.zeros_like(small)), (tiny, torch.zeros_like(tiny))):
        found = compare_tensor("out", snap(eager), snap(compiled), None)
        assert found is not None and found.kind == "value", (eager.dtype, compiled[0].item())


def test_float64_values_near_the_largest_float_keep_a_finite_allowance():
    eager = torch.tensor([5e307, 1.0, 2.0, 3.0], dtype=torch.float64)
    compiled = torch.tensor([5e307, 1.0, -2.0, 0.0], dtype=torch.float64)
    for reference in (snap(eager.clone()), None):
        found = compare_tensor("out", snap(eager), snap(compiled), reference)
        assert found is not None and found.detail.startswith("2 of 4 "), reference is None
    largest = torch.tensor([torch.finfo(torch.float64).max, -1e300, 1.0], dtype=torch.float64)
    below = torch.nextafter(torch.nextafter(largest, torch.zeros_like(largest)), torch.zeros_like(largest))
    assert compare_tensor("out", snap(largest), snap(below), snap(largest.clone())) is None
    assert compare_tensor("out", snap(largest), snap(below), None) is None


def test_a_far_element_passes_when_compiled_is_no_farther_from_float64_than_uncompiled():
    reference = torch.tensor([-0.478, 0.5, -0.25, 0.75], dtype=torch.float64)
    eager = reference.bfloat16()
    eager[0] = 0.367
    closer, farther = eager.clone(), eager.clone()
    closer[0] = -0.124
    farther[0] = 1.0
    assert compare_tensor("out", snap(eager), snap(closer), snap(reference)) is None
    assert compare_tensor("out", snap(eager), snap(farther), snap(reference)) is not None


def test_a_far_element_near_the_uncompiled_value_passes_on_the_unit_floor():
    # cos of a bfloat16 matmul times 50, where both runs land far from float64.
    reference = torch.tensor([-0.275105317, 0.5, -0.25, 0.75], dtype=torch.float64)
    eager = reference.bfloat16()
    eager[0] = 0.8046875
    near, gross = eager.clone(), eager.clone()
    near[0] = 0.92578125
    gross[0] = 2.0
    assert compare_tensor("out", snap(eager), snap(near), snap(reference)) is None
    assert compare_tensor("out", snap(eager), snap(gross), snap(reference)) is not None


def test_a_difference_of_cancelled_terms_passes_within_the_noise_of_the_uncompiled_run():
    # exp(x) - 1 - expm1(x), where float64 leaves 1e-17 and float32 leaves a few steps at 1 or nothing.
    reference = torch.tensor([3e-17, -5e-17, 0.0, 1e-17, 2e-17, 4e-17], dtype=torch.float64)
    eager = torch.tensor([1.2e-7, -2.4e-7, 0.0, 0.0, 0.0, 0.0])
    compiled = torch.tensor([0.0, -1.2e-7, 1.2e-7, 2.4e-7, 0.0, -1.2e-7])
    assert compare_tensor("out", snap(eager), snap(compiled), snap(reference)) is None
    compiled[3] = 1e-4
    assert compare_tensor("out", snap(eager), snap(compiled), snap(reference)) is not None


def test_a_few_noisy_elements_near_zero_allow_the_same_noise_at_their_neighbors():
    # The diagonal of cdist(x, x), which the square root of a rounding error fills.
    reference = 1 + torch.rand(900, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    reference[:30] = 0
    eager = reference.float()
    eager[:4] = 7e-4
    compiled = reference.float()
    compiled[4:8] = 5e-4
    assert compare_tensor("out", snap(eager), snap(compiled), snap(reference)) is None
    compiled[8] = 0.1
    assert compare_tensor("out", snap(eager), snap(compiled), snap(reference)) is not None


def test_nudged_runs_widen_the_allowance_by_the_error_they_show_alone():
    eager = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    moved = eager + torch.tensor([0.0, 4e-15, 0.0], dtype=torch.float64)
    jumped = eager + torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    compiled = eager + torch.tensor([0.0, 1e-14, 0.0], dtype=torch.float64)
    wrong = eager + torch.tensor([0.0, 1e-12, 0.0], dtype=torch.float64)

    def verdict(values, *nudged):
        runs = [[Leaf("a", "tensor", snap(n))] for n in nudged]
        leaves = [[Leaf("a", "tensor", snap(t))] for t in (eager, values, eager)]
        return compare_runs(leaves[0], leaves[1], leaves[2], nudged=runs)

    assert verdict(compiled) and not verdict(compiled, moved)
    # A nudge that sends an element down another path tells nothing on rounding.
    assert verdict(wrong, moved) and verdict(compiled, jumped)


FIELDS = ("path", "kind", "severity", "detail", "dtype", "count", "total", "index")
FIELDS += ("uncompiled", "compiled", "float64", "error", "allowed")


def test_a_value_mismatch_keeps_its_worst_element_as_fields():
    reference = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    eager = reference.float()
    compiled = eager.clone()
    compiled[0, 1] = 2.5
    compiled[1, 0] = 9.0
    found = compare_tensor("out", snap(eager), snap(compiled), snap(reference))
    assert found is not None
    fields = found.to_dict()
    assert tuple(fields) == FIELDS
    assert (fields["count"], fields["total"], fields["index"]) == (2, 4, [1, 0])
    assert (fields["uncompiled"], fields["compiled"], fields["float64"], fields["error"]) == (3.0, 9.0, 3.0, 6.0)
    assert 0 < fields["allowed"] < 1e-5


def test_a_python_float_mismatch_keeps_its_values_as_fields():
    found = compare_runs([Leaf("a", "float", 1.0)], [Leaf("a", "float", 1.5)], [Leaf("a", "float", 1.0)])
    fields = found[0].to_dict()
    assert (fields["count"], fields["total"], fields["index"]) == (1, 1, [])
    assert (fields["uncompiled"], fields["compiled"], fields["float64"], fields["error"]) == (1.0, 1.5, 1.0, 0.5)


def test_fields_without_a_finite_number_are_null_and_strict_json():
    eager = torch.ones(3)
    compiled = eager.clone()
    compiled[2] = math.nan
    nonfinite = compare_tensor("out", snap(eager), snap(compiled), snap(eager.double()))
    shape = compare_tensor("out", snap(eager), snap(eager[:2]), None)
    assert nonfinite is not None and shape is not None
    assert nonfinite.to_dict()["index"] == [2] and nonfinite.to_dict()["compiled"] is None
    assert all(shape.to_dict()[name] is None for name in FIELDS[5:])
    for found in (nonfinite, shape):
        assert tuple(found.to_dict()) == FIELDS
        json.dumps(found.to_dict(), allow_nan=False)


def test_an_integer_mismatch_keeps_its_first_element_as_fields():
    found = compare_tensor("out", snap(torch.tensor([0, 1, 2])), snap(torch.tensor([0, 5, 2])), None)
    assert found is not None
    fields = found.to_dict()
    assert [fields[name] for name in ("count", "total", "index", "uncompiled", "compiled")] == [1, 3, [1], 1, 5]


def test_float64_values_on_the_float32_grid_are_judged_at_the_tolerance_of_float32():
    # x.sum().item() of a float32 tensor, summed in another order by Inductor.
    eager, compiled = -3.141735553741455, -3.141735792160034
    assert compare_runs([Leaf("a", "float", eager)], [Leaf("a", "float", compiled)], [Leaf("a", "float", eager)]) == []
    assert compare_runs([Leaf("a", "float", eager)], [Leaf("a", "float", compiled)], None) == []
    tensor = torch.tensor([eager + 1, 0.5], dtype=torch.float64)
    summed = torch.tensor([compiled + 1, 0.5], dtype=torch.float64)
    assert compare_tensor("out", snap(tensor), snap(summed), snap(tensor.clone())) is None
    off_grid = compare_runs([Leaf("a", "float", 1 / 3)], [Leaf("a", "float", 1 / 3 + 2.4e-7)], None)
    wrong = compare_runs([Leaf("a", "float", eager)], [Leaf("a", "float", -3.25)], [Leaf("a", "float", eager)])
    assert [m.path for m in off_grid + wrong] == ["a", "a"]


def difference(uncompiled, compiled):
    runs = [flatten(snapshot([value])) for value in (uncompiled, compiled)]
    return compare_runs(*runs, None)[0]


def test_the_48_bits_that_a_tpu_keeps_of_float64_explain_a_difference():
    thirds = torch.tensor([1 / 3, 2 / 3], dtype=torch.float64)
    for number in (thirds, thirds * 1j, 1 / 3):
        assert explained_by_tpu(difference(number, number * (1 + 2.0**-46)))
        assert not explained_by_tpu(difference(number, number * (1 + 2.0**-40)))


def test_a_tpu_flushes_float64_values_below_the_smallest_normal_number_of_float32():
    small, large = (torch.tensor([value, 3 * value], dtype=torch.float64) for value in (1e-300, 1e-30))
    assert explained_by_tpu(difference(small, 0 * small))
    assert not explained_by_tpu(difference(large, 0 * large))


def test_a_difference_of_float32_or_of_another_kind_is_not_explained_by_the_float64_of_a_tpu():
    float32 = torch.tensor([1 / 3, 2 / 3])
    wrong = float32 * (1 + 2.0**-18)
    pairs = [(float32, wrong), (float32.double(), wrong.double()), (float32.double(), float32)]
    pairs += [(float32.double(), float32.double() * math.nan), (1, 2), ("a", "b")]
    assert not [pair for pair in pairs if explained_by_tpu(difference(*pair))]


def test_only_finite_float64_values_beyond_the_largest_float32_exceed_its_range():
    large = torch.tensor([1.0, 1e39], dtype=torch.float64)
    within = [large[:1] * math.inf, large[:1], torch.tensor([3e38]), torch.empty(0), 1.0, "text", 10**60]
    assert all(exceeds_float32(flatten(snapshot([value]))) for value in (large, large * 1j, 1e39))
    assert not exceeds_float32(flatten(snapshot(within)))


def test_a_python_number_that_becomes_a_tensor_of_another_value_is_a_value_difference():
    cut = compare_runs([Leaf("a", "exact", 4294967298)], [Leaf("a", "tensor", snap(torch.tensor([2])))], None)
    assert [(m.kind, m.severity, m.compiled) for m in cut] == [("value", "gross", 2)]
    assert "holding 2" in cut[0].detail
    pairs = [(2, torch.tensor(2)), (0.1, torch.tensor(0.1)), (4, torch.tensor(4.0)), (True, torch.tensor(True))]
    for number, tensor in pairs:
        kind = "float" if isinstance(number, float) else "exact"
        found = compare_runs([Leaf("a", kind, number)], [Leaf("a", "tensor", snap(tensor))], None)
        assert [m.kind for m in found] == ["type"], number
    back = compare_runs([Leaf("a", "tensor", snap(torch.tensor(3.0)))], [Leaf("a", "float", 2.5)], None)
    assert [m.kind for m in back] == ["value"]


def test_a_data_dependent_length_passes_when_each_value_has_a_match_within_rounding():
    def bf16(*values):
        return snap(torch.tensor(values, dtype=torch.bfloat16))

    eager = bf16(-1.5, -0.75, 0.0, 0.5, 1.0)
    split = bf16(-1.5, -0.75, -0.74609375, 0.0, 0.5, 1.0)
    assert compare_tensor("out", eager, split, None) is None
    assert compare_tensor("out", split, eager, snap(eager.tensor.double())) is None
    for compiled in (bf16(-1.5, -0.75, 0.0, 0.25, 0.5, 1.0), bf16(-1.5, -0.75, -0.75, 0.0, 0.5, 1.0)):
        found = compare_tensor("out", eager, compiled, None)
        assert found is not None and found.kind == "shape", compiled.tensor
    square = snap(torch.zeros(2, 2, dtype=torch.bfloat16))
    found = compare_tensor("out", square, snap(torch.zeros(2, 3, dtype=torch.bfloat16)), None)
    assert found is not None and found.kind == "shape"


# Each case holds the leaves of an uncompiled, a compiled, and a float64 run, the verdict that the rule gives
# (expected), and the right one (truth), which differ in the known limits of the rule.
CASES = json.loads((Path(__file__).parent / "data" / "judgment_cases.json").read_text())


def case_number(value):
    return float(value) if isinstance(value, str) else value


def case_leaf(encoded: list) -> Leaf:
    path, kind, value = encoded
    if kind == "tensor":
        dtype = getattr(torch, value["dtype"])
        numbers = [case_number(v) for v in value["values"]]
        if dtype.is_complex:
            real = torch.tensor(numbers, dtype=torch.float64).reshape(*value["shape"], 2)
            t = torch.view_as_complex(real).to(dtype)
        elif dtype.is_floating_point:
            t = torch.tensor(numbers, dtype=torch.float64).reshape(value["shape"]).to(dtype)
        else:
            t = torch.tensor(numbers, dtype=dtype).reshape(value["shape"])
        return Leaf(path, kind, TensorSnapshot(t, value["requires_grad"], value["type"], value["device"]))
    if kind == "float":
        return Leaf(path, kind, case_number(value))
    if kind == "complex":
        return Leaf(path, kind, complex(*(case_number(v) for v in value)))
    if kind == "exact":
        return Leaf(path, kind, ast.literal_eval(value))
    return Leaf(path, kind, value)


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_each_labeled_case_gets_its_expected_verdict(case):
    reference = [case_leaf(leaf) for leaf in case["float64"]] if case["float64"] is not None else None
    eager = [case_leaf(leaf) for leaf in case["uncompiled"]]
    found = compare_runs(eager, [case_leaf(leaf) for leaf in case["compiled"]], reference, case["values"])
    assert ("mismatch" if found else "ok") == case["expected"], [m.detail for m in found]


def test_the_labeled_cases_hold_the_known_misses_false_alarms_and_found_bugs():
    names = {case["name"] for case in CASES}
    named = {"mb_one_element_fp16", "bfloat16-cos-of-large-arguments", "outlier-hides-negated-bfloat16"}
    named |= {"float64-sign-flip-beside-5e307", "float32-erf-of-small-arguments", "float64-remainder-near-1e17"}
    assert named <= names
    assert sum(name.startswith("found-bug-") for name in names) >= 11
    assert not [case["name"] for case in CASES if case["truth"] != case["expected"]]
