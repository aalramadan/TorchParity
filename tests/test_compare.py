import enum
import math

import torch

from torchparity.compare import compare_runs, compare_tensor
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


def test_python_float_within_the_eager_error_of_float64_passes():
    eager = [Leaf("a", "float", 9.5367431640625e-06), Leaf("b", "complex", complex(1e-6, 2.0))]
    compiled = [Leaf("a", "float", 3.814697265625e-06), Leaf("b", "complex", complex(3e-6, 2.0))]
    reference = [Leaf("a", "float", 1e-12), Leaf("b", "complex", complex(0.0, 2.0))]
    assert compare_runs(eager, compiled, reference) == []
    assert [m.path for m in compare_runs(eager, compiled, None)] == ["a", "b"]


def test_python_float_far_from_float64_is_flagged_by_the_tensor_rule():
    found = compare_runs([Leaf("a", "float", 1.0)], [Leaf("a", "float", 1.5)], [Leaf("a", "float", 1.0)])
    assert len(found) == 1 and found[0].kind == "python" and found[0].severity == "gross"
    assert "RMSE against float64" in found[0].detail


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
