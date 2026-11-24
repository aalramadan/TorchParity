import random

import torch
import torch.nn.functional as F

from torchparity.check_program import run_program
from torchparity.generators import generate
from torchparity.generators.tensor_programs import BINARY, REDUCE, UNARY, TensorProgramBuilder


def builder_with(seed: int, **tensors: torch.Tensor) -> TensorProgramBuilder:
    builder = TensorProgramBuilder(seed, "cpu")
    builder.env = dict(tensors)
    return builder


def failures(templates: tuple[str, ...], **tensors: torch.Tensor) -> list[tuple[str, str]]:
    builder = TensorProgramBuilder(0, "cpu")
    names = {name: name for name in tensors}
    failed = []
    for template in templates:
        for _ in range(4):
            expr = builder.fill(template, d=1, d2=0, **names)
            try:
                eval(expr, {"torch": torch, "F": F, **tensors})
            except Exception as exc:
                failed.append((expr, f"{type(exc).__name__}: {exc}"[:120]))
    return failed


def test_every_unary_template_runs_on_a_matrix():
    assert failures(UNARY, x=torch.randn(3, 4)) == []


def test_every_binary_template_runs_on_matrices():
    assert failures(BINARY, x=torch.randn(3, 4), y=torch.randn(3, 4), z=torch.randn(3, 4)) == []


def test_every_reduce_template_runs_on_a_matrix():
    assert failures(REDUCE, x=torch.randn(3, 4)) == []


def test_inplace_statements_never_resize_an_expanded_tensor():
    lines = [builder_with(seed, a0=torch.randn(1, 16, 2).expand(2, 16, 2)).t_inplace() for seed in range(300)]
    assert [line for line in lines if line and "resize_" in line] == []


def test_inplace_statements_resize_a_tensor_that_owns_its_storage():
    lines = [builder_with(seed, a0=torch.randn(2, 16, 2)).t_inplace() for seed in range(300)]
    assert any(line and "resize_" in line for line in lines)


def test_as_strided_views_start_inside_their_tensor():
    x = torch.randn(33)[1:]
    views = []
    for seed in range(300):
        line = builder_with(seed, a0=x).t_view()
        if line and "as_strided" in line:
            views.append(eval(line.split(" = ", 1)[1], {"torch": torch, "a0": x}))
    assert views
    assert all(view.storage_offset() >= x.storage_offset() for view in views)


def test_random_programs_use_float32_or_float64():
    builders = [TensorProgramBuilder(seed, "cpu") for seed in range(2000)]
    dtypes = {builder.dtype for builder in builders if builder.random_ops}
    assert dtypes and dtypes <= {torch.float32, torch.float64}


def test_programs_whose_backward_fails_have_no_input_that_requires_grad():
    fallbacks = []
    for seed in range(300):
        if not TensorProgramBuilder(seed, "cpu").grad:
            continue
        source = generate("tensor", seed, "cpu").source
        if "GRAD = False" in source:
            fallbacks.append(seed)
            assert "requires_grad=True" not in source, seed
    assert fallbacks


def test_pruning_keeps_the_values_of_the_kept_inputs():
    builder = TensorProgramBuilder(0, "cpu")
    builder.input_lines = ["a0 = T.randn(3)", "a1 = T.randn(4)", "a2 = T.randn(3)"]
    builder.input_names = ["a0", "a1", "a2"]
    builder.lines = ["v0 = a0 + a2"]
    before = builder.execute(builder.lines)
    builder.prune_inputs("return v0,")
    after = builder.execute(builder.lines)
    assert before is not None and after is not None
    assert builder.input_names == ["a0", "a2"]
    assert torch.equal(after["a2"], before["a2"])


def test_a_body_that_fails_on_a_later_call_is_rejected():
    builder = TensorProgramBuilder(0, "cpu")
    builder.input_lines = ["a0 = T.randn(1, 3)"]
    builder.input_names = ["a0"]
    lines = ["v0 = a0.clone()", "a0.squeeze_()", "v1 = v0.amax(dim=(0, 1))"]
    builder.calls = 1
    assert builder.execute(lines) is not None
    builder.calls = 2
    assert builder.execute(lines) is None


def test_inplace_statements_never_resize_an_empty_tensor():
    lines = [builder_with(seed, a0=torch.randn(0, 3)).t_inplace() for seed in range(300)]
    assert [line for line in lines if line and "resize_" in line] == []


def test_resized_inputs_change_a_bound_input_and_leave_unbound_draws_alone():
    builder = TensorProgramBuilder(0, "cpu")
    builder.input_lines = ["a0 = T.randn(4, 3)", "T.randint(0, 7, 9)"]
    builder.input_names = ["a0"]
    builder.lines = ["v0 = a0.sum(0)"]
    variants = []
    for seed in range(40):
        builder.rng = random.Random(seed)
        variants.append(builder.resized_inputs("return v0,"))
    assert any(variants)
    assert all(v[1] == "T.randint(0, 7, 9)" and v[0] != "a0 = T.randn(4, 3)" for v in variants if v)


def test_programs_that_resize_a_tensor_get_no_resized_variant():
    sources = [generate("tensor", seed, "cpu").source for seed in range(400)]
    resizing = [s for s in sources if ".resize_(" in s]
    assert resizing and not any("VARIANTS" in s for s in resizing)


def test_resized_variant_runs_on_the_values_that_default_scenario_draws():
    program = generate("tensor", 1314, "cpu")
    assert run_program(program, "cpu").leaves is not None
