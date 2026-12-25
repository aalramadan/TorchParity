import random
import re

import pytest
import torch
import torch.nn.functional as F

from torchparity.check_program import check_program, run_program
from torchparity.compile_configs import resolve_configs
from torchparity.generators import generate
from torchparity.generators.tensor_modules import ModuleParts, module_statement
from torchparity.generators.tensor_programs import BINARY, REDUCE, UNARY, TensorProgramBuilder, unread_values
from torchparity.preflight import UNAVAILABLE_VARIABLE
from torchparity.program_loader import Program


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
    assert failures(BINARY, **{name: torch.randn(3, 4) for name in "xybc"}) == []


def test_every_binary_template_that_takes_a_number_runs_with_one():
    assert failures(tuple(t for t in BINARY if "{b}" not in t), x=torch.randn(3, 4), y=torch.tensor(2.5).item()) == []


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


def test_statements_that_need_a_tensor_operand_never_get_a_scalar():
    needs_tensor = re.compile(r"\.(addcmul_|addcdiv_|lerp_|copy_)\(|torch\.where\(.*out=")
    failed, tried = [], set()
    for seed in range(600):
        builder = TensorProgramBuilder(seed, "cpu")
        builder.dtype, builder.calls, builder.profile, builder.grad = torch.float32, 1, None, False
        builder.input_lines, builder.input_names = ["a0 = T.randn(3, 4)"], ["a0"]
        builder.input_counter, builder.counter = 1, 1
        builder.lines = ["v0 = a0.sum().item()"]
        builder.env = builder.execute(builder.lines) or {}
        line = builder.t_inplace() if seed % 2 else builder.t_out()
        match = needs_tensor.search(line or "")
        if line and match:
            tried.add(match.group(1) or "where")
            if builder.execute(builder.lines + [line]) is None:
                failed.append((line, builder.last_error))
    assert failed == []
    assert tried == {"addcmul_", "addcdiv_", "lerp_", "copy_", "where"}


def test_random_programs_use_float32_or_float64():
    builders = [TensorProgramBuilder(seed, "cpu") for seed in range(2000)]
    dtypes = {builder.dtype for builder in builders if builder.random_ops}
    assert dtypes and dtypes <= {torch.float32, torch.float64}


def test_programs_whose_backward_fails_have_no_input_that_requires_grad(monkeypatch):
    monkeypatch.setattr(TensorProgramBuilder, "backward_works", lambda builder, ret: False)
    seeds = [s for s in range(60) if (b := TensorProgramBuilder(s, "cpu")).grad and b.parts is None]
    assert seeds
    for seed in seeds:
        source = generate("tensor", seed, "cpu").source
        assert "GRAD = False" in source and "requires_grad=True" not in source, seed


def test_a_value_whose_backward_fails_is_returned_without_its_gradient():
    builder = matrix_builder(0, grad=True)
    builder.lines = ["v0 = a0 * 2", "v1 = v0.exp()", "v2 = v1 * v1", "v1.add_(1)", "v3 = v0 * 3"]
    assert builder.differentiable_return(["v2", "v3"]) == "return v2.detach(), v3"
    assert builder.differentiable_return(["v3"]) == "return v3,"
    assert builder.differentiable_return(["v2"]) == "return v2,"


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


@pytest.mark.parametrize(
    ("lines", "unread"),
    [
        (["v0 = a0 + 1", "v1 = v0 * 2", "v2 = a0 * 3"], ["v1", "v2"]),
        (["v0 = a0 + 1", "v1 = v0 * 2", "v0.add_(v1)"], ["v0"]),
        (["v0 = a0 + 1", "v1 = v0 * 2", "torch.add(v1, 2, out=v0)"], ["v0"]),
        (["v0 = a0 + 1", "v1 = a0 * 2", "v0[a1] = v1"], ["v0"]),
        (["v0 = a0 + 1", "with torch.no_grad():\n    v0.mul_(2)\nv1 = v0 + 1"], ["v1"]),
        (["v0 = a0 + 1", "if v0.sum() > 0:\n    v1 = v0\nelse:\n    v1 = a0"], ["v1"]),
        (["v0 = a0 + 1", "a0.add_(v0)"], []),
    ],
)
def test_unread_values_are_those_whose_last_value_no_later_statement_reads(lines, unread):
    assert unread_values(lines) == unread


def test_programs_return_every_value_that_no_later_statement_reads():
    missed = []
    for seed in range(200):
        builder = TensorProgramBuilder(seed, "cpu")
        source = builder.build().source
        returned = re.findall(r"^    return (.*)$", source.split("def fn(")[1], re.M)[0]
        missed += [(seed, name) for name in unread_values(builder.lines) if not re.search(rf"\b{name}\b", returned)]
    assert missed == []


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


def overlapping_inputs() -> dict:
    expanded = torch.randn(1, 16).expand(3, 16)
    return {"a0": expanded, "a1": torch.randn(9).unfold(0, 3, 1), "v0": expanded[0]}


def test_statements_never_write_into_an_input_whose_elements_overlap():
    writes = []
    for seed in range(200):
        for template in ("t_inplace", "t_setitem", "t_scatter", "t_out"):
            builder = builder_with(seed, **overlapping_inputs())
            builder.input_names = ["a0", "a1"]
            line = getattr(builder, template)()
            if line and not re.match(r"v\d+ = ", line):
                writes.append(line)
    assert writes == []


def test_statements_on_a_value_dependent_size_run_at_another_size():
    broken = []
    for seed in range(300):
        builder = TensorProgramBuilder(seed, "cpu")
        builder.calls = 1
        builder.input_lines = ["a0 = T.randn(6, 5)"]
        builder.input_names = ["a0"]
        builder.lines = ["v0 = torch.unique(a0)"]
        builder.env = builder.execute(builder.lines) or {}
        builder.counter = 1
        line = builder.statement()
        if line is None or not re.search(r"\bv0\b", line) or builder.execute(builder.lines + [line]) is None:
            continue
        if builder.execute(["v0 = torch.unique(a0)[1:]", line]) is None:
            broken.append(line)
    assert broken == []


def test_resized_variants_keep_a_working_backward():
    builder = TensorProgramBuilder(0, "cpu")
    builder.grad, builder.calls = True, 1
    builder.input_lines = [
        "a0 = T.randn(7, dtype=torch.float32, requires_grad=True)",
        "a5 = T.rand(1, 1, 1, 7).argsort(dim=0).narrow(0, 0, 1)",
        "a6 = T.randn(2, 1, 1, 7, dtype=torch.float32, requires_grad=True)[1:]",
        "a7 = T.randn(5, dtype=torch.float32, requires_grad=True)",
    ]
    builder.input_names = ["a0", "a5", "a6", "a7"]
    builder.lines = ["v0 = torch.pow(a0, 2)", "v1 = v0.view(1, -1, 1, 7)", "v1.scatter_(0, a5, a6)", "v2 = a7 * 2"]
    ret = "return v1, v2"
    variants = []
    for seed in range(40):
        builder.rng = random.Random(seed)
        builder.variant = builder.resized_inputs(ret)
        if builder.variant:
            variants.append(run_program(Program(builder.source(builder.lines, ret, final=True)), "cpu").error)
        builder.variant = []
    assert variants and set(variants) == {None}


STRUCTURE = ("t_branch", "t_choice", "t_loop", "t_scalar", "t_helper", "t_grad_mode")


def matrix_builder(seed: int, grad: bool) -> TensorProgramBuilder:
    builder = TensorProgramBuilder(seed, "cpu")
    builder.grad, builder.calls = grad, 1
    builder.input_lines = [f"a0 = T.randn(3, 4, requires_grad={grad})"]
    builder.input_names = ["a0"]
    builder.input_counter = 1
    builder.env = builder.execute([]) or {}
    return builder


@pytest.mark.parametrize("template", STRUCTURE)
def test_every_control_flow_statement_runs_on_a_matrix(template):
    failed = []
    for seed in range(60):
        builder = matrix_builder(seed, grad=seed % 2 == 0)
        line = getattr(builder, template)()
        if line is None or builder.execute([line], exact=True) is None:
            failed.append((line, builder.last_error))
    assert failed == []


def test_generated_programs_hold_branches_loops_helpers_and_grad_modes():
    sources = "\n".join(generate("tensor", seed, "cpu").source for seed in range(150))
    for construct in ("    if ", "    for ", "    while ", "torch.cond(", "torch.where(", ".item()", "    def h"):
        assert construct in sources, construct
    assert "with torch.no_grad()" in sources and "with torch.inference_mode()" in sources


def test_torch_cond_statements_run_uncompiled_with_their_backward():
    builder = matrix_builder(0, grad=True)
    builder.lines = ["v0 = torch.cond(a0.sum() > 0, lambda a: a.sin(), lambda a: a * a, (a0,))", "v0.mul_(2)"]
    program = Program(builder.source(builder.lines, "return v0,", final=True))
    assert run_program(program, "cpu").error is None


def module_seeds(count: int) -> list[int]:
    return [seed for seed in range(400) if TensorProgramBuilder(seed, "cpu").parts is not None][:count]


def test_every_module_statement_runs_on_a_batch_of_images():
    failed = []
    for seed in range(80):
        builder = TensorProgramBuilder(seed, "cpu")
        builder.parts = ModuleParts(training=seed % 2 == 0)
        builder.dtype, builder.calls = torch.float32, 1
        builder.input_lines = ["a0 = T.randn(2, 3, 4, 5, requires_grad=True)"]
        builder.input_names, builder.input_counter = ["a0"], 1
        builder.env = builder.execute([]) or {}
        line = module_statement(builder, builder.parts)
        if line is not None and builder.execute([line]) is None:
            failed.append((line, builder.parts.lines[-1], builder.last_error))
    assert failed == []


def test_module_programs_test_a_model_with_parameters_and_observe_its_state_and_grads():
    sources = [generate("tensor", seed, "cpu").source for seed in module_seeds(6)]
    assert all("class Model(torch.nn.Module):" in s and "def build():" in s for s in sources)
    assert all("model.state_dict()" in s for s in sources)
    assert any('{"grads": T.snap([p.grad for p in model.parameters()])}' in s for s in sources)
    assert any("torch.nn.Linear(" in s or "torch.nn.Conv" in s or "torch.nn.BatchNorm" in s for s in sources)


def test_module_programs_start_from_an_input_that_a_layer_accepts():
    empty = []
    for seed in range(400):
        builder = TensorProgramBuilder(seed, "cpu")
        if builder.parts is not None:
            builder.initial_inputs()
            first = (builder.execute([]) or {})["a0"]
            if not (first.dim() and first.numel()):
                empty.append((seed, tuple(first.shape)))
    assert empty == []


def test_a_module_program_that_returns_a_view_of_an_input_runs_without_grad():
    builder = matrix_builder(0, grad=True)
    builder.parts = ModuleParts(training=False, lines=["self.w1 = torch.nn.Parameter(torch.randn(4))"])
    builder.lines = ["v0 = a0 * m.w1", "v1 = a0.view(-1)"]
    program = Program(builder.source(builder.lines, "return v0, v1", final=True))
    assert run_program(program, "cpu").error is None
    assert run_program(program, "cpu", inference=True).error is None


def test_module_programs_agree_with_dynamo_uncompiled():
    statuses = [
        check_program(generate("tensor", seed, "cpu"), "cpu", resolve_configs(["eager"], "cpu")).status
        for seed in module_seeds(3)
    ]
    assert statuses == ["ok"] * 3


@pytest.mark.parametrize("template", ("t_integer", "t_factory", "t_complex"))
def test_every_value_statement_runs_on_integer_float_and_complex_inputs(template):
    failed = []
    for seed in range(60):
        builder = TensorProgramBuilder(seed, "cpu")
        builder.grad, builder.calls, builder.profile = False, 1, None
        builder.input_lines = [
            "a0 = T.randint(-4, 5, 3, 4, dtype=torch.int8)",
            "a1 = T.randn(3, 4)",
            "a2 = T.randn(3, 4, dtype=torch.complex64)",
        ]
        builder.input_names, builder.input_counter = ["a0", "a1", "a2"], 3
        builder.env = builder.execute([]) or {}
        line = getattr(builder, template)()
        if line is None or builder.execute([line]) is None:
            failed.append((line, builder.last_error))
    assert failed == []


def test_programs_name_their_value_profile():
    sources = "\n".join(generate("tensor", seed, "cpu").source for seed in range(200))
    for profile in ("special", "limits", "subnormal", "negative_zero"):
        assert f"profile='{profile}'" in sources, profile


def test_integer_values_that_near_their_limits_are_rejected_without_the_limits_profile():
    builder = TensorProgramBuilder(0, "cpu")
    builder.profile = None
    assert builder.acceptable({"v0": torch.tensor([30], dtype=torch.int8)})
    assert not builder.acceptable({"v0": torch.tensor([100], dtype=torch.int8)})
    builder.profile = "limits"
    assert builder.acceptable({"a0": torch.tensor([65000.0], dtype=torch.float16)})
    assert not builder.acceptable({"v0": torch.tensor([float("inf")], dtype=torch.float16)})


def test_a_few_programs_hold_a_large_input():
    seeds = [seed for seed in range(300) if TensorProgramBuilder(seed, "cpu").large][:2]
    assert seeds
    for seed in seeds:
        program = generate("tensor", seed, "cpu")
        assert "VARIANTS" not in program.source
        assert run_program(program, "cpu").error is None
        assert any(s in program.source for s in ("4097", "131073", "10240", "2049", "513", "8193", "1025"))


def test_module_statements_are_checked_over_the_extra_call_of_the_scenario():
    builder = TensorProgramBuilder(0, "cpu")
    builder.parts = ModuleParts(training=False, lines=["self.emb1 = torch.nn.Embedding(3, 2)"])
    builder.dtype, builder.calls, builder.grad = torch.float32, 1, False
    builder.input_lines = ["a0 = T.randint(0, 3, 4)"]
    builder.input_names, builder.input_counter = ["a0"], 1
    assert builder.execute(["v0 = m.emb1(a0)"]) is not None
    assert builder.execute(["v0 = m.emb1(a0)", "a0.add_(3)"]) is None


def test_configs_leave_out_only_the_configurations_that_the_preflight_of_the_run_named(monkeypatch):
    optional = ("inductor-cpp-wrapper", "inductor-max-autotune")

    def picks(seed):
        builder = TensorProgramBuilder(seed, "cuda")
        builder.random_ops, builder.calls, builder.parts, builder.grad = False, 1, None, True
        return builder.configs()

    before = [picks(seed) for seed in range(300)]
    assert all(any(name in c for c in before) for name in optional)
    monkeypatch.setenv(UNAVAILABLE_VARIABLE, ",".join(f"cuda:{name}" for name in optional))
    assert [picks(seed) for seed in range(300)] == [[n for n in c if n not in optional] for c in before]
