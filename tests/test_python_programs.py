import random
import re

import pytest

from torchparity.found_bugs import TEMPLATES_VARIABLE
from torchparity.generators import python_programs
from torchparity.generators.python_programs import (
    PythonProgramBuilder,
    SourceValue,
    _returnable,
    _value_kinds,
    generate,
)

TEMPLATES = (
    python_programs.INT_EXPR
    + python_programs.FLOAT_EXPR
    + python_programs.BOOL_EXPR
    + python_programs.STR_EXPR
    + python_programs.LIST_EXPR
    + python_programs.DICT_EXPR
    + python_programs.SET_EXPR
    + python_programs.TUPLE_EXPR
    + python_programs.OBJECT_EXPR
    + python_programs.MUTATE
    + python_programs.BLOCKS
    + python_programs.TENSOR
)


def helpers() -> dict:
    namespace: dict = {}
    exec(python_programs.HEADER + python_programs.HELPERS, namespace)
    return namespace


def test_every_template_fills_within_a_few_hundred_seeds():
    unfilled = set(TEMPLATES)
    for seed in range(300):
        builder = PythonProgramBuilder(seed)
        builder.build()
        unfilled = {template for template in unfilled if builder.fill(template) is None}
        if not unfilled:
            break
    assert sorted(unfilled) == []


def test_two_int_placeholders_pick_two_ints():
    builder = PythonProgramBuilder(0)
    builder.env = {"count_": 3, "n0": 5}
    assert builder.fill("$a + $b") in ("count_ + n0", "n0 + count_")


def test_the_fields_of_a_pair_are_added_only_where_both_are_ints():
    namespace = helpers()
    builder = PythonProgramBuilder(0)
    template = next(t for t in python_programs.INT_EXPR if ".left + " in t)
    builder.env = {"couple_": namespace["Pair"](1, "p")}
    assert builder.fill(template) is None
    builder.env["n0"] = namespace["Pair"](1, 2)
    assert builder.fill(template) == "n0.left + n0.right"


def test_programs_return_every_value_that_can_be_returned():
    missed = []
    for seed in range(100):
        builder = PythonProgramBuilder(seed)
        returned = builder.build().source.split("    return x + 1, (")[1].split("\n")[0]
        names = [name for name, value in builder.env.items() if name.startswith("n") and _returnable(value)]
        missed += [(seed, name) for name in names if not re.search(rf"\b{name}\b", returned)]
    assert missed == []


def test_an_empty_set_has_only_the_set_kind():
    assert _value_kinds(set()) == {"set"}


def test_sets_of_ints_reach_no_template_that_iterates_them():
    assert _value_kinds({3, 1, 2}) == {"set"}
    assert _value_kinds(frozenset({3, 1, 2})) == {"set", "hashable"}


def test_kinds_of_a_set_that_cannot_sort_its_elements():
    namespace = helpers()
    assert _value_kinds(namespace["MySet"]([1, namespace["SubBox"](2)])) == {"set"}


def test_a_set_that_cannot_sort_its_elements_is_returnable():
    namespace = helpers()
    assert _returnable(namespace["MySet"]([1, namespace["Pair"](0, "p")]))


def test_helper_objects_repr_without_an_address():
    namespace = helpers()
    for value in (namespace["Slotted"](1, "a"), namespace["Tracker"](), namespace["WithMeter"](2)):
        assert " at 0x" not in repr(value)


def test_functions_are_no_values_of_any_kind():
    def local():
        return 1

    assert _value_kinds(local) == set()
    assert _value_kinds(lambda: 1) == set()


@pytest.mark.parametrize(
    "line",
    ["nums_ *= 8", "data['name'] = data['name'] * 8", "data['t'] = torch.cat([data.get('t', x)] * 8)"],
)
def test_a_statement_whose_values_grow_across_calls_is_rejected(line):
    builder = PythonProgramBuilder(0)
    builder.data = {"nums": [1, 2, 3], "name": "abc"}
    bindings = ["nums_ = data['nums']"]
    assert builder.execute(bindings + ["n0 = len(nums_)"]) is not None
    assert builder.execute(bindings + [line]) is None


def test_no_template_puts_new_objects_into_a_list():
    assert not [template for template in TEMPLATES if "[Box(" in template]


def test_scenario_check_rejects_observations_that_the_check_cannot_flatten():
    builder = PythonProgramBuilder(0)
    builder.data = {"nums": [1, 2]}
    lines = ["nums_ = data['nums']", "n0 = MySet(nums_)", "n0.add((1, 'p'))"]
    assert not builder.scenario_runs(builder.source(lines, "return x, (n0,)", builder.scenario()))


def test_scenario_check_accepts_a_program_that_the_check_runs():
    builder = PythonProgramBuilder(0)
    builder.data = {"nums": [1, 2]}
    lines = ["nums_ = data['nums']", "n0 = MySet(nums_)", "n0.add(3)"]
    assert builder.scenario_runs(builder.source(lines, "return x, (n0,)", builder.scenario()))


def test_objects_and_iterators_are_in_scope_from_the_start():
    kinds = set()
    for seed in range(40):
        builder = PythonProgramBuilder(seed)
        builder.build()
        kinds |= {kind for value in builder.env.values() for kind in _value_kinds(value)}
    assert {"box", "point", "pair", "iter", "epochs"} <= kinds


def test_iterators_and_containers_that_hold_them_reach_no_template_that_prints_them():
    stream = iter([1, 2])
    assert _value_kinds(stream) == {"iter"}
    assert "any" not in _value_kinds({"stream": stream, "n": 1})
    assert "any" in _value_kinds({"n": 1})


def test_state_changes_reach_objects_and_iterators_that_the_caller_holds():
    builder = PythonProgramBuilder(0)
    builder.data = {"box": SourceValue("Box(1)", "box"), "stream": SourceValue("iter([1])", "iter")}
    options = set()
    for seed in range(30):
        builder.rng = random.Random(seed)
        options |= set(builder.state_changes())
    assert "data['box'].value = 7" in options and "data['stream'] = iter([5, 6])" in options


def test_make_data_builds_objects_and_iterators_from_code():
    builder = PythonProgramBuilder(0)
    builder.data = {"box": SourceValue("Box(1)", "box"), "stream": SourceValue("iter([1, 2])", "iter")}
    source = builder.source(["box_ = data['box']", "n0 = next(data['stream'])"], "return x, (n0,)", builder.scenario())
    assert "return {'box': Box(1), 'stream': iter([1, 2])}" in source
    assert builder.scenario_runs(source)


def test_a_closure_default_repeats_a_string_only_a_few_times_when_the_int_in_scope_is_large():
    template = next(block for block in python_programs.BLOCKS if block.startswith("def g(v, k="))
    code = template.replace("$nums", "nums").replace("$a", "big").replace("$n", "n0")
    namespace = {"big": 10**20, "nums": [3, "ab"]}
    exec(code, namespace)
    assert all(len(value) < 100 for value in namespace["n0"] if isinstance(value, str))


def test_templates_of_found_bugs_appear_only_when_their_bug_is_switched_on(monkeypatch):
    monkeypatch.delenv(TEMPLATES_VARIABLE, raising=False)
    assert not any("popitem()" in generate(seed, "cpu").source for seed in range(150))
    monkeypatch.setenv(TEMPLATES_VARIABLE, "popitem-second-call")
    assert any("popitem()" in generate(seed, "cpu").source for seed in range(150))
