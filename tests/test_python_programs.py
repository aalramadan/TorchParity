import pytest

from torchparity.found_bugs import TEMPLATES_VARIABLE
from torchparity.generators import python_programs
from torchparity.generators.python_programs import PythonProgramBuilder, _returnable, _value_kinds, generate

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


def test_templates_of_found_bugs_appear_only_when_their_bug_is_switched_on(monkeypatch):
    monkeypatch.delenv(TEMPLATES_VARIABLE, raising=False)
    assert not any("popitem()" in generate(seed, "cpu").source for seed in range(150))
    monkeypatch.setenv(TEMPLATES_VARIABLE, "popitem-second-call")
    assert any("popitem()" in generate(seed, "cpu").source for seed in range(150))
