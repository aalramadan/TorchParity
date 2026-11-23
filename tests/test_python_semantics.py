import pytest

from torchparity.generators import python_semantics
from torchparity.generators.python_semantics import PythonBuilder, _kinds, _returnable

TEMPLATES = (
    python_semantics.INT_EXPR
    + python_semantics.FLOAT_EXPR
    + python_semantics.BOOL_EXPR
    + python_semantics.STR_EXPR
    + python_semantics.LIST_EXPR
    + python_semantics.DICT_EXPR
    + python_semantics.SET_EXPR
    + python_semantics.TUPLE_EXPR
    + python_semantics.OBJECT_EXPR
    + python_semantics.MUTATE
    + python_semantics.BLOCKS
    + python_semantics.TENSOR
)


def helpers() -> dict:
    namespace: dict = {}
    exec(python_semantics.HEADER + python_semantics.HELPERS, namespace)
    return namespace


def test_every_template_fills_within_a_few_hundred_seeds():
    unfilled = set(TEMPLATES)
    for seed in range(300):
        builder = PythonBuilder(seed)
        builder.build()
        unfilled = {template for template in unfilled if builder.fill(template) is None}
        if not unfilled:
            break
    assert sorted(unfilled) == []


def test_two_int_placeholders_pick_two_ints():
    builder = PythonBuilder(0)
    builder.env = {"count_": 3, "n0": 5}
    assert builder.fill("$a + $b") in ("count_ + n0", "n0 + count_")


def test_an_empty_set_has_only_the_set_kind():
    assert _kinds(set()) == {"set"}


def test_sets_of_ints_reach_no_template_that_iterates_them():
    assert _kinds({3, 1, 2}) == {"set"}
    assert _kinds(frozenset({3, 1, 2})) == {"set", "hashable"}


def test_kinds_of_a_set_that_cannot_sort_its_elements():
    namespace = helpers()
    assert _kinds(namespace["MySet"]([1, namespace["SubBox"](2)])) == {"set"}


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

    assert _kinds(local) == set()
    assert _kinds(lambda: 1) == set()


@pytest.mark.parametrize(
    "line",
    ["nums_ *= 8", "data['name'] = data['name'] * 8", "data['t'] = torch.cat([data.get('t', x)] * 8)"],
)
def test_a_statement_whose_values_grow_across_calls_is_rejected(line):
    builder = PythonBuilder(0)
    builder.data = {"nums": [1, 2, 3], "name": "abc"}
    bindings = ["nums_ = data['nums']"]
    assert builder.execute(bindings + ["n0 = len(nums_)"]) is not None
    assert builder.execute(bindings + [line]) is None


def test_no_template_puts_new_objects_into_a_list():
    assert not [template for template in TEMPLATES if "[Box(" in template]
