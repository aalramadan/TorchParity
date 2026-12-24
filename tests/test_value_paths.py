import collections

import torch

from torchparity.tensor_inputs import TensorSnapshot, snapshot
from torchparity.value_paths import flatten


class Base:
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a


class Derived(Base):
    __slots__ = ("b",)

    def __init__(self, a, b):
        super().__init__(a)
        self.b = b


class Single:
    __slots__ = "a"

    def __init__(self, a):
        self.a = a


class Slotted:
    __slots__ = ("a", "b")

    def __init__(self, a, b):
        self.a = a
        self.b = b


def test_flatten_records_structure_and_leaves_in_order():
    leaves = flatten({"x": [1, (2.5, "s")], "t": torch.ones(2)})
    paths = [leaf.path for leaf in leaves]
    assert paths == ["", "['x']", "['x'][0]", "['x'][1]", "['x'][1][0]", "['x'][1][1]", "['t']"]
    assert leaves[-1].kind == "tensor"


def test_sets_compare_regardless_of_order():
    assert flatten({3, 1, 2})[0].value == flatten({1, 2, 3})[0].value


def test_namedtuples_keep_their_field_names():
    Pair = collections.namedtuple("Pair", "left right")
    paths = [leaf.path for leaf in flatten(Pair(1, 2))]
    assert paths == ["", ".left", ".right"]


def test_object_reprs_lose_addresses_and_program_module_names():
    class Thing:
        pass

    Thing.__module__ = "torchparity_program_12"
    Thing.__qualname__ = "Thing"
    text = flatten(Thing)[0].value
    assert "torchparity_program_12" not in text and "0x" not in text


def test_slotted_objects_flatten_their_slots():
    paths = [leaf.path for leaf in flatten(Slotted(1, "b"))]
    assert paths == ["", ".a", ".b"]


def test_flatten_reads_the_slots_of_base_classes():
    leaves = flatten(Derived(1, 2))
    assert [leaf.path for leaf in leaves] == ["", ".a", ".b"]
    assert [leaf.value for leaf in leaves[1:]] == [1, 2]


def test_flatten_reads_a_slot_given_as_one_string():
    assert [leaf.path for leaf in flatten(Single(1))] == ["", ".a"]


def test_flatten_keeps_address_like_text_in_string_keys_and_elements():
    paths = [leaf.path for leaf in flatten({"slot at 0x1": 1, "slot at 0x2": 2})]
    assert paths == ["", "['slot at 0x1']", "['slot at 0x2']"]
    assert flatten({"a at 0x1"})[0].value == ("set", ("'a at 0x1'",))


def test_flatten_copies_live_tensors():
    t = torch.zeros(2)
    leaf = flatten(t)[0]
    t.add_(1)
    assert isinstance(leaf.value, TensorSnapshot) and leaf.value.tensor.sum() == 0


def test_flatten_reads_each_element_and_the_bound_of_a_deque():
    t = torch.ones(2, requires_grad=True) * 2
    leaves = flatten(snapshot(collections.deque([t, 3], maxlen=4)))
    assert [leaf.path for leaf in leaves] == ["", "[0]", "[1]"]
    assert leaves[0].value == ("deque", 2, 4) and isinstance(leaves[1].value, TensorSnapshot)
