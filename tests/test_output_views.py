import torch

from torchparity.output_views import input_views, output_views, shared_view, view_of_input


def test_a_view_from_the_start_of_a_later_output_belongs_to_that_output():
    base = torch.arange(12.0).reshape(6, 2)
    first = base.chunk(3, 0)[0]

    views = output_views([first, base, base + 1])

    assert views == [(1, [2, 2], [2, 1], 0), None, None]
    copies = [first.clone(), base.clone(), base + 1]
    restored = shared_view(copies, 0, views[0])
    assert restored.untyped_storage().data_ptr() == copies[1].untyped_storage().data_ptr()
    assert torch.equal(restored, first)


def test_an_empty_part_of_another_output_shares_its_storage():
    base = torch.arange(12.0).reshape(6, 2)
    for empty in (base.narrow(0, 6, 0), base.narrow(1, 1, 0)):
        views = output_views([base, empty])
        copies = [base.clone(), empty.clone()]
        restored = shared_view(copies, 1, views[1])
        assert restored.shape == empty.shape
        assert restored.untyped_storage().data_ptr() == copies[0].untyped_storage().data_ptr()


def test_an_output_with_other_values_or_another_dtype_than_its_view_stays_a_copy():
    base = torch.arange(4.0)
    for wrong in (base[:2] + 1, base[:2].double()):
        assert shared_view([wrong, base], 0, (1, [2], [1], 0)) is wrong


def test_an_output_that_views_an_input_is_placed_from_the_start_of_that_input():
    traced = torch.arange(12.0).reshape(3, 4)[1:]
    part = traced.t()[2:]

    views = input_views([part, part + 1, traced], [torch.ones(2), traced])

    assert views == [(1, [2, 2], [1, 4], 2), None, (1, [2, 4], [4, 1], 0)]
    called = torch.arange(20.0).reshape(5, 4)[3:]
    restored = view_of_input([torch.ones(2), called], called.t()[2:].clone(), views[0])
    assert restored.untyped_storage().data_ptr() == called.untyped_storage().data_ptr()
    assert torch.equal(restored, called.t()[2:])


def test_an_input_that_a_graph_returns_as_it_is_stays_the_same_tensor():
    x = torch.arange(4.0)
    assert view_of_input([x], x.clone(), (0, [4], [1], 0)) is x
    wrong = x + 1
    assert view_of_input([x], wrong, (0, [4], [1], 0)) is wrong


def test_an_output_that_lost_the_sign_of_a_zero_stays_a_copy():
    for dtype in (torch.float32, torch.complex64):
        base = torch.tensor([-0.0, 1.0], dtype=dtype)
        wrong = torch.tensor([0.0, 1.0], dtype=dtype)
        assert view_of_input([base], wrong, (0, [2], [1], 0)) is wrong
        assert view_of_input([base], base.clone(), (0, [2], [1], 0)) is base
