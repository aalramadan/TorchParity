import torch

from torchparity.output_views import output_views, shared_view


def test_a_view_from_the_start_of_a_later_output_belongs_to_that_output():
    base = torch.arange(12.0).reshape(6, 2)
    first = base.chunk(3, 0)[0]

    views = output_views([first, base, base + 1])

    assert views == [(1, [2, 2], [2, 1], 0), None, None]
    copies = [first.clone(), base.clone(), base + 1]
    restored = shared_view(copies, 0, views[0])
    assert restored.untyped_storage().data_ptr() == copies[1].untyped_storage().data_ptr()
    assert torch.equal(restored, first)


def test_an_output_with_other_values_than_its_view_stays_a_copy():
    base = torch.arange(4.0)
    wrong = base[:2] + 1
    assert shared_view([wrong, base], 0, (1, [2], [1], 0)) is wrong
