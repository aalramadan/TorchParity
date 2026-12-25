import torch._inductor.config

from torchparity.inductor_options import (
    MOST_OPTIONS,
    OPTIONS_CONFIG,
    SAFE_OPTIONS,
    draw_options,
    named_options,
    options_name,
    with_drawn_options,
    without_options,
)

ACCURACY = ("numerics", "strict", "fast_math", "precision", "unsafe", "random", "backend")


def test_the_same_seed_draws_the_same_options_and_other_seeds_reach_every_option():
    drawn = [draw_options(seed) for seed in range(1000)]
    assert drawn == [draw_options(seed) for seed in range(1000)]
    assert {len(options) for options in drawn} == set(range(1, MOST_OPTIONS + 1))
    assert {pair for options in drawn for pair in options} == {(n, v) for n, vs in SAFE_OPTIONS.items() for v in vs}


def test_every_safe_option_has_values_other_than_its_default_that_torch_compile_accepts():
    defaults = torch._inductor.config.get_config_copy()
    for name, values in SAFE_OPTIONS.items():
        assert defaults[name] not in values, name
        for value in values:
            torch.compile(abs, options={name: value})


def test_no_safe_option_changes_the_accuracy_or_the_compiler():
    assert [name for name in SAFE_OPTIONS if any(word in name for word in ACCURACY)] == []


def test_the_name_of_a_configuration_holds_its_options():
    options = (("cpp.simdlen", 1), ("memory_pool", "outputs"), ("use_dce", False))
    name = options_name(options)
    assert name == "inductor-options:cpp.simdlen=1+memory_pool=outputs+use_dce=False"
    assert named_options(name) == options and without_options(name) == OPTIONS_CONFIG


def test_a_name_without_well_formed_options_holds_none():
    for name in ("inductor", OPTIONS_CONFIG, "inductor-options:", "inductor-options:use_dce", "eager:use_dce=False"):
        assert named_options(name) is None


def test_only_the_configuration_that_draws_its_options_gets_them():
    named = "inductor-options:use_dce=False"
    names = with_drawn_options(["aot_eager", OPTIONS_CONFIG, named], 5)
    assert names == ["aot_eager", options_name(draw_options(5)), named]
