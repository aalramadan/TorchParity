from torchparity.compile_configs import CONFIGS, sampled_configs


def test_only_the_freezing_configuration_runs_without_grad():
    assert [c.name for c in CONFIGS.values() if c.inference] == ["inductor-freezing"]


def test_fuzzing_adds_compiled_autograd_to_a_small_share_of_programs():
    names = ["aot_eager", "inductor"]
    added = [seed for seed in range(4000) if sampled_configs(names, seed) != names]
    assert 120 < len(added) < 280
    assert sampled_configs(names, added[0]) == [*names, "inductor-compiled-autograd"]
    assert all(
        sampled_configs(["inductor-fallback-random"], seed) == ["inductor-fallback-random"] for seed in range(500)
    )


def test_new_configurations_are_known_by_name():
    assert CONFIGS["inductor-fullgraph"].fullgraph
    assert CONFIGS["inductor-compiled-autograd"].compiled_autograd
