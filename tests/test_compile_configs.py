from torchparity.compile_configs import CONFIGS


def test_only_the_freezing_configuration_runs_without_grad():
    assert [c.name for c in CONFIGS.values() if c.inference] == ["inductor-freezing"]
