from torchparity.check_program import check_program, run_program
from torchparity.compile_configs import resolve_configs
from torchparity.generators import generate


def test_the_same_seed_gives_the_same_program():
    for family in ("tensor", "python"):
        assert generate(family, 7, "cpu").source == generate(family, 7, "cpu").source


def test_different_seeds_give_different_programs():
    sources = {generate("tensor", seed, "cpu").source for seed in range(5)}
    assert len(sources) == 5


def test_tensor_programs_run_eagerly():
    failures = [seed for seed in range(15) if run_program(generate("tensor", seed, "cpu"), "cpu").leaves is None]
    assert len(failures) <= 1, failures


def test_python_programs_run_eagerly_and_name_their_configurations():
    for seed in range(15):
        program = generate("python", seed, "cpu")
        assert program.meta["configs"][0] == "eager"
        assert run_program(program, "cpu").leaves is not None, seed


def test_python_programs_agree_with_dynamo_on_most_seeds():
    statuses = [
        check_program(generate("python", seed, "cpu"), "cpu", resolve_configs(["eager"], "cpu")).status
        for seed in range(20)
    ]
    assert statuses.count("ok") + statuses.count("not-compiled") >= 15, statuses
