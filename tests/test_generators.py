import hashlib
import os
import subprocess
import sys
from pathlib import Path

from torchparity.check_program import check_program, run_program
from torchparity.compile_configs import resolve_configs
from torchparity.generators import generate


def test_the_same_seed_gives_the_same_program():
    for family in ("tensor", "python"):
        assert generate(family, 7, "cpu").source == generate(family, 7, "cpu").source


def test_a_tpu_seed_gives_the_program_of_the_cpu_and_names_the_tpu_only_for_torchtpu():
    on_cpu = [generate("tensor", seed, "cpu").source for seed in range(5)]
    assert any('DEVICE = "cpu"' in source for source in on_cpu)
    assert [generate("tensor", seed, "tpu").source for seed in range(5)] == on_cpu
    for_torchtpu = [generate("tensor", seed, "tpu", ["torchtpu"]).source for seed in range(5)]
    assert for_torchtpu == [source.replace('DEVICE = "cpu"', 'DEVICE = "tpu"') for source in on_cpu]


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
    assert statuses.count("ok") >= 15, statuses


def test_a_new_process_with_another_hash_seed_generates_the_same_programs():
    seeds = range(0, 600, 20)
    script = (
        "import hashlib, sys\n"
        "from torchparity.generators import generate\n"
        "for family in ('tensor', 'python'):\n"
        f"    for seed in {list(seeds)}:\n"
        "        print(hashlib.sha1(generate(family, seed, sys.argv[1]).source.encode()).hexdigest())\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": "12345", "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    for device in ("cpu", "cuda"):
        here = [
            hashlib.sha1(generate(family, seed, device).source.encode()).hexdigest()
            for family in ("tensor", "python")
            for seed in seeds
        ]
        found = subprocess.run(
            [sys.executable, "-c", script, device], env=env, capture_output=True, text=True, check=True
        ).stdout.split()
        assert found == here, device
