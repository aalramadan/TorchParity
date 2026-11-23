<div align="center">

# TorchParity

**Find the programs where `torch.compile` returns different results from eager PyTorch.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License GPL v3](https://img.shields.io/badge/license-GPL%20v3-blue)](LICENSE)

</div>

TorchParity generates small PyTorch programs, runs each one eagerly and under `torch.compile`, and reports every output, gradient, input mutation, or Python value that differs. A float64 run of the same program decides whether a numeric difference counts as a bug. Each finding shrinks to a short script that runs on its own.

## ✨ Highlights

| Feature | Description |
|---|---|
| 🧪 Two program generators | Tensor programs with views, in-place operations, `out=`, scatters, aliased and strided inputs, empty and 5-D tensors, and resized second calls, and Python programs that mix built-ins, containers, classes, exceptions, closures, and state across calls with a tensor |
| ⚖️ Float64 judge | A compiled value counts as wrong only when its error against float64 exceeds three times the eager error, the rule of PyTorch's own accuracy checks |
| 🔍 Beyond outputs | Inputs changed in place, gradients, the aliases between outputs and inputs, and the Python state that the program changes |
| ✂️ Reduction | Each finding shrinks to a few statements, with its random inputs replaced by literal values |
| 🧭 Triage | The first backend that shows the difference (Dynamo, AOTAutograd, decompositions, or Inductor), the other device, and other PyTorch builds |
| ✅ Known bugs | 20 programs from fixed PyTorch issues, of which TorchParity flags 17 on the release before their fix |

## 📦 Installation

```bash
git clone https://github.com/aalramadan/TorchParity.git
cd TorchParity
pip install .
```

TorchParity runs with the installed PyTorch, version 2.14 or later. The known-bug checks below cover 2.14.1, 2.15.0, and a nightly build. The tensor programs run on the GPU when PyTorch has CUDA. Without CUDA, the tensor programs run on the CPU.

## 🚀 Quick Start

Generate and check Python programs for ten minutes, shrink each finding to a short program with a standalone script, and list the findings in groups.

```bash
torchparity fuzz --family python --out runs/python --minutes 10 --workers 4
torchparity reduce runs/python
torchparity groups runs/python
```

A second `fuzz` into the same folder continues after the last seed of the first run.

A run of twelve minutes with five workers on PyTorch 2.15.0 ended with this line.

```
done 30036 programs: ok 29941, error 61, mismatch 23, invalid 10, crash 1
```

Shrinking the 84 findings of that run took 13 minutes with four workers. The `groups` command then lists them in 28 groups.

> [!TIP]
> The Python family needs no GPU and checks about 2,500 programs a minute with five workers. The tensor family compiles each program with Inductor and checks about 80 programs a minute with three workers.

## 🔬 Checking One Program

A program is a Python file with a function `fn` and a function `inputs(T)` that builds its arguments. `T` draws every tensor from a fixed seed and hands the float64 run the same values.

```python
import torch


def fn(x, n):
    return x + 1, format(n, "b"), format(2.5, ".2e")


def inputs(T):
    return T.randn(3), 10
```

```bash
torchparity check examples/format_spec.py --configs eager
```

```
mismatch on cpu in 2.6 s
  eager        [0]['out'][1]      python     eager '1010', compiled '10'
  eager        [0]['out'][2]      python     eager '2.50e+00', compiled '2.5'
```

The path `[0]['out'][1]` names the second output of the first call. A program can also define `scenario(f, T)` to call the function several times and change Python state between the calls.

## ✅ Known Bugs

`torchparity validate` checks the programs of 20 silent wrong-result issues that PyTorch fixed between August and November 2026. Each program follows the reproducer of its issue.

| PyTorch build | Programs flagged |
|---|---|
| 2.14.1 | 17 of 20 |
| 2.15.0 | 8 of 20 |
| Nightly of 2026-11-22 | 2 of 20 |

Of the three that TorchParity misses, one differs by a single unit in the last place, below the float16 tolerance, one does not reproduce on the GPU of the test machine, and one has no tensor operation to compile. The program of #205697 depends on the timing of a race. One of two earlier checks missed that race.

## 📋 Commands

| Command | What it does |
|---|---|
| `fuzz` | Generates and checks programs of one family for a number of minutes and saves each finding |
| `check` | Checks one program file under the chosen configurations |
| `reduce` | Shrinks each finding of a run to a short program and writes a standalone script beside it |
| `groups` | Lists the reduced findings of a run by configuration, kind of difference, and the calls of the reduced program |
| `triage` | Repeats the first finding of each group, finds the first backend that shows it, and reruns it on other builds |
| `validate` | Checks the programs of fixed PyTorch issues under the installed PyTorch |
| `summary` | Counts the outcomes of a run |

## ⚙️ How It Works

Every step is static and runs on the local machine.

1. `cli.py` reads the command and its options.
2. `fuzz.py` hands out the seeds of a campaign, continues an earlier run in the same folder, and saves each finding, error, and crash.
3. `pool.py` runs the checks in worker processes with a timeout and restarts a worker after a crash, a CUDA error, or a large memory footprint.
4. `worker.py` generates or loads the program of a job and checks that program.
5. `generators/tensor_programs.py` grows a tensor program statement by statement and keeps a statement only if it runs eagerly on the CPU in every call of the program.
6. `generators/python_semantics.py` grows a function over Python values and a tensor, with a scenario that changes state between calls.
7. `program.py` loads a program as a fresh module for each run and picks the function or the model to compile.
8. `tensors.py` draws the inputs from a fixed seed and copies each observed value.
9. `configs.py` defines the configurations of `torch.compile`.
10. `reference.py` records the casts and the random draws of the eager run and runs the program in float64 with the same casts.
11. `execute.py` runs a program eagerly twice, in float64, and under each configuration.
12. `observe.py` flattens each run into paths and values.
13. `compare.py` judges each compiled value against the eager and float64 values.
14. `reduce.py` shrinks a finding to a few statements with literal inputs.
15. `findings.py` reduces and groups the findings of a run.
16. `triage.py` repeats a group, finds the first backend that shows it, and reruns it on the other device and other builds.
17. `report.py` writes the standalone script of a reduced finding.
18. `validation.py` checks the programs of fixed issues in `known/`.

## 📄 License

TorchParity is released under the GNU General Public License v3.0 or later. See [LICENSE](LICENSE).
