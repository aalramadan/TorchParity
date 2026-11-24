# TorchParity

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License GPL v3](https://img.shields.io/badge/license-GPL%20v3-blue)](LICENSE)

Find the PyTorch programs whose results change under `torch.compile`.

## 🔎 What It Does

`torch.compile` makes PyTorch code faster in two stages. First, it captures the Python code of a function, a stage that PyTorch calls Dynamo. Second, a compiler such as Inductor, the default, turns the captured tensor operations into faster code for the CPU or the GPU. The compiled function should return the same results as the original function. A bug in either stage can change a result without any warning, since the program still runs without an error.

TorchParity searches for such bugs automatically in four steps.

1. It generates thousands of small random PyTorch programs.
2. It runs each program twice on the same inputs, once as written and once through `torch.compile`.
3. It compares the returned values, the gradients that `backward()` computes for training, the tensors that the program changes in place, and the Python values that the program changes, such as a list that it appends to.
4. It shrinks each program whose results differ to a short standalone script that shows the bug.

Floating-point numbers need extra care. PyTorch tensors hold float32 values by default, with about seven decimal digits. Each addition rounds its result, therefore a compiler that adds the same numbers in another order can change the last digits of a result without any bug. TorchParity also runs each program in float64, which keeps about 16 decimal digits, and treats this run as the correct result. A compiled result counts as a bug only when its error against float64 exceeds three times the error of the uncompiled result plus a small allowance. For example, if the uncompiled float32 result is off by 0.00002, the compiled result counts as a bug only when it is off by more than 0.00007, three times 0.00002 plus the allowance of 0.00001.

One bug that TorchParity found in its random programs shows the problem. `format(10, "b")` returns the binary digits `'1010'` in plain Python. Inside a function under `torch.compile` on PyTorch 2.15.0, the same call returns `'10'`. This bug sits in Dynamo, the stage that captures Python code.

## ✨ Highlights

| Feature | Description |
|---|---|
| 🧪 Generators | Random programs of tensor operations and of plain Python code |
| ⚖️ Float64 Reference | A float64 run that separates real bugs from normal rounding differences |
| 🔍 Comparison | Return values, gradients, tensors changed in place, outputs that share memory with inputs, and Python values |
| ✂️ Shrinking | Each bug shrunk to a short standalone script |
| 🧭 Triage | The stage of `torch.compile` behind each group of bugs, rerun on other PyTorch versions |
| ✅ Track Record | 17 of 20 fixed PyTorch bugs caught on PyTorch 2.14.1, each replayed from its bug report |

## 📦 Installation

```bash
git clone https://github.com/aalramadan/TorchParity.git
cd TorchParity
pip install .
```

TorchParity needs Python 3.11 or later and PyTorch 2.14 or later. `pip install .` also installs PyTorch when it is missing. The section Tested on Real PyTorch Bugs covers PyTorch 2.14.1, 2.15.0, and a nightly build. The tensor programs run on the GPU when PyTorch can use an NVIDIA GPU through CUDA and on the CPU otherwise.

## 🚀 Quick Start

The quickest first run looks for bugs of `torch.compile` with programs of plain Python code. These programs need no GPU. With five worker processes, TorchParity checks about 2,500 of them a minute, compared with about 80 tensor programs a minute with three worker processes, since Inductor compiles each tensor program.

```bash
torchparity fuzz --family python --out runs/python --minutes 10 --workers 4
torchparity reduce runs/python
torchparity groups runs/python
```

- `fuzz` generates and checks programs for ten minutes. `--family python` picks the Python programs, while `--family tensor`, the default, picks the tensor programs. `--workers 4` starts four worker processes that check programs at the same time. `fuzz` saves each program whose results differ or that makes `torch.compile` raise an error, crash, or run past its time limit. Another `fuzz` into the same folder continues with the seed after the last one checked.
- `reduce` shrinks each saved program to a short script.
- `groups` groups the shrunk programs that share a configuration, a kind of difference, and the PyTorch calls of the script, since such programs likely show the same bug.

A run of the Python programs for twelve minutes with five worker processes on PyTorch 2.15.0 ended with this line.

```
done 30036 programs: ok 29941, error 61, mismatch 23, invalid 10, crash 1
```

Each count of that line stands for one outcome.

| Count | Programs | Meaning |
|---|---|---|
| ok | 29,941 | The same results with and without `torch.compile` |
| error | 61 | `torch.compile` raised an error on a program that runs without compilation, a bug that TorchParity also saves |
| mismatch | 23 | Different results with and without `torch.compile`, the bugs that TorchParity looks for first |
| invalid | 10 | The program failed even without compilation, a failure outside the compiler |
| crash | 1 | The worker process ended abruptly during the check, as from a segmentation fault |
| total | 30,036 | Every program of the run |

The 84 errors and mismatches of that run shrank to short scripts in 13 minutes with four worker processes. The `groups` command then sorted the scripts into 28 groups, each likely a separate bug.

## 🔬 Usage

TorchParity can also check a program file that you write. A program file is a Python file with two functions. `fn` is the code under test. `inputs(T)` returns the arguments of `fn`. `T` is a tensor factory that TorchParity passes in. Its call `T.randn(3)` returns three random numbers from a fixed seed. Every run therefore gets the same inputs. The file `examples/format_spec.py` holds the `format` example of What It Does.

```python
def fn(x, n):
    return x + 1, format(n, "b"), format(2.5, ".2e")


def inputs(T):
    return T.randn(3), 10
```

The `check` command runs the program with and without `torch.compile`. It prints a verdict line with the device and the time, then one line per difference.

```bash
torchparity check examples/format_spec.py --configs inductor
```

```
mismatch on cpu in 5.2 s
  inductor     [0]['out'][1]      python     uncompiled '1010', compiled '10'
  inductor     [0]['out'][2]      python     uncompiled '2.50e+00', compiled '2.5'
```

Each line gives the configuration, the path of the value, the kind of difference, and the two values. A configuration is one way to call `torch.compile`, such as `inductor` for its default compiler or `aot_eager` to stop before Inductor. Without `--configs`, `check` runs `aot_eager` and `inductor`. The path `[0]['out'][1]` points to the second output of the first call, since counting starts at zero. The kind `python` marks a difference in a plain Python value. The next line shows another incorrect value, for the format `.2e`.

A program file may also define `scenario(f, T)` for bugs that appear only on a later call. TorchParity passes `fn` as `f`, once compiled and once not, and the scenario may call `f` several times and change Python values between the calls.

## ✅ Tested on Real PyTorch Bugs

Twenty bugs that PyTorch fixed between August and November 2026 serve as a test of TorchParity. Each bug made `torch.compile` return an incorrect result in its GitHub issue. TorchParity keeps one short program per bug in `src/torchparity/fixed_issues/`, modeled on the example of the issue. The `validate` command runs the 20 programs under the installed PyTorch and reports the programs whose results differ with and without `torch.compile`.

| PyTorch version | Bugs that TorchParity still finds |
|---|---|
| 2.14.1, before all 20 fixes | 17 of 20 |
| 2.15.0 | 8 of 20 |
| Nightly build of 2026-11-22 | 2 of 20 |

The counts fall because the later versions contain the fixes. Of the 17 bugs found on 2.14.1, nine no longer show on 2.15.0. On the nightly build, 15 of the 17 no longer show. One of the 17, [#205697](https://github.com/pytorch/pytorch/issues/205697), depends on the timing of work on the GPU. Its program showed the bug on 2.14.1 and 2.15.0 in the runs of the table but in only one of two earlier runs.

TorchParity misses three of the 20 bugs on 2.14.1. The first bug changes a float16 result by the smallest step that float16 can hold, less than the allowance of TorchParity. The second bug does not appear on the GPU used for these tests. The program of the third bug has no tensor operation, therefore `torch.compile` runs its function unchanged. The `format` example contains `x + 1` for this reason.

## 📋 Commands

| Command | What it does |
|---|---|
| `fuzz` | Generates and checks programs for a set time and saves each program that shows a bug |
| `check` | Runs one program file with and without `torch.compile` and lists each difference |
| `reduce` | Reduces each saved program of a run to a short script |
| `groups` | Groups the shrunk programs of a run that likely show the same bug |
| `triage` | Finds the stage of `torch.compile` behind each group and reruns the group on other PyTorch versions given with `--build` |
| `validate` | Runs the programs of the 20 fixed PyTorch bugs |
| `summary` | Counts the outcomes of a run |

## 📄 License

TorchParity is released under the GNU General Public License v3.0 or later. See [LICENSE](LICENSE).
