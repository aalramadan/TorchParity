# TorchParity

[![Tests](https://github.com/aalramadan/TorchParity/actions/workflows/tests.yml/badge.svg)](https://github.com/aalramadan/TorchParity/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License GPL v3](https://img.shields.io/badge/license-GPL%20v3-blue)](LICENSE)

Find the PyTorch programs whose results change under `torch.compile`.

## 🔎 What It Does

`torch.compile` makes PyTorch code faster in two stages. First, it captures the Python code of a function, a stage that PyTorch calls Dynamo. Second, a compiler such as Inductor, the default, turns the captured tensor operations into faster code for the CPU or the GPU. The compiled function should return the same results as the original function. A bug in either stage can change a result without any warning, since the program still runs without an error.

TorchParity searches for such bugs automatically in four steps.

1. It generates thousands of small random PyTorch programs.
2. It runs each program twice on the same inputs, once as written and once through `torch.compile`.
3. It compares the returned values, the gradients that `backward()` computes for training, the tensors and the Python values that the program changes, and the exceptions that it raises.
4. It shrinks each program whose results differ to a short standalone script that shows the bug.

Floating-point numbers need extra care. PyTorch tensors hold float32 values by default, with about seven decimal digits. Each addition rounds its result. Therefore, a compiler that adds the same numbers in another order can change the last digits of a result without any bug. TorchParity also runs each program in float64, which keeps about 16 decimal digits, and treats this run as the correct result. A compiled number counts as a bug only when its error against float64 is clearly larger than the errors of the uncompiled run. For example, take a tensor of float32 values near 1 whose uncompiled errors are about 0.000001. A compiled value then counts as a bug once its error exceeds about 0.000012.

One bug that TorchParity found in its random programs shows the problem. `format(10, "b")` returns the binary digits `'1010'` in plain Python. Inside a function under `torch.compile` on PyTorch 2.16.0, the same call returns `'10'`. This bug comes from Dynamo, the stage that captures Python code. The section Bugs Reported to PyTorch lists it with 11 others.

## ✨ Highlights

| Feature | Description |
|---|---|
| 🧪 Generators | Random programs of tensor operations, of `nn.Module` classes, and of plain Python code |
| ⚖️ Float64 Reference | A float64 run that separates real bugs from normal rounding differences |
| 🔍 Comparison | Return values, gradients, module state, exceptions, shared memory between tensors, and Python values |
| ✂️ Shrinking | Each bug shrunk to a short standalone script |
| 🧭 Triage | The stage of `torch.compile` behind each group of bugs, rerun on other PyTorch versions |
| 📝 Reports | A draft of the bug report for each group, with the script, its output, and the versions |
| 🔌 Other Compilers | OpenVINO and ONNX Runtime behind `torch.compile`, checked in the same way as Inductor |
| ✅ Track Record | 17 of 20 fixed PyTorch bugs caught on PyTorch 2.14.1, and 12 new bugs reported to PyTorch |

## 📦 Installation

```bash
git clone https://github.com/aalramadan/TorchParity.git
cd TorchParity
pip install .
```

TorchParity needs Python 3.11 or later and PyTorch 2.14 or later. Inductor also compiles C++ code for the CPU, which needs `g++` and the header files of Python. On Debian and Ubuntu, `sudo apt install g++ python3-dev` installs the two packages. `pip install .` also installs PyTorch when it is missing. The tensor programs run on the GPU when PyTorch can use an NVIDIA GPU through CUDA and on the CPU otherwise. The checks of other compilers need their packages, which `pip install ".[openvino]"`, `".[onnxruntime]"`, `".[tvm]"`, `".[iree]"`, and `".[halide]"` add.

### 🐳 Docker

```bash
docker build -t torchparity .
docker run --rm -v "$PWD:/work" torchparity run --family python --out runs/python --minutes 10
```

The image runs PyTorch on the CPU. For an NVIDIA GPU, build it with `--build-arg TORCH_INDEX=https://pypi.org/simple` and add `--gpus all` to `docker run`, which needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

## 🚀 Quick Start

The quickest first run looks for bugs of `torch.compile` with programs of plain Python code. These programs need no GPU.

```bash
torchparity run --family python --out runs/python --minutes 5
```

The command takes four steps.

1. It generates and checks programs for five minutes with four worker processes. `--family python` picks the Python programs, while `--family tensor`, the default, picks the tensor programs.
2. It shrinks the programs that show a difference to short scripts.
3. It groups the scripts that likely show the same bug and sets apart the bugs that TorchParity found before.
4. It names the command that writes a bug report for each new group.

A run on a laptop with PyTorch 2.16.0 printed these lines, among others.

```
done 7536 programs: ok 7327, not-compiled 195, error 10, mismatch 4
5 new groups; each command below writes the report of one:
    2  Dynamo error KeyError: '<name>' (in program:fn)
       torchparity report runs/python/errors/python-cpu-1541
    1  Dynamo signed-zero frexp
       torchparity report runs/python/findings/python-cpu-169
```

The first line counts the programs by result. `ok` stands for equal results, `mismatch` for different results, and `error` for an exception under `torch.compile` alone. A `not-compiled` program gave `torch.compile` nothing to compile. Each group starts with its number of programs, the stage behind the bug, and the kind of difference. In the last group, `math.frexp()` returned `0.0` under `torch.compile` in place of `-0.0`.

The `report` command saves `report.md`, a draft of the bug report, and `repro.py`, a script that shows the bug without TorchParity. Run the script with `PYTHONHASHSEED=0 python repro.py`, since the fixed seed gives sets the same order in every run. Please search the [issues of PyTorch](https://github.com/pytorch/pytorch/issues) for the bug before you file a report.

`torchparity fuzz`, `reduce`, `groups`, and `triage` run the steps one by one. Ctrl+C stops a run without losing its results. The same command then continues with new programs.

## 🔬 Usage

TorchParity can also check a program file that you write. A program file is a Python file with two functions. `fn` is the code under test. `inputs(T)` returns the arguments of `fn`. `T` is a tensor factory that TorchParity passes in. Its call `T.randn(3)` returns three random numbers from a fixed seed. Therefore, every run gets the same inputs. The file `examples/format_spec.py` holds the `format` example of What It Does.

```python
def fn(x, n):
    return x + 1, format(n, "b"), format(2.5, ".2e")


def inputs(T):
    return T.randn(3), 10
```

The `check` command runs the program with and without `torch.compile`. It prints a verdict line with the device and the time, then what `torch.compile` compiled and one line per difference.

```bash
torchparity check examples/format_spec.py --configs inductor
```

```
mismatch on cpu in 3.2 s
  inductor     compiled 1 graph with 0 graph breaks
  inductor     [0]['out'][1]      python     uncompiled '1010', compiled '10'
  inductor     [0]['out'][2]      python     uncompiled '2.50e+00', compiled '2.5'
```

Each line of a difference gives the configuration, the path of the value, the kind of difference, and the two values. The path `[0]['out'][1]` points to the second output of the first call, since counting starts at zero. The kind `python` marks a difference in a plain Python value. The next line shows another incorrect value, for the format `.2e`. The exit code is 0 when every value matches and 1 when a value differs. `torchparity check --help` lists the other codes.

A configuration is one way to call `torch.compile`. `inductor` is the default compiler, while `aot_eager` stops before Inductor. Without `--configs`, `check` runs these two. `--configs openvino` and `--configs onnxruntime` check the program under these compilers. `--configs export` runs each graph as a program of `torch.export`, lowered to the core ATen operators, and `--configs aotinductor` compiles each graph ahead of time with AOTInductor, as for a deployed model. On the GPU, AOTInductor also needs `CUDA_HOME` and the driver library `libcuda.so` on the path of the linker. `--configs tvm` and `--configs iree` compile each graph with Apache TVM and with IREE through IREE Turbine on the CPU, and `--configs inductor-halide` lets Inductor generate its kernels with Halide in place of C++ and Triton. `torchparity fuzz --configs openvino` checks random programs in the same way.

A program file may also define `scenario(f, T)` for bugs that appear only on a later call. TorchParity passes `fn` as `f`, once compiled and once not, and the scenario may call `f` several times and change Python values between the calls.

## 🐞 Bugs Reported to PyTorch

TorchParity found these 12 bugs in its random programs. Each one shows on PyTorch 2.16.0.

| Issue | Bug |
|---|---|
| [#209555](https://github.com/pytorch/pytorch/issues/209555) | `format(value, spec)` ignores the format spec (closed, since PyTorch could no longer reproduce it) |
| [#209556](https://github.com/pytorch/pytorch/issues/209556) | A loop over a set follows another order than in plain Python |
| [#209557](https://github.com/pytorch/pytorch/issues/209557) | `isinstance()` with a protocol and `vars()` miss the attributes of a new object |
| [#209559](https://github.com/pytorch/pytorch/issues/209559) | `max()` and `min()` of an int and a float return a float |
| [#209561](https://github.com/pytorch/pytorch/issues/209561) | An f-string shows the old contents of a changed list |
| [#209562](https://github.com/pytorch/pytorch/issues/209562) | A returned set of new objects raises an `AttributeError` |
| [#209574](https://github.com/pytorch/pytorch/issues/209574) | A cast from float32 to bfloat16 and back has no effect |
| [#209575](https://github.com/pytorch/pytorch/issues/209575) | `dict.popitem()` has no effect on the second call |
| [#209576](https://github.com/pytorch/pytorch/issues/209576) | `max()` of an int and a tensor returns a tensor in place of the int |
| [#209577](https://github.com/pytorch/pytorch/issues/209577) | `y = x / 1` takes the shape of a later `x.transpose_()` (high priority) |
| [#209578](https://github.com/pytorch/pytorch/issues/209578) | `flatten()` returns elements from outside a strided input |
| [#209581](https://github.com/pytorch/pytorch/issues/209581) | `pow()` with an `IntEnum` and a modulus raises a `RecursionError` |

`torchparity bugs` reruns a short program for each of these bugs and lists the bugs that the installed PyTorch still has. A later version of PyTorch may contain fixes for some of these bugs.

## ✅ Tested on Real PyTorch Bugs

Twenty bugs that PyTorch fixed between August and November 2026 serve as a test of TorchParity. Each bug made `torch.compile` return an incorrect result in its GitHub issue. TorchParity keeps one short program per bug in `src/torchparity/fixed_issues/`, modeled on the example of the issue. The `validate` command runs the 20 programs under the installed PyTorch and reports the programs whose results differ with and without `torch.compile`.

| PyTorch version | Bugs that TorchParity still finds |
|---|---|
| 2.14.1, before all 20 fixes | 17 of 20 |
| 2.15.0 | 8 of 20 |
| 2.16.0 | 2 of 20 |

The counts fall because the later versions contain the fixes. Of the 17 bugs found on 2.14.1, nine no longer show on 2.15.0. On 2.16.0, 15 of the 17 no longer show. One of the 17, [#205697](https://github.com/pytorch/pytorch/issues/205697), depends on the timing of work on the GPU. Its program showed the bug on 2.14.1 and 2.15.0 in the runs of the table but in only one of two earlier runs.

TorchParity misses three of the 20 bugs on 2.14.1. The first bug changes a float16 result by the smallest step that float16 can hold, less than the allowance of TorchParity. The second bug does not appear on the GPU used for these tests. The program of the third bug has no tensor operation. Therefore, `torch.compile` runs its function unchanged. The `format` example contains `x + 1` for this reason.

## 📋 Commands

| Command | What it does |
|---|---|
| `run` | Runs `fuzz`, `reduce`, `groups`, and, with `--build`, `triage` one after the other |
| `fuzz` | Generates and checks programs for a set time and saves each program that shows a bug |
| `check` | Runs one program file with and without `torch.compile` and lists each difference |
| `reduce` | Reduces the saved programs of a run to short scripts, two of each group unless `--all` is given |
| `groups` | Groups the shrunk programs of a run that likely show the same bug |
| `triage` | Finds the stage of `torch.compile` behind each group and reruns the group on other PyTorch versions given with `--build` |
| `report` | Writes a draft of the bug report for one finding |
| `bugs` | Checks whether the installed PyTorch still has the bugs that TorchParity found before |
| `program` | Prints the program that a seed generates |
| `validate` | Runs the programs of the 20 fixed PyTorch bugs |
| `summary` | Counts the outcomes of a run |

## 📄 License

TorchParity is released under the GNU General Public License v3.0 or later. See [LICENSE](LICENSE).
