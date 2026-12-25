# TorchParity

[![Tests](https://github.com/aalramadan/TorchParity/actions/workflows/tests.yml/badge.svg)](https://github.com/aalramadan/TorchParity/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://github.com/aalramadan/TorchParity/blob/main/pyproject.toml)
[![License GPL v3](https://img.shields.io/badge/license-GPL%20v3-blue)](https://github.com/aalramadan/TorchParity/blob/main/LICENSE)

Find the PyTorch programs whose results change under `torch.compile`.

## 🔎 What It Does

`torch.compile` makes PyTorch code faster in two stages. First, it captures the Python code of a function, a stage that PyTorch calls Dynamo. Second, a compiler such as Inductor, the default, turns the captured tensor operations into faster code for the CPU or the GPU. The compiled function should return the same results as the original function. A bug in either stage can change a result without any warning, since the program still runs without an error.

TorchParity searches for such bugs automatically in four steps.

1. It generates thousands of small random PyTorch programs.
2. It runs each program twice on the same inputs, once as written and once through `torch.compile`.
3. It compares the returned values, the gradients that `backward()` computes for training, the tensors and the Python values that the program changes, and the exceptions that it raises.
4. It shrinks each program whose results differ to a short standalone script that shows the bug.

Floating-point numbers need extra care. PyTorch tensors hold float32 values by default, with about seven decimal digits. Each addition rounds its result. Therefore, a compiler that adds the same numbers in another order can change the last digits of a result without any bug. TorchParity also runs each program in float64, which keeps about 16 decimal digits, and treats this run as the correct result. A compiled number counts as a bug only when its error against float64 is clearly larger than the errors of the uncompiled run. For example, take a tensor of float32 values near 1 whose uncompiled errors are about 0.000001. A compiled value then counts as a bug once its error exceeds about 0.000011. A program on a GPU may also return float64 values, for which a second run on the GPU would repeat any error of the first. Therefore, the correct result for these values comes from a float64 run on the CPU.

A sort may also return equal values in any order, unless the program asks for a stable sort. Therefore, TorchParity repeats the uncompiled run of such a program with the opposite order and ignores each result that changes with this order.

One bug that TorchParity found in its random programs shows the problem. `format(10, "b")` returns the binary digits `'1010'` in plain Python. Inside a function under `torch.compile` on PyTorch 2.16.0, the same call returns `'10'`. This bug comes from Dynamo, the stage that captures Python code. The section Bugs Reported to PyTorch lists it with 11 others.

## 🌐 Live Demo

Browse the saved results of two searches in your browser, with no install.

### 👉 [aalramadan.github.io/TorchParity](https://aalramadan.github.io/TorchParity/)

The two searches ran on the CPU of a laptop with PyTorch 2.16.0. Each group of the demo opens the program that TorchParity generated, the short program that shrinking kept, the values that differ, and the stage of `torch.compile` that shows the difference first. The findings `python-cpu-22217` and `tensor-cpu-720171` also come with the draft of a bug report.

| Search | Length | Programs | Groups |
|---|---|---|---|
| `python-programs` | 3 minutes | 3,292 programs of plain Python code | 8 groups, of which three show bugs that TorchParity found before |
| `tensor-programs` | 6 minutes | 201 programs of tensor operations and their gradients | 12 groups, of which one shows a bug that TorchParity found before |

## ✨ Highlights

| Feature | Description |
|---|---|
| 🧪 Generators | Random programs of tensor operations, of `nn.Module` classes, and of plain Python code |
| ⚖️ Float64 Reference | A float64 run that separates real bugs from normal rounding differences |
| 🔍 Comparison | Return values, gradients, module state, exceptions, shared memory between tensors, and Python values |
| ✂️ Shrinking | Each bug shrunk to a short standalone script |
| 🧭 Triage | The stage of `torch.compile` behind each group of bugs and, for Inductor, the pass or the lowering that starts the difference |
| 📝 Reports | A draft of the bug report for each group, with the script, its output, and the versions |
| 🖥️ Browser Interface | The runs, the groups, and each finding with its values beside its program |
| 🔌 Other Compilers | OpenVINO, ONNX Runtime, TVM, IREE, and Halide behind `torch.compile`, checked in the same way as Inductor |
| 🧮 TPUs | Programs checked on a TPU through torchax or TorchTPU, or compiled for a TPU on a machine without one |
| ✅ Track Record | 17 of 20 fixed PyTorch bugs found on PyTorch 2.14.1 and 12 new bugs reported to PyTorch |

## 📦 Installation

```bash
pip install "torchparity @ git+https://github.com/aalramadan/TorchParity.git"
```

TorchParity tests the PyTorch version of its own environment. Therefore, install it in the environment of the version that you want to test. It runs on Linux with Python 3.11 or later and PyTorch 2.14 or later. The command also installs PyTorch when the environment has none. The tensor programs run on the GPU when PyTorch can use an NVIDIA GPU through CUDA and on the CPU otherwise.

Inductor compiles C++ code for the CPU, which needs `g++` and the header files of Python. On Debian and Ubuntu, `sudo apt install g++ python3-dev` installs the two packages. A run first compiles a small program on each device. On a machine that lacks one of these packages, it ends at once and names the missing package.

The checks of other compilers need their packages. The extras `openvino`, `onnxruntime`, `tvm`, `iree`, `halide`, `torchax`, and `torchtpu` add them, for example `pip install "torchparity[openvino] @ git+https://github.com/aalramadan/TorchParity.git"`. Two of them, `halide` and `torchax`, need Python 3.12 or later. The extra `torchax` installs a daily build, since the last release of torchax, 0.0.13, fails at import with PyTorch 2.13 and later.

### 🐳 Docker

```bash
git clone https://github.com/aalramadan/TorchParity.git
cd TorchParity
docker build --build-arg USER_ID="$(id -u)" --build-arg GROUP_ID="$(id -g)" -t torchparity .
docker run --rm -v "$PWD:/work" torchparity run --family python --out runs/python --minutes 10
```

The two build arguments give the image your user and group. Therefore, the files of a run belong to you. The image runs PyTorch on the CPU. For an NVIDIA GPU, build it with `--build-arg TORCH_INDEX=https://pypi.org/simple` and add `--gpus all` to `docker run`, which needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

## 🚀 Quick Start

The quickest first run looks for bugs of `torch.compile` with programs of plain Python code. These programs need no GPU.

```bash
torchparity run --family python --out runs/python --minutes 5
```

The command takes four steps.

1. It generates and checks programs for five minutes with four worker processes. `--family python` picks the Python programs, while `--family tensor`, the default, picks the tensor programs.
2. It shrinks the programs that show a difference to short scripts.
3. It groups the scripts that likely show the same bug and lists the bugs that TorchParity found before separately.
4. It names the command that writes a bug report for each new group.

A run on a laptop with PyTorch 2.16.0 printed these lines, among others.

```
done 4547 programs: ok 4416, not-compiled 122, error 7, mismatch 2
3 new groups; each command below writes the report of one:
    2  Dynamo error KeyError: '<name>' (in program:fn)
       torchparity report runs/python/errors/python-cpu-1541
    1  Dynamo signed-zero frexp
       torchparity report runs/python/findings/python-cpu-169
```

The first line counts the programs by result. `ok` means equal results, `mismatch` different results, and `error` an exception that occurs only under `torch.compile`. In a `not-compiled` program, `torch.compile` finds no code to compile. Each group starts with its number of programs, the stage behind the bug, and the kind of difference. In the last group, `math.frexp()` returned `0.0` under `torch.compile` in place of `-0.0`.

The `report` command saves `report.md`, a draft of the bug report, and `repro.py`, a script that shows the bug. The script runs without TorchParity unless the bug belongs to `export`, `aotinductor`, `onnxruntime`, or `torchax`, whose backends come from TorchParity. Run it with `PYTHONHASHSEED=0 python repro.py`, since the fixed seed gives sets the same order in every run. The script ends with exit code 1 while it shows the bug and with 0 once the results agree. Therefore, `git bisect run` can use it to find the commit of PyTorch that introduced or fixed the bug. Please search the [issues of PyTorch](https://github.com/pytorch/pytorch/issues) for the bug before you file a report.

`torchparity fuzz`, `reduce`, `groups`, and `triage` run the steps one by one. `--reduce-minutes` limits the time of the second step. Ctrl+C stops a run without losing its results. The signal SIGTERM, which a batch system sends at its time limit, does the same. The same command then continues with new programs.

## 🖥️ Browser Interface

```bash
torchparity gui runs/python --open
```

The command shows the run of the Quick Start in the browser. While a run is still going, the page follows its progress. It also accepts several run folders at once.

![The page of one finding, with the values of its difference in a table, the generated program next to the short program that shrinking kept, the stage of torch.compile that shows the bug first, and the operation where the difference starts](https://raw.githubusercontent.com/aalramadan/TorchParity/main/docs/finding.png)

| Page | What it shows |
|---|---|
| Runs | The number of programs by result, the PyTorch version, and the saved findings of each run |
| Groups | The findings that likely show the same bug, with the stage and the kind of each group |
| Finding | The values of each difference, the generated program next to the short one, and the result of the triage |
| Report | The draft that `torchparity report` wrote, with a button that copies it |
| Builds | The bugs that TorchParity found before and the PyTorch versions that still show them |

The interface only reads the run folders. Its server listens on 127.0.0.1, an address that other machines cannot reach, unless `--host` names another address. A browser that opens the page by a host name then also needs `--allow-host NAME`. `--export DIR` writes the pages into a folder for a static host, such as GitHub Pages.

## 🔬 Usage

TorchParity can also check a program file that you write. A program file is a Python file with two functions. `fn` is the code under test. `inputs(T)` returns the arguments of `fn`. `T` is a tensor factory that TorchParity passes in. Its call `T.randn(3)` returns three random numbers from a fixed seed. Therefore, every run gets the same inputs. The program below holds the `format` example of What It Does. Save it as `format_spec.py`.

```python
def fn(x, n):
    return x + 1, format(n, "b"), format(2.5, ".2e")


def inputs(T):
    return T.randn(3), 10
```

The `check` command runs the program with and without `torch.compile`. It prints a verdict line with the device and the time, then what `torch.compile` compiled and one line per difference.

```bash
torchparity check format_spec.py --configs inductor
```

```
mismatch on cpu in 4.2 s
  inductor     compiled 1 graph with 0 graph breaks
  inductor     [0]['out'][1]      python     uncompiled '1010', compiled '10'
  inductor     [0]['out'][2]      python     uncompiled '2.50e+00', compiled '2.5'
```

Each line of a difference gives the configuration, the path of the value, the kind of difference, and the two values. The path `[0]['out'][1]` points to the second output of the first call, since counting starts at zero. The kind `python` marks a difference in a plain Python value. The next line shows another incorrect value, for the format `.2e`. The exit code is 0 when every value matches and 1 when a value differs. `torchparity check --help` lists the other codes.

A program file may also define `scenario(f, T)` for bugs that appear only on a later call. TorchParity passes `fn` as `f`, once compiled and once not, and the scenario may call `f` several times and change Python values between the calls.

### ⚙️ Configurations

A configuration is one way to call `torch.compile`. Without `--configs`, `check` runs the first two of the table.

| Configuration | What it checks | Extra |
|---|---|---|
| `inductor` | Inductor, the default compiler | none |
| `aot_eager` | Dynamo and the graphs that it captures for training, without Inductor | none |
| `export` | Each graph as a program of `torch.export`, lowered to the core ATen operators | none |
| `aotinductor` | Each graph compiled ahead of time with AOTInductor, as for a deployed model | none |
| `inductor-options` | Inductor with a few of its options drawn at random for each program, such as another loop order | none |
| `inductor-halide` | Inductor with kernels of Halide in place of C++ and Triton | `halide` |
| `openvino` | OpenVINO | `openvino` |
| `onnxruntime` | ONNX Runtime | `onnxruntime` |
| `tvm` | Apache TVM on the CPU | `tvm` |
| `iree` | IREE on the CPU, through IREE Turbine | `iree` |
| `torchax` | torchax with JAX on the CPU | `torchax` |
| `torchax-tpu` | The same, with each graph also compiled for a TPU | `torchax` |
| `torchtpu` | TorchTPU on a TPU | `torchtpu` |

`run` and `fuzz` check random programs under a configuration in the same way, for example with `torchparity run --configs openvino --out runs/openvino --minutes 10`. On the GPU, AOTInductor also needs `CUDA_HOME` and the driver library `libcuda.so` on the path of the linker. `torchparity check --help` lists further options of Inductor.

A program may return a view, such as `x[0]`, which refers to the memory of another tensor. PyTorch keeps this link under `torch.compile`, while OpenVINO and IREE return a copy in new memory. Therefore, TorchParity accepts a copy in place of a view for these two configurations. It still reports a compiled result that shares memory although the program returns a copy, such as `x.clone()`.

The options that `inductor-options` draws only control optimizations, such as the fusion of kernels or the order of loops. Therefore, none of them may change a result. Each program gets its own options from its seed. The name of the configuration then lists them, such as `inductor-options:pick_loop_orders=False`.

### 🧭 Find the Cause

`triage` narrows down the cause of each group. It runs the first finding of the group again under each stage of `torch.compile`. The first stage that shows the difference likely contains the bug.

```bash
torchparity triage runs/python
```

```
triaging group 4 of 8, findings/python-cpu-22217 (Inductor value)
  repeats 3 of 3, first shown by Inductor; the difference starts with the lowering of add_1 (number 2 of lowerings)
```

A lowering is the step of Inductor that turns one operation of the captured graph into its own form. For a bug of Inductor, `triage` uses the compiler bisector of PyTorch, which turns off passes and lowerings until the difference disappears. In this example from the live demo, the difference starts once Inductor lowers the addition `add_1`. For a finding of `inductor-options`, `triage` also names the options that the difference needs. The option `--build NAME=PATHS` takes the folder of another PyTorch version and repeats each finding there.

## 🧮 Checks for TPUs

A tensor processing unit (TPU) is an accelerator chip of Google. Two libraries of Google run PyTorch code on a TPU. The first one, [torchax](https://github.com/google/torchax), translates each tensor operation to JAX, the array library of Google. The second one, [TorchTPU](https://github.com/google-pytorch/torch_tpu), adds the device `tpu` to PyTorch itself. An incorrect translation changes a result without any warning, as a bug of Inductor does. TorchParity finds such errors with JAX on the CPU, with the TPU compiler, and on a TPU.

```bash
pip install "torchparity[torchax] @ git+https://github.com/aalramadan/TorchParity.git"
torchparity run --configs torchax --out runs/torchax --minutes 10
torchparity run --configs torchax-tpu --out runs/torchax-tpu --minutes 10
torchparity run --devices tpu --out runs/tpu --minutes 10
```

The first run needs no TPU, since JAX computes every value on the CPU. The second run also gives each graph to the TPU compiler of JAX and reports the graphs that fail to compile. This compiler works on any Linux machine. It compiles for one chip of TPU v5e unless the variable `TORCHPARITY_TPU_TOPOLOGY` names another topology than `v5e:1x1`.

JAX treats the smallest numbers differently from PyTorch. On a CPU and on a TPU, it [replaces subnormal numbers](https://github.com/jax-ml/jax/blob/main/docs/accuracy.md), such as 1e-39 in float32, with zero. TorchParity compares such a result with an uncompiled run that does the same.

The third run needs a TPU, such as the one of a Kaggle notebook. It compares the values of the TPU with the uncompiled run on the CPU. A TPU keeps about 48 of the 53 bits of a float64 number. Therefore, TorchParity allows float64 values a larger rounding error there. A TPU also serves one process at a time. For this reason, the run uses one worker process.

The configuration `torchtpu` checks TorchTPU on such a machine. It runs each program on the TPU, once as written and once through the backend that TorchTPU adds to `torch.compile`, and compares the results. Its extra installs PyTorch 2.15, the newest release that TorchTPU 0.3.0 supports. Therefore, give it an environment of its own.

```bash
pip install "torchparity[torchtpu] @ git+https://github.com/aalramadan/TorchParity.git"
torchparity run --devices tpu --configs torchtpu --out runs/torchtpu --minutes 10
```

No run on a real TPU confirms the two modes yet. The tests of torchax use JAX on the CPU in place of the TPU, while TorchTPU ran its checks on an NVIDIA GPU in place of the TPU.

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
| [#209577](https://github.com/pytorch/pytorch/issues/209577) | `y = x / 1` takes the shape of a later `x.transpose_()` (high priority, fixed in PyTorch on December 23, 2026) |
| [#209578](https://github.com/pytorch/pytorch/issues/209578) | `flatten()` returns elements from outside a strided input |
| [#209581](https://github.com/pytorch/pytorch/issues/209581) | `pow()` with an `IntEnum` and a modulus raises a `RecursionError` |

`torchparity bugs` reruns a short program for each of these bugs and for three others that TorchParity found, then lists the bugs that the installed PyTorch still has. A later version of PyTorch may contain fixes for some of these bugs.

## ✅ Tested on Real PyTorch Bugs

The test of TorchParity uses 20 bugs that PyTorch fixed between August and November 2026. Each bug made `torch.compile` return an incorrect result in its GitHub issue. TorchParity keeps one short program per bug in `src/torchparity/fixed_issues/`, modeled on the example of the issue. The `validate` command runs the 20 programs under the installed PyTorch and reports the programs whose results differ with and without `torch.compile`.

| PyTorch version | Bugs that TorchParity still finds |
|---|---|
| 2.14.1, before all 20 fixes | 17 of 20 |
| 2.15.0 | 8 of 20 |
| 2.16.0 | 2 of 20 |

The counts fall because the later versions contain the fixes. Of the 17 bugs found on 2.14.1, nine no longer show on 2.15.0. On 2.16.0, 15 of the 17 no longer show. One of the 17, [#205697](https://github.com/pytorch/pytorch/issues/205697), depends on the timing of work on the GPU. In six runs per version, its program showed the bug five times on 2.14.1, each time on 2.15.0, and never on 2.16.0.

TorchParity misses three of the 20 bugs on 2.14.1. The first bug changes a float16 result by the smallest step that float16 can hold, less than the allowance of TorchParity. The second bug does not appear on the GPU used for these tests. The program of the third bug has no tensor operation. Therefore, `torch.compile` runs its function unchanged. The `format` example contains `x + 1` for this reason.

## 📋 Commands

| Command | What it does |
|---|---|
| `run` | Runs `fuzz`, `reduce`, `groups`, and, with `--build`, `triage` one after the other |
| `fuzz` | Generates and checks programs for a set time and saves each program that shows a bug |
| `check` | Runs one program file with and without `torch.compile` and lists each difference |
| `reduce` | Reduces the saved programs of a run to short scripts, two of each group unless `--all` is given |
| `groups` | Groups the shrunk programs of a run that likely show the same bug |
| `triage` | Finds the stage of `torch.compile` and the part of Inductor behind each group, and repeats the group on other PyTorch versions given with `--build` |
| `report` | Writes a draft of the bug report for one finding |
| `bugs` | Checks whether the installed PyTorch still has the bugs that TorchParity found before |
| `program` | Prints the program that a seed generates |
| `validate` | Runs the programs of the 20 fixed PyTorch bugs |
| `summary` | Counts the outcomes of a run |
| `gui` | Shows the runs, the groups, and the findings in the browser |

## 📄 License

TorchParity is released under the GNU General Public License v3.0 or later. See [LICENSE](https://github.com/aalramadan/TorchParity/blob/main/LICENSE).
