# [Inductor] `Div` gives different NaN or infinite values when compiled

The script below runs the program without compilation and with `torch.compile(fn, dynamic=True)` on cpu and prints both results.

```python
import re
import sys


import torch

def fn(a3):
    v2 = (a3 - a3.mean(-1, keepdim=True)) / (a3.var(-1, keepdim=True, correction=0) + 1e-06).sqrt()
    return (v2,)

def inputs():
    a3 = special((2, 2, 2, 1, 2), torch.float32, 0.4, 'limits')
    return (a3,)


SPECIAL_VALUES = [0.0, -0.0, 1.0, -1.0, 0.5, -2.5, float('inf'), float('-inf'), float('nan'), 10000.0, -3000.0]


def float_profile(profile: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Return values of a profile for a floating dtype: special values, subnormals, near the limits, or zeros."""
    info = torch.finfo(dtype)
    if profile == "special":
        values = torch.tensor(SPECIAL_VALUES, dtype=torch.float64)
        return values[torch.randint(0, len(SPECIAL_VALUES), shape)]
    signs = torch.where(torch.rand(shape) < 0.5, -1.0, 1.0).double()
    if profile == "subnormal":
        return signs * torch.rand(shape).double() * info.tiny
    if profile == "limits":
        # A quarter to a half of the largest value, so that one doubling still fits the dtype.
        return signs * (0.25 + torch.rand(shape).double() / 4) * info.max
    return signs * 0.0


def special(shape, dtype, p=0.4, profile="special"):
    if dtype.is_floating_point:
        picks = float_profile(profile, shape, dtype)
        chosen = torch.rand(shape) < p
        base = torch.randn(shape).double()
    else:
        info = torch.iinfo(dtype)
        limits = (info.min, info.min + 1, info.max - 1, info.max, 0, 1, max(info.min, -1))
        picks = torch.tensor(limits, dtype=torch.int64)[torch.randint(0, len(limits), shape)]
        chosen = torch.rand(shape) < p
        base = torch.randint(max(info.min, -4), 5, shape)
    return torch.where(chosen, picks, base).to(dtype)


def differs(a, b):
    # Values differ beyond rounding, in the sign of a zero, or in their form.
    if type(a) is type(b) is float:
        a, b = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if (a.dtype, a.shape, a.requires_grad) != (b.dtype, b.shape, b.requires_grad):
            return True
        if not (a.is_floating_point() or a.is_complex()):
            return not torch.equal(a, b)
        eps = torch.finfo(a.dtype).eps
        x, y = (torch.view_as_real(t.detach().to(torch.complex128).resolve_conj()) for t in (a, b))
        limit = (8 * eps * torch.minimum(x.abs(), y.abs())).clamp(min=16 * eps)
        near = (x == y) | (x.isnan() & y.isnan()) | ((x - y).abs() <= limit)
        same_sign = (x != 0) | (y != 0) | (x.signbit() == y.signbit())
        return not bool((near & same_sign).all())
    if type(a).__name__ != type(b).__name__:
        return True
    if isinstance(a, dict):
        return [*map(repr, a)] != [*map(repr, b)] or any(map(differs, a.values(), b.values()))
    if isinstance(a, (list, tuple)) or type(a).__name__ == "deque":
        bounds = [getattr(value, "maxlen", None) for value in (a, b)]
        return len(a) != len(b) or bounds[0] != bounds[1] or any(map(differs, a, b))
    if isinstance(a, (set, frozenset)):
        return sorted(map(repr, a)) != sorted(map(repr, b))
    if hasattr(a, "__dict__") and not callable(a):
        return differs(vars(a), vars(b))
    return re.sub(" at 0x[0-9a-f]+", "", repr(a)) != re.sub(" at 0x[0-9a-f]+", "", repr(b))


def run(compiled):
    torch.manual_seed(0)
    f = torch.compile(fn, dynamic=True) if compiled else fn
    args = inputs()
    out = f(*args)
    return out


uncompiled = run(False)
print("uncompiled result[0]:", uncompiled[0])
compiled = run(True)
print("compiled result[0]:  ", compiled[0])
print("largest difference:", (torch.as_tensor(uncompiled[0]).to(torch.complex128) - torch.as_tensor(compiled[0]).to(torch.complex128)).abs().max().item())
if differs(uncompiled[0], compiled[0]):
    sys.exit(1)
```

Output of `PYTHONHASHSEED=0 python repro.py` with PyTorch 2.16.0+cu132:

```
uncompiled result[0]: tensor([[[[[-0.0000,  0.0000]],

          [[ 0.0000, -0.0000]]],


         [[[-0.0000,  0.0000]],

          [[ 1.0000, -1.0000]]]],



        [[[[-0.0000,  0.0000]],

          [[ 0.0000, -0.0000]]],


         [[[ 0.0000, -0.0000]],

          [[ 1.0000, -1.0000]]]]])
compiled result[0]:   tensor([[[[[    nan,     nan]],

          [[    nan,     nan]]],


         [[[    nan,     nan]],

          [[ 1.0000, -1.0000]]]],



        [[[[    nan,     nan]],

          [[    nan,     nan]]],


         [[[    nan,     nan]],

          [[ 1.0000, -1.0000]]]]])
largest difference: nan
(exit code 1)
```

Configurations that show the difference, from the least compiled: inductor-dynamic. The first is `inductor-dynamic`.

Bisection of Inductor: the difference starts with the lowering of var (number 2 of lowerings).

Versions:

```
Collecting environment information...
PyTorch version: 2.16.0+cu132
Is debug build: False
CUDA used to build PyTorch: 13.2
ROCm SDK used to build PyTorch: N/A
HIP used to build PyTorch: N/A

OS: Debian GNU/Linux forky/sid (x86_64)
GCC version: (Debian 16.2.0-9) 16.2.0
Clang version: Could not collect
CMake version: version 4.4.5
Libc version: glibc-2.43

Python version: 3.14.11 (main, Dec  8 2026, 16:19:15) [GCC 16.2.0] (64-bit runtime)
Python platform: Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43
Is CUDA available: True
CUDA runtime version: Could not collect
CUDA_MODULE_LOADING set to: 
GPU models and configuration: GPU 0: NVIDIA GeForce RTX 5070 Laptop GPU
Nvidia driver version: Could not collect
cuDNN version: Could not collect
Is XPU available: False
HIP runtime version: N/A
MIOpen runtime version: N/A
Is XNNPACK available: False
Caching allocator config: N/A

CPU:
Architecture:                            x86_64
CPU op-mode(s):                          32-bit, 64-bit
Address sizes:                           42 bits physical, 48 bits virtual
Byte Order:                              Little Endian
CPU(s):                                  24
On-line CPU(s) list:                     0-23
Vendor ID:                               GenuineIntel
Model name:                              Intel(R) Core(TM) Ultra 9 275HX
CPU family:                              6
Model:                                   198
Thread(s) per core:                      1
Core(s) per socket:                      24
Socket(s):                               1
Stepping:                                2
Microcode version:                       0xffffffff
BogoMIPS:                                6144.00
Flags:                                   fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ss ht syscall nx pdpe1gb rdtscp lm constant_tsc rep_good nopl xtopology tsc_reliable nonstop_tsc cpuid tsc_known_freq pni pclmulqdq vmx ssse3 fma cx16 pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand hypervisor lahf_lm abm 3dnowprefetch ssbd ibrs ibpb stibp ibrs_enhanced tpr_shadow ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid rdseed adx smap clflushopt clwb sha_ni xsaveopt xsavec xgetbv1 xsaves avx_vnni vnmi umip waitpkg gfni vaes vpclmulqdq rdpid movdiri movdir64b fsrm md_clear serialize ibt flush_l1d arch_capabilities
Virtualization:                          VT-x
Hypervisor vendor:                       Microsoft
Virtualization type:                     full
L1d cache:                               1.1 MiB (24 instances)
L1i cache:                               1.5 MiB (24 instances)
L2 cache:                                72 MiB (24 instances)
L3 cache:                                36 MiB (1 instance)
NUMA node(s):                            1
NUMA node0 CPU(s):                       0-23
Vulnerability Gather data sampling:      Not affected
Vulnerability Ghostwrite:                Not affected
Vulnerability Indirect target selection: Not affected
Vulnerability Itlb multihit:             Not affected
Vulnerability L1tf:                      Not affected
Vulnerability Mds:                       Not affected
Vulnerability Meltdown:                  Not affected
Vulnerability Mmio stale data:           Not affected
Vulnerability Old microcode:             Not affected
Vulnerability Reg file data sampling:    Not affected
Vulnerability Retbleed:                  Mitigation; Enhanced IBRS
Vulnerability Spec rstack overflow:      Not affected
Vulnerability Spec store bypass:         Mitigation; Speculative Store Bypass disabled via prctl
Vulnerability Spectre v1:                Mitigation; usercopy/swapgs barriers and __user pointer sanitization
Vulnerability Spectre v2:                Mitigation; Enhanced / Automatic IBRS; IBPB conditional; PBRSB-eIBRS SW sequence; BHI BHI_DIS_S
Vulnerability Srbds:                     Not affected
Vulnerability Tsa:                       Not affected
Vulnerability Tsx async abort:           Not affected
Vulnerability Vmscape:                   Not affected

Versions of relevant libraries:
[pip3] mypy_extensions==1.2.0
[pip3] numpy==2.5.5
[pip3] nvidia-cublas==13.4.3.11
[pip3] nvidia-cuda-cupti==13.2.86
[pip3] nvidia-cuda-nvrtc==13.2.86
[pip3] nvidia-cuda-runtime==13.2.86
[pip3] nvidia-cudnn-cu13==9.28.1.4
[pip3] nvidia-cufft==12.2.0.57
[pip3] nvidia-cusolver==12.2.0.11
[pip3] nvidia-cusparse==12.7.10.12
[pip3] nvidia-cusparselt-cu13==0.8.1.post1
[pip3] nvidia-nccl-cu13==2.32.3
[pip3] nvidia-nvjitlink==13.5.79
[pip3] nvidia-nvtx==13.2.86
[pip3] onnx==1.24.0
[pip3] onnx-ir==1.2.0
[pip3] onnxruntime==1.32.0
[pip3] onnxscript==0.7.2
[pip3] torch==2.16.0
[pip3] torchax==0.0.14
[pip3] torchparity==0.2.1.dev0
[pip3] triton==3.9.0
[conda] Could not collect
```
