# [iree] `Tuple` is NoneType when compiled and int uncompiled

The script below runs the program without compilation and with `torch.compile(fn, backend='iree_turbine', dynamic=False)` on cpu and prints both results.

```python
import torch

def fn(a0, a2, a7, a10, a15, a17):
    v0 = a2.softmax(-2)
    v6 = v0.unbind(2)[0]
    return (v6, v0)

def inputs():
    a0 = torch.randn((1, 1, 1, 1))
    torch.randint(-4, 1, (1,))[..., ::2]
    a2 = torch.randn((2, 1, 1))
    torch.randn((1, 1))
    torch.randn((2, 2, 1, 1))
    torch.randn((2, 1, 1))
    torch.randn((2, 1, 1))
    a7 = torch.randn((2, 1, 1))
    torch.rand((1, 1)) < 0.5
    torch.randn((1, 1, 1))
    a10 = torch.randn((2, 1, 1))
    torch.randn((2, 1, 1))
    torch.randn((2, 1, 1)).transpose(-1, -2)
    (torch.rand((1, 1)) < 0.5)[1:]
    torch.randn((1, 1, 2))
    a15 = torch.randperm(2)[:1]
    (torch.rand((1, 1, 1)) < 0.5).expand(2, 8, 31)
    a17 = torch.randn((1, 1, 1, 1))
    torch.randn((1,)).expand(31)
    torch.randn((1,))
    torch.rand((1,))
    torch.randn((1, 1)).transpose(-1, -2)
    torch.rand((2, 1)) < 0.5
    return (a0, a2, a7, a10, a15, a17)

def inputs_resized():
    a0 = torch.randn((7, 1, 3, 3))
    torch.randint(-4, 5, (6,))[..., ::2]
    a2 = torch.randn((2, 31, 8))
    torch.randn((31, 8))
    torch.randn((2, 2, 31, 8))
    torch.randn((2, 31, 8))
    torch.randn((2, 31, 8))
    a7 = torch.randn((2, 31, 8))
    torch.rand((31, 31)) < 0.5
    torch.randn((1, 31, 1))
    a10 = torch.randn((2, 8, 31))
    torch.randn((2, 8, 31))
    torch.randn((2, 31, 8)).transpose(-1, -2)
    (torch.rand((9, 8)) < 0.5)[1:]
    torch.randn((3, 8, 2))
    a15 = torch.randperm(2)[:1]
    (torch.rand((1, 8, 31)) < 0.5).expand(2, 8, 31)
    a17 = torch.randn((7, 1, 3, 3))
    torch.randn((1,)).expand(31)
    torch.randn((8,))
    torch.rand((8,))
    torch.randn((8, 1)).transpose(-1, -2)
    torch.rand((2, 8)) < 0.5
    return (a0, a2, a7, a10, a15, a17)


def run(compiled):
    torch.manual_seed(0)
    f = torch.compile(fn, backend='iree_turbine', dynamic=False) if compiled else fn
    args = inputs()
    f(*args)
    args = inputs_resized()
    out = f(*args)
    leaves = torch.utils._pytree.tree_leaves((out, args))
    tensors = [t for t in leaves if isinstance(t, torch.Tensor)]
    storages = [t.untyped_storage().data_ptr() or -i for i, t in enumerate(tensors)]
    # For each output and input, the position of the first earlier tensor in the same storage.
    sharing = [storages.index(s) if storages.index(s) < i else None for i, s in enumerate(storages)]
    raised = []
    with torch.no_grad():
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor) and (t.is_floating_point() or t.is_complex()):
                try:
                    t.add_(1)
                    raised.append(None)
                except RuntimeError as exc:
                    raised.append(type(exc).__name__)
    return {"storage": sharing, "raised": raised, "args": list(args)}


with torch.no_grad():
    uncompiled = run(False)
    print("uncompiled result['storage'][1]:", uncompiled['storage'][1])
    compiled = run(True)
    print("compiled result['storage'][1]:  ", compiled['storage'][1])
```

Output of `PYTHONHASHSEED=0 python repro.py` with PyTorch 2.16.0+cu132:

```
uncompiled result['storage'][1]: 0
compiled result['storage'][1]:   None
```

Configurations that show the difference, from the least compiled: iree. The first is `iree`.

Findings of the run with the same stage, kind, and cause (3): findings/tensor-cpu-300005, findings/tensor-cpu-300433, findings/tensor-cpu-304070.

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
Is CUDA available: False
CUDA runtime version: Could not collect
CUDA_MODULE_LOADING set to: N/A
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
[pip3] torchparity==0.2.0
[pip3] triton==3.9.0
[conda] Could not collect
```
