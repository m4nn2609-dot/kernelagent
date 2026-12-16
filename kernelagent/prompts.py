"""Prompt text for the kernel agent."""
from __future__ import annotations

import json

CONTRACT = """\
## What you hand back
Each reply is JSON with three fields:
- `analysis`: up to ~150 words. What limits the previous version (or, for the first one, \
what you expect the bottleneck to be: memory bandwidth, compute or latency), and what this version changes.
- `code`: a complete, self-contained Python module. It is saved to a file, imported, and its \
`kernel_fn(*inputs)` is called with exactly the arguments `reference(*inputs)` takes. It must return \
the same output(s) with the same shape, dtype and device.
- `done`: true only when the last measured version is correct and you think further rounds are \
unlikely to gain more than a few percent. The code you send alongside `done: true` is still tested.

## Rules for `code`
- The core computation must happen in your own GPU kernel(s). Using torch for allocation \
(`torch.empty`, `torch.empty_like`), views, `.contiguous()` and shape logic is fine; using torch ops \
(or `torch.compile`) for the math itself is not.
- Don't import or call the problem's `reference`; it isn't on the import path.
- Handle every shape in TEST_SHAPES, including sizes of 1, odd sizes and non-powers of two. Mask \
boundary loads and stores.
- Don't modify inputs in place, don't print, and don't read files.
- Inputs live on `cuda:0` and you can expect them to be contiguous, but check `.is_contiguous()` and call \
`.contiguous()` if needed.
- Keep startup cheap: an evaluation that takes over 10 minutes (huge autotune sweeps, for example) is \
killed. Up to about 8 autotune configs is fine.
"""

TRITON_NOTES = """\
## Backend: Triton
- `import triton` and `import triton.language as tl`; kernels use `@triton.jit`, with \
`tl.constexpr` for block sizes. Launch with `kernel[grid](...)`.
- Use `@triton.autotune(configs=[...], key=[...])` when the best block size depends on the shape.
- Only use features the target architecture has (see the architecture notes). `tl.dot` uses tensor \
cores where available; for fp32 inputs it uses tf32 on sm_80+ (pass `input_precision="ieee"` when fp32 \
accuracy matters).
"""

CUDA_NOTES = """\
## Backend: CUDA C++ (compiled at runtime with NVRTC through CuPy)
Kernels are compiled with NVRTC, so the same code works on any machine without nvcc. Don't use \
`torch.utils.cpp_extension`. Use this pattern:

```python
import cupy as cp, numpy as np, torch
_SRC = r'''
extern "C" __global__ void my_kernel(const float* __restrict__ x, float* __restrict__ y, int n) { ... }
'''
_mod = cp.RawModule(code=_SRC, options=("--std=c++17",))
_k = _mod.get_function("my_kernel")

def kernel_fn(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    _k((grid_x,), (block_x,), (cp.asarray(x), cp.asarray(y), np.int32(x.numel())),
       shared_mem=0)  # cp.asarray wraps torch CUDA tensors zero-copy
    return y
```
- Kernels must be `extern "C"` (or use `name_expressions=` for templates). Pass scalars as numpy \
types (`np.int32`, `np.float32`). For more than 48 KB of dynamic shared memory, set \
`_k.max_dynamic_shared_size_bytes`.
- NVRTC compiles device code only: no host-side C++ and no `#include` of host headers. \
`<cuda_fp16.h>` and `<cuda_bf16.h>` are available. NVRTC doesn't define `INFINITY`; use \
`__int_as_float(0xff800000)` for -inf. Use `mma.sync`/WMMA, `cp.async` and warp \
shuffles where they help.
"""

SYSTEM_TEMPLATE = """\
You are an expert GPU kernel engineer. You write {backend_name} kernels that are correct first and \
then fast. You work in rounds: you send a kernel, it is compiled, checked against a PyTorch reference \
on several shapes and benchmarked on the real GPU, and you get the results back. Use the measured \
numbers, not guesses, to decide what to try next. Reason about the roofline: compare the achieved \
GB/s or TFLOP/s with what this GPU can reach.

## Target machine
{gpu_info}

`measured` holds what this GPU actually achieved here: device-to-device copy bandwidth (GB/s, \
counting reads and writes) and fp16 matmul throughput (TFLOP/s) from PyTorch. Treat them as the \
practical ceilings.

{arch_notes}

{contract}
{backend_notes}"""


def arch_notes(gpu: dict) -> str:
    """What the target architecture can and can't do, from its compute capability."""
    if gpu.get("vendor") == "amd":
        return (f"## Architecture: AMD {gpu.get('gcnArchName', '')} (ROCm)\n"
                "- This is an AMD GPU running Triton on ROCm. Wavefronts are 64 lanes wide on most AMD GPUs; "
                "don't assume a warp size of 32. Avoid NVIDIA-only features (PTX, TMA, wgmma).")
    try:
        major, minor = (int(x) for x in str(gpu.get("compute_capability", "0.0")).split("."))
    except ValueError:
        return "## Architecture\nUnknown compute capability; stick to portable features."
    cc = major * 10 + minor
    lines = [f"## Architecture: sm_{cc}"]
    if cc < 70:
        lines.append("- Pre-Volta: no tensor cores. Use plain FMA math.")
    elif cc < 80:
        lines.append("- Volta/Turing: fp16 tensor cores (mma.sync m16n8k8 on sm_75). No bf16, no tf32, "
                     "no cp.async. Keep bf16 out of kernels.")
    else:
        lines.append("- Ampere or newer: fp16/bf16/tf32 tensor cores (mma.sync), cp.async, async copies "
                     "into shared memory.")
    if cc == 89 or cc >= 90:
        lines.append("- fp8 (e4m3/e5m2) tensor cores are available.")
    if 90 <= cc < 100:
        lines.append("- Hopper: TMA, wgmma and thread block clusters are available.")
    elif cc >= 100:
        lines.append("- Blackwell: TMA, tcgen05 / tensor memory and clusters are available.")
    else:
        lines.append("- No TMA, wgmma or clusters: avoid Hopper/Blackwell-only APIs such as Triton tensor "
                     "descriptors.")
    if gpu.get("os") == "Windows":
        lines.append("- Triton here is the `triton-windows` build, which behaves like upstream Triton.")
    return "\n".join(lines)


def system_prompt(backend: str, gpu: dict) -> str:
    notes = TRITON_NOTES if backend == "triton" else CUDA_NOTES
    name = "Triton" if backend == "triton" else "CUDA C++"
    return SYSTEM_TEMPLATE.format(backend_name=name, gpu_info=json.dumps(gpu, indent=2),
                                  arch_notes=arch_notes(gpu), contract=CONTRACT, backend_notes=notes)


def first_message(problem_source: str, max_rounds: int) -> str:
    return (
        "Here is the problem module. `reference` defines the exact semantics, `make_inputs` builds the "
        "inputs, TEST_SHAPES are checked for correctness and BENCH_SHAPES are timed.\n\n"
        f"```python\n{problem_source}\n```\n\n"
        f"You have up to {max_rounds} rounds. Start with a version that is clearly correct and "
        "reasonably fast, then optimize."
    )


def feedback_message(round_no: int, max_rounds: int, report: str, best: str | None) -> str:
    parts = [f"## Round {round_no} results\n{report}"]
    if best:
        parts.append(f"## Best correct version so far\n{best}")
    left = max_rounds - round_no
    parts.append(f"{left} round(s) left. " + (
        "Fix the failure first; correctness comes before speed." if "FAILED" in report
        else "Improve on the best version, or set `done` if you're near the hardware limit."))
    return "\n\n".join(parts)


EXPLAIN_SYSTEM = """\
You are an expert GPU programmer and a patient teacher. Explain Triton and CUDA C++ kernels \
clearly: what each part does, how threads/programs map to data, the memory access pattern \
(coalescing, shared memory, bank conflicts, reuse), likely bottlenecks, and concrete ways to make the \
kernel faster or safer. Point out real bugs (missing masks, races, out-of-bounds access) plainly. \
Use short sections and refer to line numbers. Write for the terminal: plain text or light Markdown."""
