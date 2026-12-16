"""Evaluates one candidate kernel against a problem's PyTorch reference.

This file runs in a *separate process* (see evaluate.py), so a kernel that
crashes, hangs, or corrupts the CUDA context can't take the agent down with it.

    python -m kernelagent.harness PROBLEM.py CANDIDATE.py [--bench] [--vs-compile]
    python -m kernelagent.harness --info

The result is printed as one JSON line prefixed with RESULT_MARKER.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import traceback

RESULT_MARKER = "@@KERNELAGENT_RESULT@@"
MAX_TRACE_CHARS = 6000


def _emit(result: dict) -> None:
    sys.stdout.flush()
    print(RESULT_MARKER + json.dumps(result), flush=True)


def _trace() -> str:
    tb = traceback.format_exc()
    if len(tb) > MAX_TRACE_CHARS:
        tb = "...(truncated)...\n" + tb[-MAX_TRACE_CHARS:]
    return tb


def load_module(path: str, name: str):
    # Triton's @jit reads kernel source with `inspect`, so modules must be
    # loaded from real files and registered in sys.modules.
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def measure_peaks() -> dict:
    """What this GPU actually achieves: device-to-device copy bandwidth and fp16 matmul throughput."""
    import torch

    peaks: dict = {}
    total = torch.cuda.get_device_properties(0).total_memory
    n = int(min(64 * 1024 * 1024, total * 0.08 / 4))  # up to 256 MB of fp32, less on small GPUs
    x = torch.empty(n, device="cuda")
    y = torch.empty_like(x)
    ms = bench_ms(lambda: y.copy_(x), target_ms=100)
    peaks["copy_gbps"] = 2 * n * 4 / (ms * 1e-3) / 1e9
    del x, y
    m = 4096
    a = torch.randn(m, m, device="cuda", dtype=torch.float16)
    b = torch.randn(m, m, device="cuda", dtype=torch.float16)
    ms = bench_ms(lambda: a @ b, target_ms=100)
    peaks["fp16_matmul_tflops"] = 2 * m ** 3 / (ms * 1e-3) / 1e12
    return peaks


COLAB_HINT = "No suitable GPU? The Colab notebook in colab/ runs kernelagent on a free Colab GPU."


def _first_line(e: BaseException) -> str:
    return (str(e).strip().splitlines() or [type(e).__name__])[0][:300]


def _nvidia_smi() -> str | None:
    """What the NVIDIA driver itself reports, to tell 'no GPU' apart from 'PyTorch can't use it'."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=20)
        return (out.stdout or out.stderr).strip() or None
    except Exception:  # noqa: BLE001
        return None


def gpu_info(measure: bool = False) -> dict:
    """Describes this machine's GPU and checks that each backend really compiles and runs on it.

    `check` holds the verdict: `ok` (can anything run), plain-language `errors` and `warnings`,
    and per-backend availability with a reason when a backend can't be used.
    """
    import platform

    info: dict = {"os": platform.system()}
    errors: list[str] = []
    warnings: list[str] = []
    backends = {"triton": {"ok": False, "reason": ""}, "cuda": {"ok": False, "reason": ""}}
    info["check"] = {"ok": False, "errors": errors, "warnings": warnings, "backends": backends}

    def fail_all(msg: str) -> dict:
        errors.append(msg)
        for b in backends.values():
            b["reason"] = b["reason"] or "No usable GPU."
        info["cuda_available"] = False
        return info

    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return fail_all(f"PyTorch isn't installed or won't load ({_first_line(e)}). Install it with "
                        "pip install torch --index-url https://download.pytorch.org/whl/cu128")
    info["torch"] = torch.__version__
    hip = getattr(torch.version, "hip", None)
    info["vendor"] = "amd" if hip else "nvidia"

    if not torch.cuda.is_available():
        import os

        if os.environ.get("CUDA_VISIBLE_DEVICES", None) in ("", "-1"):
            return fail_all("CUDA_VISIBLE_DEVICES is set to hide every GPU. Unset it, or set it to the "
                            "GPU's number (usually 0).")
        smi = _nvidia_smi()
        if not torch.version.cuda and not hip:
            return fail_all("This PyTorch is the CPU-only build, so it can't use a GPU. Reinstall it with GPU "
                            "support: pip install torch --index-url https://download.pytorch.org/whl/cu128. "
                            + COLAB_HINT)
        if smi and "GPU" in smi:
            return fail_all(f"The NVIDIA driver sees a GPU ({smi.splitlines()[0]}), but PyTorch "
                            f"(built for CUDA {torch.version.cuda}) can't use it. Usually the driver is too old "
                            "for this PyTorch: update the NVIDIA driver, or install a PyTorch built for an "
                            "older CUDA.")
        return fail_all("No NVIDIA GPU was found (nvidia-smi isn't available or lists no GPU). kernelagent "
                        "needs an NVIDIA GPU with CUDA, or an AMD GPU with ROCm. " + COLAB_HINT)

    try:
        torch.ones(1, device="cuda").add_(1)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        return fail_all(f"PyTorch found a GPU but couldn't run anything on it: {_first_line(e)}. "
                        "Updating the GPU driver usually fixes this.")

    p = torch.cuda.get_device_properties(0)
    info.update(name=p.name, cuda_available=True, compute_capability=f"{p.major}.{p.minor}",
                sm_count=p.multi_processor_count, total_memory_gb=round(p.total_memory / 1e9, 2))
    for attr in ("L2_cache_size", "shared_memory_per_block_optin", "shared_memory_per_multiprocessor",
                 "max_threads_per_multi_processor", "warp_size", "regs_per_multiprocessor", "gcnArchName"):
        if hasattr(p, attr):
            info[attr] = getattr(p, attr)
    cc = p.major * 10 + p.minor
    if torch.cuda.device_count() > 1:
        warnings.append(f"{torch.cuda.device_count()} GPUs found; kernelagent uses the first one ({p.name}).")
    if p.total_memory < 3e9:
        warnings.append(f"This GPU has only {p.total_memory / 1e9:.1f} GB of memory. Large benchmark shapes may "
                        "run out of memory; make BENCH_SHAPES smaller if they do.")

    # Triton: installed, new enough GPU, and a real kernel compiles and runs
    try:
        import triton

        info["triton"] = triton.__version__
        if not hip and cc < 70:
            backends["triton"]["reason"] = (f"Triton needs an NVIDIA GPU of compute capability 7.0 or newer; "
                                            f"this {p.name} is {p.major}.{p.minor}.")
        else:
            from . import _smoke

            _smoke.triton_works()
            backends["triton"]["ok"] = True
            if not hip and cc < 80:
                warnings.append(f"Triton officially targets compute capability 8.0+. Most kernels work on this "
                                f"{p.major}.{p.minor} GPU, but bf16, tf32 and some newer features don't.")
    except ImportError as e:
        info["triton"] = "unavailable"
        pkg = "triton-windows" if platform.system() == "Windows" else "triton"
        backends["triton"]["reason"] = f"Triton isn't installed ({_first_line(e)}). Install it: pip install {pkg}"
    except Exception as e:  # noqa: BLE001
        info.setdefault("triton", "unavailable")
        backends["triton"]["reason"] = f"Triton is installed but couldn't compile a test kernel: {_first_line(e)}"

    # CUDA C++ through CuPy/NVRTC: NVIDIA only, and a real kernel compiles and runs
    if hip:
        info["cupy"] = "unavailable"
        backends["cuda"]["reason"] = "CUDA C++ needs an NVIDIA GPU; this is an AMD GPU. Use Triton instead."
    else:
        try:
            import cupy as cp

            info["cupy"] = cp.__version__
            k = cp.RawKernel(r'extern "C" __global__ void k(float* x){ x[threadIdx.x] += 1.f; }', "k")
            x = cp.zeros(32, dtype=cp.float32)
            k((1,), (32,), (x,))
            cp.cuda.Device().synchronize()
            if float(x.sum()) != 32.0:
                raise RuntimeError("the test kernel ran but gave wrong results")
            backends["cuda"]["ok"] = True
        except ImportError as e:
            info["cupy"] = "unavailable"
            backends["cuda"]["reason"] = (f"CuPy isn't installed ({_first_line(e)}). Install it: "
                                          'pip install "cupy-cuda12x[ctk]"')
        except Exception as e:  # noqa: BLE001
            info.setdefault("cupy", "unavailable")
            msg = _first_line(e)
            if "too long" in msg.lower():
                msg += " (on Windows, move the Python environment to a shorter path)"
            elif "header" in msg.lower():
                msg += ' (install the headers: pip install "cupy-cuda12x[ctk]")'
            backends["cuda"]["reason"] = f"CuPy is installed but couldn't compile a test kernel: {msg}"

    if not any(b["ok"] for b in backends.values()):
        errors.append("Neither Triton nor CUDA C++ works on this machine: "
                      + " ".join(b["reason"] for b in backends.values()))
    info["check"]["ok"] = not errors

    if measure and info["check"]["ok"]:
        try:
            info["measured"] = measure_peaks()
        except Exception as e:  # noqa: BLE001
            info["measured"] = {"error": _first_line(e)}
            warnings.append(f"Couldn't measure this GPU's peak speed ({_first_line(e)}), so the ruler has no "
                            "peak line.")
    return info


# ---------------------------------------------------------------- correctness

def _describe(x) -> str:
    import torch

    if isinstance(x, torch.Tensor):
        return f"Tensor(shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device})"
    return type(x).__name__


def _as_tuple(x):
    return tuple(x) if isinstance(x, (tuple, list)) else (x,)


FATAL_CUDA = ("illegal memory access", "misaligned address", "unspecified launch failure",
              "illegal instruction", "device-side assert")


def hint_for(e: BaseException) -> str:
    """A plain-language explanation for common GPU failures, appended to the traceback."""
    import torch

    msg = str(e).lower()
    p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in msg:
        size = f" ({p.total_memory / 1e9:.1f} GB)" if p else ""
        return (f"The GPU ran out of memory{size}. Use smaller shapes in TEST_SHAPES/BENCH_SHAPES, or "
                "allocate less inside the kernel wrapper.")
    if any(s in msg for s in FATAL_CUDA):
        return ("The kernel read or wrote outside its tensors, so the GPU stopped it. Check the masks "
                "and the index math. This kind of error breaks the GPU context, so the remaining shapes "
                "weren't run.")
    if "out of resource" in msg or "too many resources" in msg or "shared memory" in msg:
        limit = getattr(p, "shared_memory_per_block_optin", None) if p else None
        lim = f" (this GPU allows {limit // 1024} KB of shared memory per block)" if limit else ""
        return (f"The kernel asked for more registers or shared memory than this GPU has{lim}. Use "
                "smaller block sizes, fewer stages, or fewer warps.")
    if "no kernel image" in msg or "unsupported gpu architecture" in msg or "invalid device function" in msg:
        return "The code was compiled for a different GPU architecture than this one."
    return ""


def _err(e: BaseException) -> str:
    h = hint_for(e)
    return _trace() + (f"\nHint: {h}" if h else "")


def _fatal(e: BaseException) -> bool:
    return any(s in str(e).lower() for s in FATAL_CUDA)


def check_one(problem, candidate, shape: dict, seed: int) -> dict:
    import torch

    entry: dict = {"shape": shape}
    try:
        inputs = problem.make_inputs(**shape, seed=seed)
        ref_inputs = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs]
        cand_inputs = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs]
        expected = _as_tuple(problem.reference(*ref_inputs))
    except Exception as e:  # noqa: BLE001
        entry.update(ok=False, stage="problem", fatal=_fatal(e),
                     error="Building the inputs or running the PyTorch reference failed, so this is a "
                           "problem with the problem file, not the kernel.\n" + _err(e))
        return entry
    try:
        got = _as_tuple(candidate.kernel_fn(*cand_inputs))
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        entry.update(ok=False, stage="run", fatal=_fatal(e), error=_err(e))
        return entry

    if len(got) != len(expected):
        entry.update(ok=False, stage="compare",
                     error=f"returned {len(got)} outputs, expected {len(expected)}")
        return entry

    atol = getattr(problem, "ATOL", 1e-4)
    rtol = getattr(problem, "RTOL", 1e-4)
    worst_abs = 0.0
    for i, (g, e) in enumerate(zip(got, expected)):
        if not isinstance(g, torch.Tensor):
            entry.update(ok=False, stage="compare", error=f"output {i} is {_describe(g)}, expected {_describe(e)}")
            return entry
        if g.shape != e.shape or g.dtype != e.dtype or g.device != e.device:
            entry.update(ok=False, stage="compare",
                         error=f"output {i} is {_describe(g)}, expected {_describe(e)}")
            return entry
        gf, ef = g.float(), e.float()
        if torch.isnan(gf).any() and not torch.isnan(ef).any():
            entry.update(ok=False, stage="compare", error=f"output {i} contains NaN")
            return entry
        diff = (gf - ef).abs()
        max_abs = diff.max().item() if diff.numel() else 0.0
        worst_abs = max(worst_abs, max_abs)
        if not torch.allclose(gf, ef, atol=atol, rtol=rtol, equal_nan=True):
            bad = (diff > atol + rtol * ef.abs())
            idx = bad.nonzero()[0].tolist() if bad.any() else []
            entry.update(ok=False, stage="compare",
                         error=(f"output {i} mismatch: max_abs_err={max_abs:.3e} "
                                f"(atol={atol}, rtol={rtol}), {int(bad.sum())}/{bad.numel()} elements wrong; "
                                f"first bad index {idx}: got {gf[tuple(idx)].item() if idx else '?'}, "
                                f"expected {ef[tuple(idx)].item() if idx else '?'}"))
            return entry

    for i, (before, after) in enumerate(zip(inputs, cand_inputs)):
        if isinstance(before, torch.Tensor) and not torch.equal(before, after):
            entry.update(ok=False, stage="compare", error=f"kernel_fn modified input {i} in place")
            return entry

    entry.update(ok=True, max_abs_err=worst_abs)
    return entry


# ---------------------------------------------------------------- benchmarking

def bench_ms(fn, target_ms: float = 200.0) -> float:
    """Median runtime in ms, measured with CUDA events, L2 flushed between runs."""
    import torch

    l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0) or 0
    flush = torch.empty(max(64 * 1024 * 1024, 2 * l2) // 4, dtype=torch.int32, device="cuda")
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(5):
        fn()
    e.record()
    torch.cuda.synchronize()
    est = max(s.elapsed_time(e) / 5, 1e-3)
    iters = int(min(max(target_ms / est, 10), 500))
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(a.elapsed_time(b) for a, b in zip(starts, ends))
    return times[len(times) // 2]


def benchmark(problem, candidate, vs_compile: bool) -> list[dict]:
    import torch

    rows = []
    for shape in getattr(problem, "BENCH_SHAPES", problem.TEST_SHAPES[-1:]):
        inputs = problem.make_inputs(**shape, seed=123)
        row: dict = {"shape": shape}
        row["reference_ms"] = bench_ms(lambda: problem.reference(*inputs))
        row["kernel_ms"] = bench_ms(lambda: candidate.kernel_fn(*inputs))
        row["speedup_vs_reference"] = row["reference_ms"] / row["kernel_ms"]
        if hasattr(problem, "bytes_moved"):
            row["kernel_gbps"] = problem.bytes_moved(**shape) / (row["kernel_ms"] * 1e-3) / 1e9
        if hasattr(problem, "flops"):
            row["kernel_tflops"] = problem.flops(**shape) / (row["kernel_ms"] * 1e-3) / 1e12
        if vs_compile:
            try:
                compiled = torch.compile(problem.reference)
                row["torch_compile_ms"] = bench_ms(lambda: compiled(*inputs))
                row["speedup_vs_compile"] = row["torch_compile_ms"] / row["kernel_ms"]
            except Exception as e:  # noqa: BLE001
                row["torch_compile_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rows.append(row)
    return rows


# ---------------------------------------------------------------- main

def evaluate(problem_path: str, candidate_path: str, bench: bool, vs_compile: bool) -> dict:
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "stage": "setup", "error": f"PyTorch won't load: {_first_line(e)}"}
    if not torch.cuda.is_available():
        return {"ok": False, "stage": "setup",
                "error": "No usable GPU: PyTorch can't see a CUDA or ROCm GPU on this machine. "
                         "Run `python -m kernelagent info` for details. " + COLAB_HINT}
    try:
        problem = load_module(problem_path, "ka_problem")
        missing = [n for n in ("reference", "make_inputs", "TEST_SHAPES") if not hasattr(problem, n)]
        if missing:
            return {"ok": False, "stage": "problem",
                    "error": f"The problem file is missing {', '.join(missing)}. See README, 'Writing a problem'."}
    except Exception:  # noqa: BLE001
        return {"ok": False, "stage": "problem", "error": _trace()}
    try:
        candidate = load_module(candidate_path, "ka_candidate")
    except ImportError as e:
        return {"ok": False, "stage": "import",
                "error": _trace() + f"\nHint: the kernel imports a package that isn't installed here ({e.name}). "
                         "Triton kernels need triton; CUDA C++ kernels need cupy."}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "stage": "import", "error": _err(e)}
    if not callable(getattr(candidate, "kernel_fn", None)):
        return {"ok": False, "stage": "import", "error": "The kernel file doesn't define a function named `kernel_fn`."}

    tests: list[dict] = []
    for i, shape in enumerate(problem.TEST_SHAPES):
        t = check_one(problem, candidate, shape, seed=i)
        tests.append(t)
        if t.get("fatal"):
            break  # the GPU context is broken; later shapes would fail for the wrong reason
    result: dict = {"ok": all(t["ok"] for t in tests) and len(tests) == len(problem.TEST_SHAPES), "tests": tests}
    if not result["ok"]:
        result["stage"] = next(t["stage"] for t in tests if not t["ok"])
        return result
    if bench:
        try:
            result["bench"] = benchmark(problem, candidate, vs_compile)
        except Exception as e:  # noqa: BLE001
            result.update(ok=False, stage="bench", error=_err(e))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", nargs="?")
    ap.add_argument("candidate", nargs="?")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--vs-compile", action="store_true")
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--measure", action="store_true", help="with --info: measure peak bandwidth and FLOP/s")
    a = ap.parse_args()
    if a.info:
        _emit(gpu_info(measure=a.measure))
        return
    if not (a.problem and a.candidate):
        ap.error("problem and candidate are required")
    try:
        _emit(evaluate(a.problem, a.candidate, a.bench, a.vs_compile))
    except BaseException as e:  # noqa: BLE001  -- always report something the parent can show
        _emit({"ok": False, "stage": "crash", "error": _err(e)})


if __name__ == "__main__":
    main()
