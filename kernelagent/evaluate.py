"""Parent-side wrapper: runs harness.py in a subprocess and formats its results."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

from .harness import RESULT_MARKER

DEFAULT_TIMEOUT_S = 600


def _run_harness(args: list[str], timeout: int) -> dict:
    cmd = [sys.executable, "-m", "kernelagent.harness", *args]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              cwd=Path(__file__).resolve().parent.parent)
    except subprocess.TimeoutExpired:
        return {"ok": False, "stage": "timeout",
                "error": f"evaluation took longer than {timeout}s (infinite loop, deadlock, or huge autotune sweep?)"}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            return json.loads(line[len(RESULT_MARKER):])
    tail = (proc.stderr or proc.stdout)[-4000:]
    hint = ("The process crashed outright. With GPU kernels that usually means an out-of-bounds memory "
            "access or a driver crash; check the masks and index math.")
    return {"ok": False, "stage": "crash",
            "error": f"{hint}\n(exit code {proc.returncode})\n{tail}".rstrip()}


# Only one evaluation touches the GPU at a time, so benchmarks don't disturb each other.
GPU_LOCK = threading.Lock()


def gpu_info(measure: bool = False) -> dict:
    """GPU details plus a `check` verdict. Never raises: problems come back as check errors."""
    with GPU_LOCK:
        info = _run_harness(["--info", "--measure"] if measure else ["--info"], timeout=300)
    if "check" not in info:  # the checker itself crashed or timed out
        info = {"cuda_available": False,
                "check": {"ok": False, "warnings": [],
                          "errors": [f"Checking the GPU failed: {info.get('error', 'unknown error')}"],
                          "backends": {b: {"ok": False, "reason": "GPU check failed."} for b in ("triton", "cuda")}}}
    return info


def check_summary(info: dict) -> str:
    """Plain-text verdict on what works on this GPU, for the terminal."""
    c = info["check"]
    lines = []
    if info.get("name"):
        lines.append(f"GPU: {info['name']} (compute capability {info.get('compute_capability')}, "
                     f"{info.get('total_memory_gb')} GB)")
    for name, label in (("triton", "Triton"), ("cuda", "CUDA C++")):
        b = c["backends"][name]
        lines.append(f"  {label}: {'ready' if b['ok'] else 'not available. ' + b['reason']}")
    lines += [f"Warning: {w}" for w in c["warnings"]]
    lines += [f"Error: {e}" for e in c["errors"]]
    return "\n".join(lines)


def evaluate(problem: Path, candidate: Path, bench: bool = True, vs_compile: bool = False,
             timeout: int = DEFAULT_TIMEOUT_S) -> dict:
    args = [str(problem), str(candidate)]
    if bench:
        args.append("--bench")
    if vs_compile:
        args.append("--vs-compile")
    with GPU_LOCK:
        return _run_harness(args, timeout)


def best_speedup(result: dict) -> float | None:
    """Geometric mean speedup over the reference across benchmark shapes."""
    rows = result.get("bench") or []
    if not result.get("ok") or not rows:
        return None
    prod = 1.0
    for r in rows:
        prod *= r["speedup_vs_reference"]
    return prod ** (1 / len(rows))


def format_result(result: dict) -> str:
    """Plain-text report, used both for the terminal and as feedback to Claude."""
    lines: list[str] = []
    if not result.get("ok"):
        lines.append(f"FAILED at stage: {result.get('stage')}")
        if result.get("error"):
            lines.append(result["error"].rstrip())
    tests = result.get("tests") or []
    if tests:
        passed = sum(t["ok"] for t in tests)
        lines.append(f"Correctness: {passed}/{len(tests)} test shapes passed")
        for t in tests:
            if not t["ok"]:
                lines.append(f"  FAIL {t['shape']}: [{t['stage']}] {t['error'].rstrip()}")
    if result.get("bench"):
        lines.append("Benchmark (median, L2 flushed):")
    for r in result.get("bench") or []:
        parts = [f"  {r['shape']}: kernel {r['kernel_ms']:.4f} ms, PyTorch {r['reference_ms']:.4f} ms, "
                 f"speedup {r['speedup_vs_reference']:.2f}x"]
        if "kernel_gbps" in r:
            parts.append(f", {r['kernel_gbps']:.1f} GB/s")
        if "kernel_tflops" in r:
            parts.append(f", {r['kernel_tflops']:.2f} TFLOP/s")
        if "torch_compile_ms" in r:
            parts.append(f", torch.compile {r['torch_compile_ms']:.4f} ms ({r['speedup_vs_compile']:.2f}x vs compile)")
        if "torch_compile_error" in r:
            parts.append(f", torch.compile failed: {r['torch_compile_error']}")
        lines.append("".join(parts))
    return "\n".join(lines)
