"""Command-line entry point: python -m kernelagent <command> ..."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    if os.name == "nt":
        os.system("")  # turn on ANSI colors in the Windows console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(prog="kernelagent",
                                 description="AI helper for writing fast, correct Triton and CUDA C++ kernels.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="have Claude write, test and optimize a kernel for a problem")
    p.add_argument("problem", type=Path, help="problem file, e.g. problems/softmax.py")
    p.add_argument("--backend", choices=["triton", "cuda"], default="triton")
    p.add_argument("--rounds", type=int, default=8, help="maximum write/test rounds (default 8)")
    p.add_argument("--patience", type=int, default=3, help="stop after this many rounds without a speedup")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="high")
    p.add_argument("--model", default=None, help="Claude model id (default claude-opus-5-5)")
    p.add_argument("--vs-compile", action="store_true", help="also benchmark torch.compile")
    p.add_argument("--quiet", action="store_true", help="don't print Claude's thinking summaries")

    e = sub.add_parser("eval", help="test and benchmark a kernel you wrote (no AI)")
    e.add_argument("problem", type=Path)
    e.add_argument("kernel", type=Path)
    e.add_argument("--vs-compile", action="store_true")

    x = sub.add_parser("explain", help="explain a Triton/CUDA kernel and suggest improvements")
    x.add_argument("file", type=Path)
    x.add_argument("-q", "--question", help="a specific question about the kernel")
    x.add_argument("--model", default=None)

    i = sub.add_parser("info", help="show GPU and library versions")
    i.add_argument("--measure", action="store_true", help="also measure peak bandwidth and FLOP/s")

    s = sub.add_parser("serve", help="start the web app on this machine's GPU")
    s.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other machines (default local only)")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--public-url", help="the address users open, if behind a tunnel or proxy")
    s.add_argument("--open", action="store_true", help="open the app in your browser")

    a = ap.parse_args()

    for attr in ("problem", "kernel", "file"):
        path = getattr(a, attr, None)
        if path is not None and not path.is_file():
            sys.exit(f"Error: {path} doesn't exist.")

    if a.cmd == "info":
        from .evaluate import check_summary, gpu_info
        info = gpu_info(measure=a.measure)
        print(check_summary(info))
        print("\nDetails:\n" + json.dumps({k: v for k, v in info.items() if k != "check"}, indent=2))
        sys.exit(0 if info["check"]["ok"] else 1)
    elif a.cmd == "serve":
        from .server import serve
        serve(a.host, a.port, a.public_url, open_browser=a.open)
    elif a.cmd == "eval":
        from .evaluate import evaluate, format_result
        result = evaluate(a.problem.resolve(), a.kernel.resolve(), bench=True, vs_compile=a.vs_compile)
        print(format_result(result))
        sys.exit(0 if result.get("ok") else 1)
    elif a.cmd == "run":
        from .agent import DEFAULT_MODEL, console_printer, run
        from .evaluate import check_summary, gpu_info
        info = gpu_info(measure=True)
        b = info["check"]["backends"][a.backend]
        if not info["check"]["ok"] or not b["ok"]:
            print(check_summary(info))
            sys.exit(f"Error: can't run the {a.backend} backend on this machine.")
        emit = (lambda e: e["type"] != "thinking" and console_printer(e)) if a.quiet else console_printer
        run(a.problem, backend=a.backend, rounds=a.rounds, model=a.model or DEFAULT_MODEL, effort=a.effort,
            vs_compile=a.vs_compile, patience=a.patience, emit=emit, gpu=info)
    elif a.cmd == "explain":
        from .agent import DEFAULT_MODEL, console_printer, explain
        explain(a.file.read_text(encoding="utf-8"), a.file.name, a.question, model=a.model or DEFAULT_MODEL,
                emit=console_printer)


if __name__ == "__main__":
    main()
