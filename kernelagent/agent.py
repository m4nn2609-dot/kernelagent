"""The write -> test -> benchmark -> refine loop, driven by Claude.

Progress is reported as events (plain dicts) through an `emit` callback, so the same loop
powers both the terminal (see `console_printer`) and the web UI (see server.py).
"""
from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import anthropic

from . import prompts
from .evaluate import best_speedup, evaluate, format_result, gpu_info

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
IMPROVEMENT_THRESHOLD = 1.02  # a new version must be 2% faster to count as better

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "code": {"type": "string"},
        "done": {"type": "boolean"},
    },
    "required": ["analysis", "code", "done"],
    "additionalProperties": False,
}

Emit = Callable[[dict], None]


class Stopped(Exception):
    """Raised when the user asks a run to stop."""


def _never() -> bool:
    return False


def _stream_claude(client: anthropic.Anthropic, *, model: str, effort: str, system: str, messages: list,
                   json_output: bool, emit: Emit, round_no: int | None = None,
                   should_stop: Callable[[], bool] = _never):
    """One streamed request. Thinking summaries and text are emitted live; returns the final message."""
    output_config: dict = {"effort": effort}
    if json_output:
        output_config["format"] = {"type": "json_schema", "schema": RESPONSE_SCHEMA}
    with client.beta.messages.stream(
        model=model,
        max_tokens=64000,
        betas=[FALLBACK_BETA],
        fallbacks="default",  # if a safety classifier declines, retry on a fallback model
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        thinking={"type": "adaptive", "display": "summarized"},
        output_config=output_config,
        cache_control={"type": "ephemeral"},  # cache the growing conversation between rounds
        messages=messages,
    ) as stream:
        for event in stream:
            if should_stop():
                raise Stopped()
            if event.type == "content_block_delta":
                if event.delta.type == "thinking_delta":
                    emit({"type": "thinking", "round": round_no, "text": event.delta.thinking})
                elif event.delta.type == "text_delta" and not json_output:
                    emit({"type": "text", "text": event.delta.text})
        return stream.get_final_message()


def _text_of(message) -> str:
    return "".join(b.text for b in message.content if b.type == "text")


def make_client() -> anthropic.Anthropic:
    return anthropic.Anthropic(max_retries=4)


def api_error_text(e: Exception) -> str:
    if isinstance(e, anthropic.AuthenticationError):
        return "The API key was rejected. Check ANTHROPIC_API_KEY."
    if isinstance(e, anthropic.PermissionDeniedError):
        return "This API key doesn't have access to the model."
    if isinstance(e, anthropic.RateLimitError):
        return "Rate limited by the API. Wait a minute and try again."
    if isinstance(e, anthropic.BadRequestError) and "credit balance" in str(e):
        return "Your API credit balance is too low. Add credits in the Console under Billing."
    if isinstance(e, anthropic.APIConnectionError):
        return "Couldn't reach the Claude API. Check your internet connection."
    if isinstance(e, anthropic.APIStatusError):
        return f"Claude API error ({e.status_code}): {e.message}"
    if "Could not resolve authentication method" in str(e) or "api_key" in str(e):
        return "No API key found. Set ANTHROPIC_API_KEY and restart."
    return f"{type(e).__name__}: {e}"


def run(problem: Path, backend: str = "triton", rounds: int = 8, model: str = DEFAULT_MODEL,
        effort: str = "high", vs_compile: bool = False, patience: int = 3,
        out_dir: Path = Path("runs"), emit: Emit = print,
        should_stop: Callable[[], bool] = _never, gpu: dict | None = None) -> dict:
    """Runs the optimization loop. Returns a summary dict (also emitted as the `done` event)."""
    problem = problem.resolve()
    run_dir = (out_dir / f"{problem.stem}-{backend}-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"type": "done", "run_dir": str(run_dir), "best_round": None, "best_speedup": None,
                     "reason": ""}
    log: list[dict] = []

    try:
        if gpu is None:
            emit({"type": "status", "text": "Checking the GPU and measuring its peak speed"})
            gpu = gpu_info(measure=True)
        if not gpu.get("cuda_available"):
            raise RuntimeError(f"CUDA isn't available to PyTorch: {gpu}")
        emit({"type": "gpu", "info": gpu})
        if backend == "cuda" and gpu.get("cupy") == "unavailable":
            raise RuntimeError("The CUDA C++ backend needs CuPy: pip install cupy-cuda12x[ctk]")

        emit({"type": "status", "text": f"Writing a {'Triton' if backend == 'triton' else 'CUDA C++'} kernel "
                                        f"for {gpu.get('name')}"})
        client = make_client()
        system = prompts.system_prompt(backend, gpu)
        messages: list = [{"role": "user", "content": prompts.first_message(problem.read_text(), rounds)}]
        best: dict | None = None
        since_improvement = 0

        for r in range(1, rounds + 1):
            emit({"type": "round_start", "round": r, "rounds": rounds})
            t0 = time.time()
            msg = _stream_claude(client, model=model, effort=effort, system=system, messages=messages,
                                 json_output=True, emit=emit, round_no=r, should_stop=should_stop)
            emit({"type": "status", "round": r,
                  "text": f"Claude finished in {time.time() - t0:.0f}s ({msg.usage.output_tokens} output tokens)"})

            if msg.stop_reason == "refusal":
                summary["reason"] = "The model declined this request."
                break
            messages.append({"role": "assistant", "content": msg.content})
            if msg.stop_reason == "max_tokens":
                emit({"type": "status", "round": r, "text": "The reply was cut off; asking for a shorter one."})
                messages.append({"role": "user", "content": "Your reply was cut off. Send a shorter version."})
                continue
            try:
                reply = json.loads(_text_of(msg))
            except json.JSONDecodeError:
                messages.append({"role": "user", "content": "Your reply wasn't valid JSON. Send it again."})
                continue

            cand = run_dir / f"round{r:02d}.py"
            cand.write_text(reply["code"], encoding="utf-8")
            emit({"type": "plan", "round": r, "analysis": reply["analysis"], "code": reply["code"],
                  "file": str(cand)})

            if should_stop():
                raise Stopped()
            emit({"type": "status", "round": r, "text": "Compiling, testing and benchmarking on the GPU"})
            result = evaluate(problem, cand, bench=True, vs_compile=vs_compile)
            report = format_result(result)
            speed = best_speedup(result)
            emit({"type": "result", "round": r, "result": result, "report": report, "speedup": speed})
            log.append({"round": r, "ok": result.get("ok"), "speedup": speed, "analysis": reply["analysis"],
                        "result": result})

            if speed is not None and (best is None or speed > best["speedup"] * IMPROVEMENT_THRESHOLD):
                best = {"round": r, "speedup": speed, "report": report}
                shutil.copy(cand, run_dir / "best.py")
                since_improvement = 0
                summary.update(best_round=r, best_speedup=speed)
                emit({"type": "best", "round": r, "speedup": speed})
            else:
                since_improvement += 1

            if best and (reply["done"] or since_improvement >= patience):
                summary["reason"] = ("Claude judged the kernel close to the hardware limit." if reply["done"]
                                     else f"No speedup in the last {patience} rounds.")
                break
            if r == rounds:
                summary["reason"] = f"Used all {rounds} rounds."
                break
            best_txt = f"Round {best['round']}, {best['speedup']:.2f}x:\n{best['report']}" if best else None
            messages.append({"role": "user", "content": prompts.feedback_message(r, rounds, report, best_txt)})
    except Stopped:
        summary["reason"] = "Stopped."
    except Exception as e:  # noqa: BLE001
        summary["reason"] = api_error_text(e)
        emit({"type": "error", "text": summary["reason"]})

    (run_dir / "log.json").write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
    emit(summary)
    return summary


def explain(code: str, filename: str = "kernel.py", question: str | None = None, model: str = DEFAULT_MODEL,
            effort: str = "medium", emit: Emit = print, should_stop: Callable[[], bool] = _never) -> None:
    numbered = "\n".join(f"{i + 1:4d} | {line}" for i, line in enumerate(code.splitlines()))
    ask = question or "Explain this kernel and how to make it faster."
    try:
        msg = _stream_claude(make_client(), model=model, effort=effort, system=prompts.EXPLAIN_SYSTEM,
                             messages=[{"role": "user",
                                        "content": f"{ask}\n\n`{filename}`:\n```\n{numbered}\n```"}],
                             json_output=False, emit=emit, should_stop=should_stop)
        if msg.stop_reason == "refusal":
            emit({"type": "error", "text": "The model declined this request."})
    except Stopped:
        pass
    except Exception as e:  # noqa: BLE001
        emit({"type": "error", "text": api_error_text(e)})
    emit({"type": "done"})


# ---------------------------------------------------------------- terminal output

DIM, RESET, BOLD, GREEN, RED = "\033[2m", "\033[0m", "\033[1m", "\033[32m", "\033[31m"


def console_printer(event: dict) -> None:
    t = event["type"]
    if t == "thinking":
        print(f"{DIM}{event['text']}{RESET}", end="", flush=True)
    elif t == "text":
        print(event["text"], end="", flush=True)
    elif t == "status":
        print(f"\n{DIM}{event['text']}{RESET}")
    elif t == "gpu":
        g = event["info"]
        print(f"  {g.get('name')} (sm_{g.get('compute_capability', '?').replace('.', '')}), torch {g.get('torch')}, "
              f"triton {g.get('triton')}, cupy {g.get('cupy')}")
    elif t == "round_start":
        print(f"\n{BOLD}=== Round {event['round']}/{event['rounds']}: Claude is writing a kernel ==={RESET}")
    elif t == "plan":
        print(f"\n{BOLD}Plan:{RESET} {event['analysis']}")
    elif t == "result":
        print(f"{GREEN if event['result'].get('ok') else RED}{event['report']}{RESET}")
    elif t == "best":
        print(f"{GREEN}New best: {event['speedup']:.2f}x faster than PyTorch.{RESET}")
    elif t == "error":
        print(f"\n{RED}{event['text']}{RESET}")
    elif t == "done":
        if "run_dir" in event:
            print(f"\n{BOLD}Done.{RESET} {event['reason']} All rounds are saved in {event['run_dir']}")
            if event["best_round"]:
                print(f"{GREEN}Best kernel: round {event['best_round']}, "
                      f"{event['best_speedup']:.2f}x faster than PyTorch (best.py){RESET}")
            else:
                print(f"{RED}No correct kernel was found.{RESET}")
        else:
            print()
