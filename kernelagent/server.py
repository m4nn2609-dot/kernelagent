"""Web server for the kernelagent UI. Runs wherever the GPU is: your PC, Colab, a cloud box.

    python -m kernelagent serve [--host 127.0.0.1] [--port 8000]

The server only compiles, tests and times kernels on its GPU, and hands out the GPU-aware prompts.
It never sees anyone's Claude API key: each user's browser keeps its own key and talks to the
Claude API directly. Every request needs the access token printed at startup, because this server
runs code on the machine it lives on.
"""
from __future__ import annotations

import ast
import hashlib
import mimetypes
import os
import re
import secrets
import threading
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import prompts
from .agent import DEFAULT_MODEL, FALLBACK_BETA, RESPONSE_SCHEMA
from .evaluate import best_speedup, check_summary, evaluate, format_result, gpu_info

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
PROBLEMS = ROOT / "problems"
EXAMPLES = ROOT / "examples"
RUNS = ROOT / "runs"

TOKEN = os.environ.get("KERNELAGENT_TOKEN") or secrets.token_urlsafe(18)

# Browsers only run module scripts served as JavaScript; Windows doesn't always know .mjs.
mimetypes.add_type("text/javascript", ".mjs")

app = FastAPI(title="kernelagent", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=WEB), name="static")


# ---------------------------------------------------------------- auth

@app.middleware("http")
async def require_token(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        given = request.headers.get("x-kernelagent-token", "")
        if not secrets.compare_digest(given, TOKEN):
            return JSONResponse({"detail": "Missing or wrong access token. Open the link the server printed."},
                                status_code=401)
    response = await call_next(request)
    # The page talks to the Claude API directly with the user's key, so lock down what it may load
    # and where it may send data.
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; "
        "connect-src 'self' https://api.anthropic.com; "
        "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    )
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------- GPU info (measured once, in the background)

_gpu: dict = {}
_gpu_ready = threading.Event()


def _load_gpu() -> None:
    try:
        _gpu.update(gpu_info(measure=True))
        print("\n" + check_summary(_gpu) + "\n", flush=True)
    finally:
        _gpu_ready.set()


threading.Thread(target=_load_gpu, daemon=True).start()


# ---------------------------------------------------------------- problems and examples

def _module_meta(path: Path) -> dict:
    src = path.read_text(encoding="utf-8")
    try:
        doc = ast.get_docstring(ast.parse(src)) or ""
    except SyntaxError:
        doc = ""
    return {"id": path.stem, "title": doc.split("\n")[0].rstrip("."), "source": src}


def _examples() -> list[dict]:
    out = []
    for p in sorted(EXAMPLES.glob("*.py")):
        meta = _module_meta(p)
        meta["backend"] = "cuda" if "cupy" in meta["source"] else "triton"
        out.append(meta)
    return out


def _safe(name: str, limit: int = 40) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", name)[:limit]


def _save_problem(name: str, source: str) -> Path:
    """Saves the (possibly edited) problem source under runs/problems/, named by content hash."""
    d = RUNS / "problems"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{_safe(name) or 'problem'}_{hashlib.sha256(source.encode()).hexdigest()[:8]}.py"
    path.write_text(source, encoding="utf-8")
    return path


# ---------------------------------------------------------------- API

class TestIn(BaseModel):
    problem_id: str = Field(max_length=100)
    problem_source: str = Field(max_length=200_000)
    code: str = Field(max_length=500_000)
    run: str | None = Field(default=None, max_length=80)     # set when the test is a round of a Claude run
    round: int | None = Field(default=None, ge=1, le=100)


class PromptIn(BaseModel):
    backend: str = Field(pattern="^(triton|cuda)$")
    problem_source: str = Field(max_length=200_000)
    rounds: int = Field(ge=1, le=20)


class FeedbackIn(BaseModel):
    round: int = Field(ge=1, le=100)
    rounds: int = Field(ge=1, le=100)
    report: str = Field(max_length=200_000)
    best: str | None = Field(default=None, max_length=200_000)


@app.get("/api/info")
def info():
    _gpu_ready.wait(timeout=600)
    return {"gpu": _gpu, "problems": [_module_meta(p) for p in sorted(PROBLEMS.glob("*.py"))],
            "examples": _examples(),
            "claude": {"model": DEFAULT_MODEL, "fallback_beta": FALLBACK_BETA, "schema": RESPONSE_SCHEMA,
                       "explain_system": prompts.EXPLAIN_SYSTEM}}


def _require_gpu(backend: str | None = None) -> None:
    """Fails fast, with the reason, when this machine's GPU can't do what was asked."""
    _gpu_ready.wait(timeout=600)
    check = _gpu.get("check") or {}
    if not check.get("ok"):
        raise HTTPException(503, " ".join(check.get("errors") or ["This server has no usable GPU."]))
    if backend and not check["backends"][backend]["ok"]:
        name = "Triton" if backend == "triton" else "CUDA C++"
        raise HTTPException(400, f"{name} isn't available on this GPU: {check['backends'][backend]['reason']}")


@app.post("/api/prompts")
def prompt(body: PromptIn):
    """The system prompt (tuned to this GPU's architecture) and first message for a Claude run."""
    _require_gpu(body.backend)
    return {"system": prompts.system_prompt(body.backend, _gpu),
            "first_message": prompts.first_message(body.problem_source, body.rounds)}


@app.post("/api/feedback")
def feedback(body: FeedbackIn):
    return {"text": prompts.feedback_message(body.round, body.rounds, body.report, body.best)}


@app.post("/api/test")
def test_kernel(body: TestIn):
    _require_gpu()
    problem = _save_problem(body.problem_id, body.problem_source)
    if body.run and body.round:
        cand = RUNS / "web" / (_safe(body.run, 80) or "run") / f"round{body.round:02d}.py"
    else:
        cand = RUNS / "manual" / f"kernel_{datetime.now():%Y%m%d-%H%M%S-%f}.py"
    cand.parent.mkdir(parents=True, exist_ok=True)
    cand.write_text(body.code, encoding="utf-8")
    result = evaluate(problem, cand, bench=True)
    return {"result": result, "report": format_result(result), "speedup": best_speedup(result)}


# ---------------------------------------------------------------- entry point

def serve(host: str = "127.0.0.1", port: int = 8000, public_url: str | None = None,
          open_browser: bool = False) -> None:
    import uvicorn

    base = public_url or f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"
    link = f"{base.rstrip('/')}/#token={TOKEN}"
    print("\n  kernelagent is starting. Open this link (it includes your access token):\n")
    print(f"    {link}\n", flush=True)
    if open_browser:
        import webbrowser

        threading.Timer(1.5, lambda: webbrowser.open(link)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
