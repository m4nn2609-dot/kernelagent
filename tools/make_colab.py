"""Builds colab/kernelagent_colab.ipynb: a self-contained notebook that runs the whole app on a
Colab GPU. The app's source is embedded in the notebook, so nothing else needs to be uploaded.

    python tools/make_colab.py
"""
from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "colab" / "kernelagent_colab.ipynb"
INCLUDE = ["kernelagent", "problems", "examples", "README.md", "requirements.txt"]


def bundle() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = ROOT / item
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            for f in files:
                if "__pycache__" in f.parts:
                    continue
                z.write(f, f.relative_to(ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode()


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def build() -> dict:
    payload = bundle()
    cells = [
        md("""
# kernelagent on a Colab GPU

This notebook runs kernelagent on the GPU Colab gives you, and opens it in your browser.

1. **Runtime → Change runtime type → T4 GPU** (or any GPU), then **Save**.
2. **Runtime → Run all**.
3. Click the link that appears at the bottom.

Each person who opens the app adds their own Claude API key there, if they want Claude to write
kernels. The key stays in their browser and goes straight to Anthropic: this Colab runtime never
receives it. Testing your own kernels needs no key.
"""),
        code("""
# Check that this runtime has a GPU
!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
"""),
        code("""
# Install what Colab doesn't already have (PyTorch and Triton come preinstalled)
!pip -q install fastapi "uvicorn[standard]" anthropic cupy-cuda12x
"""),
        code(f"""
# Unpack the app (its source is embedded in this notebook)
import base64, io, zipfile, pathlib
APP = pathlib.Path("/content/kernelagent")
APP.mkdir(exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(APP)
print("Unpacked to", APP)
""".replace("PAYLOAD", "_PAYLOAD")),
        code("""
# Start the server and a secure public link to it
import os, re, secrets, subprocess, threading, time
from IPython.display import HTML, display

PORT = 8000
token = secrets.token_urlsafe(18)
env = {**os.environ, "KERNELAGENT_TOKEN": token, "PYTHONUNBUFFERED": "1"}
server = subprocess.Popen(["python", "-m", "kernelagent", "serve", "--port", str(PORT)], cwd=APP, env=env,
                          stdout=open("/content/kernelagent_server.log", "w"), stderr=subprocess.STDOUT)

# Cloudflare quick tunnel: an https link that reaches this runtime. The access token protects it.
if not os.path.exists("/content/cloudflared"):
    !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /content/cloudflared
    !chmod +x /content/cloudflared
tunnel = subprocess.Popen(["/content/cloudflared", "tunnel", "--url", f"http://localhost:{PORT}", "--no-autoupdate"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
url, deadline = None, time.time() + 60
for line in tunnel.stdout:
    m = re.search(r"https://[-a-z0-9]+\\.trycloudflare\\.com", line)
    if m:
        url = m.group(0)
        break
    if time.time() > deadline:
        break
threading.Thread(target=lambda: [None for _ in tunnel.stdout], daemon=True).start()  # keep the pipe drained

if url:
    link = f"{url}/#token={token}"
    display(HTML(f'<p style="font-size:16px">kernelagent is running on this GPU. '
                 f'<a href="{link}" target="_blank" rel="noopener">Open kernelagent</a></p>'
                 f'<p>The link includes your access token, so only share it with people you want '
                 f'using this GPU. It works until this runtime stops. The first page load takes about '
                 f'20 seconds while it measures the GPU.</p>'))
else:
    print("The public link didn't start. Use the cell below to open the app through Colab instead.")
"""),
        md("""
If the public link doesn't work (for example on a network that blocks it), run the next cell to
open the app through Colab's own proxy. That link only works in your browser.
"""),
        code("""
from google.colab import output
output.serve_kernel_port_as_window(PORT, path=f"/#token={token}", anchor_text="Open kernelagent through Colab")
"""),
        md("Server logs, if something goes wrong:"),
        code("!tail -n 40 /content/kernelagent_server.log"),
    ]
    # the payload goes in its own variable cell so the visible cells stay readable
    cells.insert(3, code(f'_PAYLOAD = "{payload}"  # the app\'s source code, zipped'))
    return {
        "cells": cells,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0,
    }


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB)")
