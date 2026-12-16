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
import os, re, secrets, subprocess, time, urllib.request
from IPython.display import HTML, display

PORT = 8000
for p in ("server", "tunnel"):  # running this cell again replaces the old server and link
    if p in globals():
        globals()[p].kill()
!pkill -f "cloudflared tunnel" || true

token = secrets.token_urlsafe(18)
env = {**os.environ, "KERNELAGENT_TOKEN": token, "PYTHONUNBUFFERED": "1"}
server = subprocess.Popen(["python", "-m", "kernelagent", "serve", "--port", str(PORT)], cwd=APP, env=env,
                          stdout=open("/content/kernelagent_server.log", "w"), stderr=subprocess.STDOUT)


def answers(url, timeout=10):
    try:
        return urllib.request.urlopen(url, timeout=timeout).status == 200
    except Exception:
        return False


for _ in range(60):  # wait for the server to come up
    if answers(f"http://localhost:{PORT}/", 2):
        break
    time.sleep(1)
else:
    raise RuntimeError("The kernelagent server didn't start. See the server logs at the bottom of the notebook.")

# Cloudflare quick tunnel: an https link that reaches this runtime. The access token protects it.
if not os.path.exists("/content/cloudflared"):
    !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /content/cloudflared
    !chmod +x /content/cloudflared
TUNNEL_LOG = "/content/cloudflared.log"


def start_tunnel(wait=150):
    # cloudflared prints its address before the link really works, so only trust the address once
    # it actually loads the app from the internet.
    proc = subprocess.Popen(["/content/cloudflared", "tunnel", "--url", f"http://localhost:{PORT}",
                             "--no-autoupdate", "--protocol", "http2"],
                            stdout=open(TUNNEL_LOG, "w"), stderr=subprocess.STDOUT)
    url, deadline = None, time.time() + wait
    while time.time() < deadline and proc.poll() is None:
        log = open(TUNNEL_LOG).read()
        m = re.search(r"https://[-a-z0-9]+\\.trycloudflare\\.com", log)
        url = m.group(0) if m else None
        # look the address up only once the tunnel says it's connected: asking DNS too early gets a
        # cached "doesn't exist" answer that delays everything
        if url and "Registered tunnel connection" in log and answers(url + "/"):
            return proc, url
        time.sleep(3)
    proc.kill()
    return None, url


print("Starting the public link (this can take a minute or two)...")
tunnel, url = start_tunnel()
if not tunnel:
    print("The first link didn't come up; trying a new one...")
    tunnel, url = start_tunnel()

if tunnel:
    link = f"{url}/#token={token}"
    display(HTML(f'<p style="font-size:16px">kernelagent is running on this GPU. '
                 f'<a href="{link}" target="_blank" rel="noopener">Open kernelagent</a></p>'
                 f'<p>The link includes your access token, so only share it with people you want '
                 f'using this GPU. It works until this runtime stops. The first page load takes about '
                 f'20 seconds while it measures the GPU.</p>'))
else:
    print("Cloudflare's free tunnel didn't come up from this runtime (it's a best-effort service).\\n"
          "Use the next cell to open the app through Colab's own proxy instead, or run this cell again.\\n"
          f"Tunnel log: {TUNNEL_LOG}")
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
