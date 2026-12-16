# kernelagent

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m4nn2609-dot/kernelagent/blob/main/colab/kernelagent_colab.ipynb)

An AI helper for GPU kernel programming in **Triton** and **CUDA C++**. It runs on **your own GPU**:
your PC, Google Colab, or a cloud machine. Bring an NVIDIA GPU (or an AMD GPU for Triton) and your
own Claude API key.

You describe an operation as a small PyTorch reference function. Claude writes a kernel, the GPU
compiles it, checks it against the reference on several shapes (including awkward ones) and times
it. The results go back to Claude, which fixes bugs and optimizes over several rounds. The app shows
each kernel on a ruler against the fastest your GPU measured, so you can see how close it gets.

```
problem.py ──► Claude writes kernel ──► compile ──► correctness tests ──► benchmark
                     ▲                                                     │
                     └──────────── errors, timings, GB/s ◄─────────────────┘
```

Nothing is tied to one GPU. On startup the app reads the GPU's architecture (sm_75 T4, sm_80 A100,
sm_86/89 consumer cards, sm_90 H100 and newer), measures its real bandwidth and matmul speed, and
tells Claude which features that architecture has.

## Will it work on my GPU?

Run `python -m kernelagent info`. It compiles and runs a real test kernel with each backend and
tells you, in plain words, what works:

| You have | What happens |
|---|---|
| NVIDIA GPU, compute capability 8.0+ (RTX 30/40/50, A100, H100, L4…) | Triton and CUDA C++ both work |
| NVIDIA GPU, 7.0–7.9 (T4, RTX 20, V100) | Both work; some newer Triton features (bf16, tf32) don't |
| NVIDIA GPU older than 7.0 | CUDA C++ only; Triton needs 7.0+ |
| AMD GPU with ROCm PyTorch | Triton only |
| No GPU, CPU-only PyTorch, driver too old, GPU hidden | A clear error saying what's wrong and how to fix it, with Colab as a fallback |

Kernel failures get explained too: out-of-bounds memory access, running out of GPU memory, asking
for more shared memory or registers than the GPU has, and missing packages.

## Run it on Google Colab (no install)

1. Click **Open in Colab** above (or upload `colab/kernelagent_colab.ipynb` at
   https://colab.research.google.com).
2. **Runtime → Change runtime type → T4 GPU** (free) or any other GPU.
3. **Runtime → Run all** (choose **Run anyway** if Colab warns the notebook isn't from Google),
   then click **Open kernelagent**.

The notebook has the whole app inside it. It starts the server on Colab's GPU and opens it through
Colab's own proxy, a link that works in your browser while you're signed in to Google. To let
other people use your Colab GPU, the notebook has an optional public link (a Cloudflare quick
tunnel); it's off by default because Cloudflare's free tunnels don't always come up from Colab,
and anyone with that link can use the GPU.

## Run it on your PC

Needs a GPU (see above) and Python 3.10+. On Windows, keep the environment on a **short path**:
CuPy's DLLs fail to load ("The filename or extension is too long") when it's deeply nested.

```powershell
git clone https://github.com/m4nn2609-dot/kernelagent
cd kernelagent
python -m venv $HOME\.venvs\kernelagent
& $HOME\.venvs\kernelagent\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m kernelagent info
python -m kernelagent serve --open
```

On Linux, activate with `source ~/.venvs/kernelagent/bin/activate`, and use the PyTorch install
command from https://pytorch.org that matches your CUDA or ROCm version.

On Windows, after setup, double-click `start-windows.bat` to start it. The server only listens on
your own machine (`127.0.0.1`) unless you pass `--host 0.0.0.0`.

## Claude API key: each user brings their own

Testing your own kernels needs no key. To have Claude write and explain kernels, each user creates a
key at https://platform.claude.com/keys/api-keys (API usage is billed separately from claude.ai
plans) and clicks **Add your Claude API key** in the app.

- **The key never reaches the GPU server.** The page talks to the Claude API directly from the
  user's browser over HTTPS; the server only builds prompts and tests kernels. Whoever runs the
  server (a friend's Colab, for example) can't see or use anyone's key.
- **Saved encrypted, or not at all.** With "Remember" ticked, the key is stored encrypted with
  AES-256-GCM, using an encryption key the browser keeps and won't export. Unticked, it lives only in
  the open tab.
- **No outside code.** The Anthropic SDK (`@anthropic-ai/sdk@1.16.0`) is bundled into the app at
  `kernelagent/web/vendor/`, so the page loads no scripts from a CDN. `VENDOR.txt` there records the
  npm hash it was checked against and the bundle's SHA-256; `python tools/vendor_sdk.py` rebuilds it.
- **Locked-down page.** The server sends a Content Security Policy that only lets the page run
  scripts from itself and send data to itself and `api.anthropic.com`.
- A Claude run happens in the browser tab, so keep the tab open until it finishes.
- Each Colab link is a new address, so you add your key again for each new link.

The command line (`python -m kernelagent run` / `explain`) reads `ANTHROPIC_API_KEY` from the
environment as usual.

## Using the app

- **Problem**: pick softmax, fused add + RMSNorm or matmul + GELU, edit them, or start from
  **Blank** to describe your own operation.
- **Claude optimizes**: choose Triton or CUDA C++, the number of rounds and effort, and start.
  You see Claude's reasoning live, its plan, each round's test results and timing, and the code.
- **Your kernel**: write or paste a kernel, **Test on this GPU** for correctness and speed, or
  **Explain with Claude** for a walkthrough and optimization ideas.

Every round is saved under `runs/`.

## Command line

| Command | What it does |
|---|---|
| `python -m kernelagent serve` | Start the web app |
| `python -m kernelagent run problems/softmax.py [--backend cuda]` | Optimize in the terminal |
| `python -m kernelagent eval problems/softmax.py my_kernel.py` | Test and time your own kernel |
| `python -m kernelagent explain my_kernel.py [-q "why is this slow?"]` | Explain a kernel |
| `python -m kernelagent info --measure` | Show the GPU and measure its peak speed |

## Writing a problem

```python
def reference(*inputs):                # PyTorch: defines the exact semantics
def make_inputs(**shape, seed=0):      # returns a tuple of CUDA tensors
TEST_SHAPES = [dict(...), ...]         # checked for correctness: include tiny and odd sizes
BENCH_SHAPES = [dict(...), ...]        # timed
ATOL, RTOL = 1e-4, 1e-4                # tolerance for the comparison
def bytes_moved(**shape): ...          # optional: GB/s on the ruler (memory-bound ops)
def flops(**shape): ...                # optional: TFLOP/s on the ruler (compute-bound ops)
```

A kernel file defines `kernel_fn(*inputs)` with the same arguments and outputs as `reference`. See
`examples/`. CUDA C++ kernels compile at runtime with NVRTC through CuPy, so no `nvcc` is needed.

## How it stays safe and honest

- The web app needs the access token printed at startup for every request, because it runs code
  on the GPU machine.
- Every kernel runs in a separate process with a timeout, so a crash, hang or illegal memory access
  can't take down the app. Only one kernel uses the GPU at a time, so timings don't interfere.
- Correctness is checked on every test shape (NaN checks, and a check that inputs weren't changed
  in place) before anything is timed. Benchmarks use CUDA events, take the median and flush the
  L2 cache between runs.
- Claude-written code runs on the GPU machine. Read kernels before using them elsewhere.

## Rebuilding the Colab notebook

After changing the code, run `python tools/make_colab.py` to embed the new version in
`colab/kernelagent_colab.ipynb`.

## License

kernelagent is released under the MIT License (see `LICENSE`). The bundled Anthropic SDK and the
packages inside it (`kernelagent/web/vendor/`) keep their own licenses (Apache-2.0 and MIT); their
license files are in `kernelagent/web/vendor/licenses/`, and `VENDOR.txt` lists each package.
