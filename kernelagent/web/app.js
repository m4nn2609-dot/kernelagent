{
// ------------------------------------------------------------------ helpers

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const store = {
  get(k, d) { try { const v = localStorage.getItem("ka." + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("ka." + k, JSON.stringify(v)); } catch { /* storage unavailable */ } },
};
const fmt = (x, d = 2) => (x == null || !isFinite(x) ? "–" : Number(x).toFixed(d));
const shapeText = (s) => Object.entries(s).map(([k, v]) => `${k}=${v}`).join(", ");
let raf = 0;
const schedule = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; render(); }); };

// ------------------------------------------------------------------ connection

const tokenKey = "token@" + location.host;
let token = store.get(tokenKey, "");
function tokenFromHash() {
  const m = location.hash.match(/token=([\w-]+)/);
  if (!m) return false;
  token = m[1];
  store.set(tokenKey, token);
  history.replaceState(null, "", location.pathname);  // keep the token out of the address bar
  return true;
}
tokenFromHash();
window.addEventListener("hashchange", () => {
  if (tokenFromHash()) { if ($("connectDialog").open) $("connectDialog").close(); boot(); }
});

class AuthError extends Error {}

async function api(path, body) {
  const res = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "X-KernelAgent-Token": token, ...(body !== undefined ? { "Content-Type": "application/json" } : {}) },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (res.status === 401) throw new AuthError();
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${res.status})`);
  return data;
}

// ------------------------------------------------------------------ code editor (textarea over highlighted pre)

const KW = "def|class|return|if|elif|else|for|while|in|import|from|as|with|not|and|or|is|None|True|False|lambda|try|except|finally|raise|pass|break|continue|yield|assert|extern|__global__|__device__|__shared__|const|int|float|void|unsigned|struct|template|typename|auto";
const TOKEN_RE = new RegExp(
  String.raw`("""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|[rbf]?"(?:\\.|[^"\\\n])*"?|[rbf]?'(?:\\.|[^'\\\n])*'?)` + // 1 string
  String.raw`|(#[^\n]*|//[^\n]*)` +                                                                             // 2 comment
  String.raw`|(@[\w.]+)` +                                                                                      // 3 decorator
  String.raw`|\b(0x[0-9a-fA-F]+|\d+\.?\d*(?:[eE][+-]?\d+)?f?)\b` +                                             // 4 number
  String.raw`|\b(${KW})\b` +                                                                                    // 5 keyword
  String.raw`|\b([A-Za-z_]\w*)(?=\s*\()`,                                                                       // 6 call
  "g");
const CLS = [null, "s", "c", "d", "n", "k", "f"];

function highlight(src) {
  let out = "", last = 0;
  for (const m of src.matchAll(TOKEN_RE)) {
    out += esc(src.slice(last, m.index));
    const g = m.findIndex((x, i) => i > 0 && x !== undefined);
    out += `<span class="tok-${CLS[g]}">${esc(m[0])}</span>`;
    last = m.index + m[0].length;
  }
  return out + esc(src.slice(last)) + "\n";
}

function makeEditor(host, label, onChange) {
  host.innerHTML = `<pre aria-hidden="true"></pre><textarea spellcheck="false" autocapitalize="off" autocomplete="off" aria-label="${esc(label)}"></textarea>`;
  const pre = host.querySelector("pre"), ta = host.querySelector("textarea");
  const paint = () => { pre.innerHTML = highlight(ta.value); pre.scrollTop = ta.scrollTop; pre.scrollLeft = ta.scrollLeft; };
  ta.addEventListener("input", () => { paint(); onChange(ta.value); });
  ta.addEventListener("scroll", () => { pre.scrollTop = ta.scrollTop; pre.scrollLeft = ta.scrollLeft; });
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Tab" && !e.shiftKey && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      ta.setRangeText("    ", ta.selectionStart, ta.selectionEnd, "end");
      paint(); onChange(ta.value);
    }
  });
  return {
    get value() { return ta.value; },
    set value(v) { ta.value = v; ta.scrollTop = 0; paint(); },
  };
}

// ------------------------------------------------------------------ starters

const BLANK_PROBLEM = `"""Describe your operation in one line."""
import torch


def reference(x):
    # Write the operation in plain PyTorch. This defines the correct answer.
    return torch.relu(x) * 2


def make_inputs(N, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(N, generator=g, device="cuda"),)


TEST_SHAPES = [dict(N=1), dict(N=1000), dict(N=1 << 20)]   # checked for correctness
BENCH_SHAPES = [dict(N=1 << 24)]                           # timed
ATOL, RTOL = 1e-5, 1e-5


def bytes_moved(N):   # optional: lets the page show GB/s against this GPU's peak
    return 2 * N * 4
`;

const STARTER_KERNEL = `import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, tl.maximum(x, 0.0) * 2, mask=mask)


def kernel_fn(x):
    # Same arguments as reference(), same outputs.
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    _kernel[(triton.cdiv(n, 1024),)](x, y, n, BLOCK=1024)
    return y
`;

// ------------------------------------------------------------------ state

const S = {
  info: null,
  problemId: store.get("problem", "softmax"),
  edits: store.get("edits", {}),          // problem id -> edited source
  tab: "opt",
  job: null, events: [],                  // optimize job
  sel: null, userPicked: false, thinkingOpen: null,   // null: open while Claude is writing, then closed
  mine: null, testing: false,             // last manual test
  explainJob: null, explainEvents: [],
  apiKey: null,                           // the user's Claude key: in memory, and encrypted at rest if remembered
  seenPads: new Set(),
};

const problemEditor = makeEditor($("problemEditor"), "Problem source", (v) => {
  S.edits[S.problemId] = v;
  store.set("edits", S.edits);
  renderProblems();
});
const kernelEditor = makeEditor($("kernelEditor"), "Your kernel source", (v) => store.set("kernel", v));
kernelEditor.value = store.get("kernel", STARTER_KERNEL);

function problems() {
  const list = S.info?.problems ?? [];
  return [...list, { id: "blank", title: "Your own operation", source: BLANK_PROBLEM, metric: "gbps" }];
}
const currentProblem = () => problems().find((p) => p.id === S.problemId) ?? problems()[0];
const problemSource = () => S.edits[S.problemId] ?? currentProblem()?.source ?? "";
function currentMetric() {
  const src = problemSource();
  return /def\s+bytes_moved\s*\(/.test(src) ? "gbps" : /def\s+flops\s*\(/.test(src) ? "tflops" : null;
}

// ------------------------------------------------------------------ events -> rounds

function digest(events) {
  const rounds = new Map();
  const d = { rounds, status: "", error: null, done: null };
  for (const e of events) {
    if (!e) continue;
    const r = e.round != null ? rounds.get(e.round) : null;
    switch (e.type) {
      case "round_start": rounds.set(e.round, { n: e.round, phase: "writing", thinking: "" }); break;
      case "thinking": if (r) r.thinking += e.text; break;
      case "status": d.status = e.text; if (r) r.note = e.text; break;
      case "plan": if (r) Object.assign(r, { phase: "testing", analysis: e.analysis, code: e.code }); break;
      case "result": if (r) Object.assign(r, { phase: "done", result: e.result, speedup: e.speedup }); break;
      case "best": for (const x of rounds.values()) x.best = false; if (r) r.best = true; break;
      case "error": d.error = e.text; break;
      case "done": d.done = e; break;
    }
  }
  return d;
}

// ------------------------------------------------------------------ rendering

function render() {
  renderSpec();
  renderProblems();
  renderOpt();
  renderMine();
  renderRuler();
}

function renderSpec() {
  const g = S.info?.gpu;
  const rows = [];
  if (!S.info) rows.push(["GPU", "Checking this GPU…"]);
  else if (!g?.cuda_available) rows.push(["GPU", "No usable GPU"]);
  else {
    const arch = g.vendor === "amd" ? `AMD ${g.gcnArchName ?? ""}` : `sm_${String(g.compute_capability).replace(".", "")}`;
    rows.push(["GPU", g.name], ["Architecture", `${arch}, ${g.sm_count} compute units`],
      ["Memory", `${fmt(g.total_memory_gb, 1)} GB`]);
    if (g.measured?.copy_gbps) rows.push(["Measured bandwidth", `${fmt(g.measured.copy_gbps, 0)} GB/s`]);
    if (g.measured?.fp16_matmul_tflops) rows.push(["Measured fp16 matmul", `${fmt(g.measured.fp16_matmul_tflops, 1)} TFLOP/s`]);
  }
  $("spec").innerHTML = rows.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("");

  const kb = $("keyBtn");
  if (S.info) {
    kb.hidden = false;
    kb.textContent = S.apiKey ? "Your Claude key is added" : "Add your Claude API key";
    kb.classList.toggle("ok", !!S.apiKey);
  }
  // what this GPU can and can't do, from the server's check
  const check = g?.check;
  const alert = $("gpuAlert");
  if (check) {
    alert.hidden = !check.errors.length && !check.warnings.length;
    alert.innerHTML = check.errors.map((e) => `<div class="err"><b>This GPU can't run kernels</b>${esc(e)}</div>`).join("")
      + check.warnings.map((w) => `<div class="warn">${esc(w)}</div>`).join("");
    for (const name of ["triton", "cuda"]) {
      const input = document.querySelector(`input[name=backend][value=${name}]`);
      const b = check.backends[name];
      input.disabled = !b.ok;
      input.parentElement.title = b.ok ? "" : b.reason;
    }
    // if the remembered language isn't available here, switch to one that is
    const chosen = document.querySelector("input[name=backend]:checked");
    if (chosen?.disabled) {
      const other = document.querySelector("input[name=backend]:not(:disabled)");
      if (other) other.checked = true;
    }
  }
}

function backendProblem() {
  const check = S.info?.gpu?.check;
  if (!check) return null;
  if (!check.ok) return check.errors.join(" ");
  const name = document.querySelector("input[name=backend]:checked")?.value;
  const b = check.backends[name];
  return b && !b.ok ? `${name === "cuda" ? "CUDA C++" : "Triton"} isn't available on this GPU: ${b.reason}` : null;
}

function renderProblems() {
  $("problems").innerHTML = problems().map((p) => {
    const edited = S.edits[p.id] != null && S.edits[p.id] !== p.source;
    return `<button type="button" class="choice" role="radio" aria-checked="${p.id === S.problemId}" data-problem="${esc(p.id)}">
      <b>${esc(p.id === "blank" ? "Blank" : p.id)}</b><small>${esc(p.title)}</small>${edited ? '<span class="edited">Edited</span>' : ""}</button>`;
  }).join("");
  const p = currentProblem();
  $("resetProblem").hidden = !(S.edits[S.problemId] != null && S.edits[S.problemId] !== p?.source);
}

function resultBlock(res, metric) {
  if (!res) return "";
  const tests = res.tests ?? [];
  const passed = tests.filter((t) => t.ok).length;
  let h = `<div class="result">`;
  h += res.ok
    ? `<span class="verdict ok">Correct on all ${tests.length} test shapes</span>`
    : `<span class="verdict bad">${tests.length ? `Failed: ${passed} of ${tests.length} test shapes passed` : `Failed while ${stageText(res.stage)}`}</span>`;
  if (tests.length) {
    h += `<ul class="shapes" aria-label="Test shapes">${tests.map((t) =>
      `<li class="${t.ok ? "ok" : "bad"}">${t.ok ? "" : "Failed: "}${esc(shapeText(t.shape))}</li>`).join("")}</ul>`;
  }
  const firstErr = res.error || tests.find((t) => !t.ok)?.error;
  if (firstErr) h += `<pre class="err">${esc(firstErr.trim())}</pre>`;
  if (res.bench?.length) {
    const peak = metric === "gbps" ? S.info?.gpu?.measured?.copy_gbps : metric === "tflops" ? S.info?.gpu?.measured?.fp16_matmul_tflops : null;
    const unit = metric === "gbps" ? "GB/s" : "TFLOP/s";
    h += `<div class="scroll"><table><thead><tr><th>Bench shape</th><th>Kernel</th><th>PyTorch</th><th>Speedup</th>${metric ? `<th>${unit}</th>` : ""}</tr></thead><tbody>`;
    for (const b of res.bench) {
      const v = metric === "gbps" ? b.kernel_gbps : b.kernel_tflops;
      const pct = peak && v ? Math.min(100, (v / peak) * 100) : null;
      h += `<tr><td>${esc(shapeText(b.shape))}</td><td>${fmt(b.kernel_ms, 4)} ms</td><td>${fmt(b.reference_ms, 4)} ms</td>
        <td class="${b.speedup_vs_reference >= 1 ? "win" : "lose"}">${fmt(b.speedup_vs_reference)}×</td>
        ${metric ? `<td>${fmt(v, metric === "gbps" ? 0 : 1)}${pct != null ? `<span class="meter" title="${fmt(pct, 0)}% of measured peak"><i style="width:${pct}%"></i></span>` : ""}</td>` : ""}</tr>`;
    }
    h += `</tbody></table></div>`;
  }
  return h + `</div>`;
}

function stageText(stage) {
  return ({ import: "importing or compiling the kernel", run: "running the kernel", compare: "comparing outputs",
    bench: "benchmarking", timeout: "running (it timed out)", crash: "running (the process crashed)",
    problem: "loading the problem or its inputs", setup: "finding a usable GPU" })[stage] ?? stage;
}

function renderOpt() {
  const d = digest(S.events);
  const running = S.job && !d.done;
  const btn = $("startBtn");
  btn.textContent = running ? "Stop" : "Start optimizing";
  btn.classList.toggle("stop", !!running);
  const blocked = !running && backendProblem();
  btn.disabled = !S.info || !!blocked;
  $("backendNote").hidden = !blocked || !S.info?.gpu?.check?.ok;  // GPU-wide errors already show at the top
  $("backendNote").textContent = blocked || "";
  $("keyNotice").hidden = !S.info || !!S.apiKey;

  const st = $("optStatus");
  st.classList.toggle("err", !!d.error);
  st.textContent = d.error ? d.error
    : d.done ? `Finished. ${d.done.reason ?? ""} ${d.done.best_round ? `Best: round ${d.done.best_round}, ${fmt(d.done.best_speedup)}× PyTorch.` : ""}`
    : running ? d.status : "";

  const rounds = [...d.rounds.values()];
  if (!S.userPicked || !d.rounds.has(S.sel)) S.sel = rounds.at(-1)?.n ?? null;

  $("rounds-list").innerHTML = rounds.map((r) => {
    const ok = r.result?.ok, bad = r.result && !r.result.ok;
    const label = r.phase === "writing" ? "Claude is writing" : r.phase === "testing" ? "Testing on GPU"
      : ok ? `${fmt(r.speedup)}× PyTorch${r.best ? ", best" : ""}` : `Failed: ${stageText(r.result?.stage)}`;
    return `<li><button type="button" data-round="${r.n}" aria-current="${r.n === S.sel}"
      class="${ok ? "ok" : bad ? "bad" : "live"}${r.best ? " best" : ""}"><b>Round ${r.n}</b><small>${esc(label)}</small></button></li>`;
  }).join("");

  const r = d.rounds.get(S.sel);
  const det = $("roundDetail");
  if (!r) {
    det.innerHTML = S.job ? `<p class="empty-state">Starting…</p>` : `<div class="empty-state"><b>Pick a problem and start.</b>
      Claude writes a kernel, this GPU checks it against the PyTorch reference and times it, and the results go
      back to Claude for the next round. Each kernel lands on the ruler above.</div>`;
    return;
  }
  const metric = currentMetric();
  let h = "";
  if (r.analysis) h += `<section><h3>Claude's plan</h3><p class="plan">${esc(r.analysis)}</p></section>`;
  if (r.thinking) {
    h += `<details class="thinking"${(S.thinkingOpen ?? r.phase === "writing") ? " open" : ""}><summary>Claude's reasoning (${r.phase === "writing" ? "live" : "summary"})</summary><div>${esc(r.thinking)}</div></details>`;
  } else if (r.phase === "writing") {
    h += `<p class="empty-state">${esc(r.note ?? "Claude is thinking…")}</p>`;
  }
  if (r.phase === "testing") h += `<p class="status">Compiling, testing and timing on the GPU…</p>`;
  if (r.result) h += `<section><h3>Results</h3>${resultBlock(r.result, metric)}</section>`;
  if (r.code) {
    h += `<section><div class="row-actions"><h3>Kernel</h3>
      <button type="button" class="secondary" data-copy="${r.n}">Copy</button>
      <button type="button" class="secondary" data-edit="${r.n}">Open in Your kernel</button></div>
      <pre class="code"><code>${highlight(r.code)}</code></pre></section>`;
  }
  const keepScroll = det.querySelector("details.thinking div")?.scrollTop;
  det.innerHTML = h;
  const th = det.querySelector("details.thinking div");
  if (th) th.scrollTop = r.phase === "writing" ? th.scrollHeight : keepScroll ?? 0;
}

function renderMine() {
  const ex = (S.info?.examples ?? []).filter((e) => e.id.startsWith(S.problemId + "_"));
  $("loaders").innerHTML = `<span>Load:</span>` + ex.map((e) =>
    `<button type="button" class="secondary" data-example="${esc(e.id)}">${e.backend === "cuda" ? "CUDA C++ example" : "Triton example"}</button>`).join("")
    + `<button type="button" class="secondary" data-starter>Starter template</button>`;

  $("testBtn").disabled = !S.info || S.testing || !S.info.gpu?.check?.ok;
  $("testBtn").textContent = S.testing ? "Testing…" : "Test on this GPU";
  const ed = digest(S.explainEvents);
  const explaining = S.explainJob && !ed.done;
  $("explainBtn").textContent = explaining ? "Stop" : "Explain with Claude";
  $("explainBtn").disabled = !S.info;

  if (S.mineChanged) {
    $("mineResult").innerHTML = S.mine ? resultBlock(S.mine.result, currentMetric()) : "";
    S.mineChanged = false;
  }
  const out = $("explainOut");
  const text = S.explainEvents.filter((e) => e?.type === "text").map((e) => e.text).join("");
  out.hidden = !S.explainJob;
  if (S.explainJob) {
    out.innerHTML = (ed.error ? `<p class="error">${esc(ed.error)}</p>` : "")
      + (text ? markdown(text) : explaining ? `<p class="status">Claude is reading the kernel…</p>` : "");
  }
}

// ------------------------------------------------------------------ the ruler

function meanOf(rows, f) { const v = rows.map(f).filter((x) => x != null && isFinite(x)); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; }

function renderRuler() {
  const metric = currentMetric();
  const ruler = $("ruler");
  const g = S.info?.gpu;
  const peak = metric === "gbps" ? g?.measured?.copy_gbps : metric === "tflops" ? g?.measured?.fp16_matmul_tflops : null;
  const unit = metric === "gbps" ? "GB/s" : "TFLOP/s";
  const key = metric === "gbps" ? "kernel_gbps" : "kernel_tflops";
  $("rulerTitle").textContent = metric === "gbps" ? "Memory throughput" : metric === "tflops" ? "Compute throughput" : "Throughput";

  if (!metric) {
    $("rulerNote").textContent = "";
    ruler.innerHTML = `<p class="empty">Add <code>bytes_moved()</code> or <code>flops()</code> to the problem to see how close each kernel gets to this GPU's limit.</p>`;
    return;
  }
  $("rulerNote").textContent = peak ? "The dashed line is the fastest this GPU measured. Kernels land closer to it as they improve."
    : !S.info ? "Measuring this GPU…"
    : g?.check?.ok ? "This GPU's peak couldn't be measured, so there's no peak line." : "No usable GPU to measure.";

  const pts = [];
  let ref = null;
  for (const r of digest(S.events).rounds.values()) {
    if (!r.result?.ok || !r.result.bench) continue;
    pts.push({ id: `r${r.n}`, label: `R${r.n}`, v: meanOf(r.result.bench, (b) => b[key]), cls: r.best ? "best" : "", round: r.n });
    ref = meanOf(r.result.bench, (b) => b[key] * b.kernel_ms / b.reference_ms);
  }
  if (S.mine?.result?.ok && S.mine.result.bench) {
    pts.push({ id: `m${S.mine.at}`, label: "Yours", v: meanOf(S.mine.result.bench, (b) => b[key]), cls: "mine" });
    ref ??= meanOf(S.mine.result.bench, (b) => b[key] * b.kernel_ms / b.reference_ms);
  }
  if (ref != null) pts.unshift({ id: "ref", label: "PyTorch", v: ref, cls: "ref" });
  const valid = pts.filter((p) => p.v != null);
  const max = Math.max(peak ?? 0, ...valid.map((p) => p.v)) * 1.06 || 1;

  // ticks at a "nice" step
  const rough = max / 6, mag = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= rough);
  let ticks = "";
  for (let v = 0; v <= max; v += step / 2) {
    const major = Math.abs((v / step) - Math.round(v / step)) < 1e-6;
    ticks += `<div class="tick${major ? " major" : ""}" style="left:${(v / max) * 100}%">${major ? `<span>${fmt(v, step < 1 ? 1 : 0)}</span>` : ""}</div>`;
  }

  // stack pads into lanes so labels never overlap
  const width = ruler.clientWidth || 800;
  const lanes = [];
  const sorted = [...valid].sort((a, b) => a.v - b.v);
  for (const p of sorted) {
    const x = (p.v / max) * width;
    let lane = lanes.findIndex((lx) => x - lx > 58);
    if (lane === -1) lane = lanes.length < 3 ? lanes.length : lanes.indexOf(Math.min(...lanes));
    lanes[lane] = x;
    p.lane = lane;
  }
  const H = ruler.clientHeight || 92;
  const pads = valid.map((p) => {
    const top = 22 + p.lane * 24;
    const fresh = !S.seenPads.has(p.id);
    S.seenPads.add(p.id);
    const tip = `${p.label === "PyTorch" ? "PyTorch reference" : p.label === "Yours" ? "Your kernel" : `Round ${p.round}`}: ${fmt(p.v, metric === "gbps" ? 0 : 1)} ${unit}`;
    return `<button type="button" class="pad ${p.cls}${fresh ? " fresh" : ""}${p.round === S.sel && S.tab === "opt" ? " sel" : ""}"
      style="left:${(p.v / max) * 100}%;top:${top}px;--lead:${H - top - 22}px" ${p.round ? `data-round="${p.round}"` : 'tabindex="-1"'}
      title="${esc(tip)}" aria-label="${esc(tip)}">${esc(p.label)}</button>`;
  }).join("");

  ruler.innerHTML = `<div class="ticks">${ticks}</div>`
    + (peak ? `<div class="peak" style="right:auto;left:${(peak / max) * 100}%"><span>Measured peak ${fmt(peak, metric === "gbps" ? 0 : 1)} ${unit}</span></div>` : "")
    + pads
    + (valid.length ? "" : `<p class="empty">Each kernel you test or Claude writes is placed here by its measured ${unit}.</p>`);
}
new ResizeObserver(() => schedule()).observe($("ruler"));

// ------------------------------------------------------------------ a tiny markdown renderer for explanations

function markdown(src) {
  const inline = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  const parts = src.split(/```[^\n]*\n?/);
  let html = "";
  parts.forEach((part, i) => {
    if (i % 2) { html += `<pre><code>${highlight(part)}</code></pre>`; return; }
    let list = null;
    const close = () => { if (list) { html += `</${list}>`; list = null; } };
    for (const line of part.split("\n")) {
      const h = line.match(/^(#{1,4})\s+(.*)/), ul = line.match(/^\s*[-*]\s+(.*)/), ol = line.match(/^\s*\d+[.)]\s+(.*)/);
      if (h) { close(); html += `<h3>${inline(h[2])}</h3>`; }
      else if (ul || ol) {
        const t = ul ? "ul" : "ol";
        if (list !== t) { close(); html += `<${t}>`; list = t; }
        html += `<li>${inline((ul || ol)[1])}</li>`;
      } else if (line.trim()) { close(); html += `<p>${inline(line)}</p>`; }
      else close();
    }
    close();
  });
  return html;
}

// ------------------------------------------------------------------ the user's API key, kept in this browser only
//
// The key never goes to the GPU server: this page sends it straight to api.anthropic.com over HTTPS.
// If the user chooses to remember it, it is saved encrypted with AES-256-GCM. The encryption key is
// a non-extractable CryptoKey kept in IndexedDB: page scripts can use it but can't read it out, so a
// copy of this browser's storage files doesn't reveal the API key.

const vault = {
  supported: !!(window.isSecureContext && crypto?.subtle && window.indexedDB),
  _db: null,
  db() {
    return this._db ??= new Promise((res, rej) => {
      const r = indexedDB.open("kernelagent", 1);
      r.onupgradeneeded = () => r.result.createObjectStore("keys");
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });
  },
  async op(mode, fn) {
    const db = await this.db();
    return new Promise((res, rej) => {
      const q = fn(db.transaction("keys", mode).objectStore("keys"));
      q.onsuccess = () => res(q.result);
      q.onerror = () => rej(q.error);
    });
  },
  async wrappingKey(create) {
    let k = await this.op("readonly", (s) => s.get("wrap"));
    if (!k && create) {
      k = await crypto.subtle.generateKey({ name: "AES-GCM", length: 256 }, false, ["encrypt", "decrypt"]);
      await this.op("readwrite", (s) => s.put(k, "wrap"));
    }
    return k;
  },
  async save(apiKey) {
    const k = await this.wrappingKey(true);
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const ct = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-GCM", iv }, k, new TextEncoder().encode(apiKey)));
    store.set("key", { iv: b64(iv), ct: b64(ct) });
  },
  async load() {
    const s = store.get("key", null);
    if (!s || !this.supported) return null;
    try {
      const k = await this.wrappingKey(false);
      if (!k) return null;
      return new TextDecoder().decode(await crypto.subtle.decrypt({ name: "AES-GCM", iv: unb64(s.iv) }, k, unb64(s.ct)));
    } catch {
      store.set("key", null);
      return null;
    }
  },
  async forget() {
    store.set("key", null);
    if (this.supported) { try { await this.op("readwrite", (s) => s.delete("wrap")); } catch { /* nothing saved */ } }
  },
};
const b64 = (u8) => btoa(String.fromCharCode(...u8));
const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

// ------------------------------------------------------------------ Claude, called directly from this browser

// The Anthropic SDK is bundled into the app (see tools/vendor_sdk.py), so no code comes from a CDN.
const SDK_URL = "/static/vendor/anthropic-sdk-1.16.0.mjs";
let Anthropic = null;

async function claudeClient(apiKey = S.apiKey) {
  Anthropic ??= (await import(SDK_URL)).default;
  // dangerouslyAllowBrowser: the key belongs to the person using this page and stays in their browser.
  return new Anthropic({ apiKey, dangerouslyAllowBrowser: true, maxRetries: 4 });
}

function claudeErrorText(err) {
  const name = err?.constructor?.name ?? "";
  if (name === "APIUserAbortError") return null;
  if (err?.status === 401) return "Your API key was rejected. Add it again from the Console.";
  if (err?.status === 403) return "This API key doesn't have access to the model.";
  if (err?.status === 429) return "Rate limited by the Claude API. Wait a minute and try again.";
  if (err?.status === 400 && /credit balance/i.test(err.message)) return "Your API credit balance is too low. Add credits in the Console under Billing.";
  if (name === "APIConnectionError" || err instanceof TypeError) return "Couldn't reach the Claude API from this browser. Check your connection.";
  if (err?.status) return `Claude API error (${err.status}): ${err.message}`;
  return err?.message ?? String(err);
}

function claudeRequest(params, { system, messages, effort, schema }) {
  const C = S.info.claude;
  return {
    model: C.model,
    max_tokens: 64000,
    betas: [C.fallback_beta],
    fallbacks: "default",  // if a safety classifier declines, the API retries on a fallback model
    system: [{ type: "text", text: system, cache_control: { type: "ephemeral" } }],
    thinking: { type: "adaptive", display: "summarized" },
    output_config: schema ? { effort, format: { type: "json_schema", schema } } : { effort },
    cache_control: { type: "ephemeral" },  // cache the growing conversation between rounds
    messages,
    ...params,
  };
}

class Stopped extends Error {}

function makeEmitter(events) {
  return (e) => {
    const last = events.at(-1);
    if ((e.type === "thinking" || e.type === "text") && last?.type === e.type && last.round === e.round) last.text += e.text;
    else events.push({ ...e });
    schedule();
  };
}

// The write -> test -> benchmark -> refine loop. Mirrors kernelagent/agent.py, but runs here so the
// user's key never leaves the browser. The GPU server only builds prompts and tests kernels.
async function runOptimize(p) {
  const events = [];
  S.events = events;
  const emit = makeEmitter(events);
  const job = S.job = { stop: false, stream: null };
  const summary = { type: "done", best_round: null, best_speedup: null, reason: "" };
  const runId = `${p.problem_id}-${p.backend}-${new Date().toISOString().replace(/[-:T]/g, "").slice(0, 14)}`;
  try {
    emit({ type: "status", text: "Preparing the prompt for this GPU" });
    const client = await claudeClient();
    const { system, first_message } = await api("/api/prompts", { backend: p.backend, problem_source: p.problem_source, rounds: p.rounds });
    const messages = [{ role: "user", content: first_message }];
    let best = null, since = 0;

    for (let r = 1; r <= p.rounds; r++) {
      if (job.stop) throw new Stopped();
      emit({ type: "round_start", round: r, rounds: p.rounds });
      emit({ type: "status", round: r, text: "Claude is writing a kernel" });
      const stream = job.stream = client.beta.messages.stream(claudeRequest({}, { system, messages, effort: p.effort, schema: S.info.claude.schema }));
      for await (const ev of stream) {
        if (ev.type === "content_block_delta" && ev.delta.type === "thinking_delta") emit({ type: "thinking", round: r, text: ev.delta.thinking });
      }
      const msg = await stream.finalMessage();
      job.stream = null;

      if (msg.stop_reason === "refusal") { summary.reason = "The model declined this request."; break; }
      messages.push({ role: "assistant", content: msg.content });
      if (msg.stop_reason === "max_tokens") {
        messages.push({ role: "user", content: "Your reply was cut off. Send a shorter version." });
        continue;
      }
      let reply;
      try { reply = JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => b.text).join("")); }
      catch { messages.push({ role: "user", content: "Your reply wasn't valid JSON. Send it again." }); continue; }

      emit({ type: "plan", round: r, analysis: reply.analysis, code: reply.code });
      if (job.stop) throw new Stopped();
      emit({ type: "status", round: r, text: "Compiling, testing and benchmarking on the GPU" });
      const t = await api("/api/test", { problem_id: p.problem_id, problem_source: p.problem_source, code: reply.code, run: runId, round: r });
      emit({ type: "result", round: r, result: t.result, report: t.report, speedup: t.speedup });

      if (t.speedup != null && (!best || t.speedup > best.speedup * 1.02)) {
        best = { round: r, speedup: t.speedup, report: t.report };
        since = 0;
        Object.assign(summary, { best_round: r, best_speedup: t.speedup });
        emit({ type: "best", round: r, speedup: t.speedup });
      } else {
        since++;
      }
      if (best && (reply.done || since >= 3)) {
        summary.reason = reply.done ? "Claude judged the kernel close to the hardware limit." : "No speedup in the last 3 rounds.";
        break;
      }
      if (r === p.rounds) { summary.reason = `Used all ${p.rounds} rounds.`; break; }
      const fb = await api("/api/feedback", { round: r, rounds: p.rounds, report: t.report,
        best: best ? `Round ${best.round}, ${best.speedup.toFixed(2)}x:\n${best.report}` : null });
      messages.push({ role: "user", content: fb.text });
    }
  } catch (err) {
    if (err instanceof AuthError) openConnect();
    const text = err instanceof Stopped ? null : claudeErrorText(err);
    summary.reason = text ?? "Stopped.";
    if (text) emit({ type: "error", text });
  }
  emit(summary);
}

async function runExplain(code, question) {
  const events = [];
  S.explainEvents = events;
  const emit = makeEmitter(events);
  const job = S.explainJob = { stop: false, stream: null };
  try {
    const client = await claudeClient();
    const numbered = code.split("\n").map((l, i) => `${String(i + 1).padStart(4)} | ${l}`).join("\n");
    const ask = question || "Explain this kernel and how to make it faster.";
    const stream = job.stream = client.beta.messages.stream(claudeRequest({}, {
      system: S.info.claude.explain_system, effort: "medium",
      messages: [{ role: "user", content: `${ask}\n\n\`kernel.py\`:\n\`\`\`\n${numbered}\n\`\`\`` }],
    }));
    for await (const ev of stream) {
      if (ev.type === "content_block_delta" && ev.delta.type === "text_delta") emit({ type: "text", text: ev.delta.text });
    }
    const msg = await stream.finalMessage();
    if (msg.stop_reason === "refusal") emit({ type: "error", text: "The model declined this request." });
  } catch (err) {
    const text = claudeErrorText(err);
    if (text) emit({ type: "error", text });
  }
  emit({ type: "done" });
}

function stopJob(job) {
  if (!job) return;
  job.stop = true;
  try { job.stream?.abort(); } catch { /* already finished */ }
}

// ------------------------------------------------------------------ actions

async function refreshInfo() {
  try {
    S.info = await api("/api/info");
    if (!problems().some((p) => p.id === S.problemId)) S.problemId = problems()[0].id;
    problemEditor.value = problemSource();
    schedule();
    return true;
  } catch (e) {
    if (e instanceof AuthError) { openConnect(); return false; }
    $("spec").innerHTML = `<div><dt>GPU</dt><dd>Can't reach the server: ${esc(e.message)}</dd></div>`;
    return false;
  }
}

async function boot() {
  S.apiKey ??= await vault.load();
  if (!token) { openConnect(); return; }
  await refreshInfo();
}

function openConnect() {
  $("connectError").textContent = token ? "That token didn't work. The server makes a new one each time it starts." : "";
  if (!$("connectDialog").open) $("connectDialog").showModal();
}
$("connectForm").addEventListener("submit", (e) => {
  e.preventDefault();
  token = $("tokenInput").value.trim().replace(/^.*token=/, "");
  store.set(tokenKey, token);
  $("connectDialog").close();
  boot();
});

function openKey() {
  $("keyError").textContent = "";
  $("keyInput").value = "";
  $("keyInput").placeholder = S.apiKey ? "A key is added. Paste a new one to replace it." : "sk-ant-…";
  $("keyRemove").hidden = !S.apiKey;
  $("keyRemember").disabled = !vault.supported;
  if (!vault.supported) $("keyRemember").checked = false;
  $("keyRememberNote").hidden = vault.supported;
  $("keyDialog").showModal();
}
$("keyBtn").addEventListener("click", openKey);
document.addEventListener("click", (e) => { if (e.target.closest("[data-open-key]")) openKey(); });
$("keyCancel").addEventListener("click", () => $("keyDialog").close());
$("keyRemove").addEventListener("click", async () => {
  S.apiKey = null;
  await vault.forget();
  $("keyDialog").close();
  schedule();
});
$("keyForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const key = $("keyInput").value.trim();
  if (!key) { $("keyError").textContent = "Paste your API key first."; return; }
  $("keySave").disabled = true;
  $("keySave").textContent = "Checking…";
  try {
    // check it with Anthropic directly; the GPU server is never involved
    await (await claudeClient(key)).models.list({ limit: 1 });
    S.apiKey = key;
    if ($("keyRemember").checked && vault.supported) await vault.save(key);
    else await vault.forget();
    $("keyInput").value = "";
    $("keyDialog").close();
    schedule();
  } catch (err) {
    $("keyError").textContent = claudeErrorText(err) ?? "Couldn't check the key.";
  } finally {
    $("keySave").disabled = false;
    $("keySave").textContent = "Save key";
  }
});

// problem picker
$("problems").addEventListener("click", (e) => {
  const b = e.target.closest("[data-problem]");
  if (!b) return;
  S.problemId = b.dataset.problem;
  store.set("problem", S.problemId);
  problemEditor.value = problemSource();
  S.mineChanged = true;
  schedule();
});
$("problems").addEventListener("keydown", (e) => {
  if (!["ArrowDown", "ArrowUp"].includes(e.key)) return;
  e.preventDefault();
  const ids = problems().map((p) => p.id);
  const i = ids.indexOf(S.problemId) + (e.key === "ArrowDown" ? 1 : -1);
  S.problemId = ids[(i + ids.length) % ids.length];
  store.set("problem", S.problemId);
  problemEditor.value = problemSource();
  renderProblems();
  document.querySelector(`[data-problem="${CSS.escape(S.problemId)}"]`)?.focus();
  schedule();
});
$("resetProblem").addEventListener("click", () => {
  delete S.edits[S.problemId];
  store.set("edits", S.edits);
  problemEditor.value = problemSource();
  schedule();
});

// tabs
function setTab(t) {
  S.tab = t;
  $("tabOpt").setAttribute("aria-selected", t === "opt");
  $("tabMine").setAttribute("aria-selected", t === "mine");
  $("viewOpt").hidden = t !== "opt";
  $("viewMine").hidden = t !== "mine";
  schedule();
}
$("tabOpt").addEventListener("click", () => setTab("opt"));
$("tabMine").addEventListener("click", () => setTab("mine"));
document.querySelector(".tabs").addEventListener("keydown", (e) => {
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") { setTab(S.tab === "opt" ? "mine" : "opt"); $(S.tab === "opt" ? "tabOpt" : "tabMine").focus(); }
});

// options
const opts = store.get("opts", { backend: "triton", rounds: 6, effort: "high" });
document.querySelector(`input[name=backend][value=${opts.backend}]`).checked = true;
$("rounds").value = opts.rounds;
$("effort").value = opts.effort;
$("optForm").addEventListener("change", () => {
  store.set("opts", {
    backend: document.querySelector("input[name=backend]:checked").value,
    rounds: Number($("rounds").value) || 6, effort: $("effort").value,
  });
  schedule();
});

$("optForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const d = digest(S.events);
  if (S.job && !d.done) {
    $("startBtn").disabled = true;
    stopJob(S.job);
    return;
  }
  if (!S.apiKey) { openKey(); return; }
  S.userPicked = false; S.sel = null; S.thinkingOpen = null;
  runOptimize({
    problem_id: S.problemId, problem_source: problemSource(),
    backend: document.querySelector("input[name=backend]:checked").value,
    rounds: Math.max(1, Math.min(20, Number($("rounds").value) || 6)), effort: $("effort").value,
  });
});

$("rounds-list").addEventListener("click", (e) => {
  const b = e.target.closest("[data-round]");
  if (!b) return;
  S.sel = Number(b.dataset.round);
  S.userPicked = true;
  schedule();
});
$("ruler").addEventListener("click", (e) => {
  const b = e.target.closest("[data-round]");
  if (!b) return;
  S.sel = Number(b.dataset.round);
  S.userPicked = true;
  setTab("opt");
});
$("roundDetail").addEventListener("click", async (e) => {
  const summary = e.target.closest("details.thinking summary");
  if (summary) { S.thinkingOpen = !summary.parentElement.open; return; }  // remember only the user's choice
  const copy = e.target.closest("[data-copy]"), edit = e.target.closest("[data-edit]");
  const r = digest(S.events).rounds.get(Number((copy || edit)?.dataset.copy ?? (copy || edit)?.dataset.edit));
  if (!r?.code) return;
  if (copy) {
    try { await navigator.clipboard.writeText(r.code); copy.textContent = "Copied"; } catch { copy.textContent = "Copy failed"; }
    setTimeout(() => { copy.textContent = "Copy"; }, 1500);
  } else {
    kernelEditor.value = r.code;
    store.set("kernel", r.code);
    setTab("mine");
  }
});

// your kernel
$("loaders").addEventListener("click", (e) => {
  const ex = e.target.closest("[data-example]");
  if (ex) {
    const src = S.info.examples.find((x) => x.id === ex.dataset.example)?.source;
    if (src) { kernelEditor.value = src; store.set("kernel", src); }
  } else if (e.target.closest("[data-starter]")) {
    kernelEditor.value = STARTER_KERNEL;
    store.set("kernel", STARTER_KERNEL);
  }
});

$("testBtn").addEventListener("click", async () => {
  S.testing = true;
  $("mineStatus").classList.remove("err");
  $("mineStatus").textContent = "Compiling, testing and timing on the GPU. The first run of a Triton kernel includes compile time.";
  schedule();
  try {
    const r = await api("/api/test", { problem_id: S.problemId, problem_source: problemSource(), code: kernelEditor.value });
    S.mine = { ...r, at: Date.now() };
    S.mineChanged = true;
    $("mineStatus").textContent = "";
  } catch (err) {
    if (err instanceof AuthError) openConnect();
    $("mineStatus").textContent = err.message;
    $("mineStatus").classList.add("err");
  } finally {
    S.testing = false;
    schedule();
  }
});

$("explainBtn").addEventListener("click", () => {
  const d = digest(S.explainEvents);
  if (S.explainJob && !d.done) { stopJob(S.explainJob); return; }
  if (!S.apiKey) { openKey(); return; }
  runExplain(kernelEditor.value, $("question").value.trim() || null);
});

// a Claude run lives in this tab, so warn before closing it mid-run
window.addEventListener("beforeunload", (e) => {
  if ((S.job && !digest(S.events).done) || (S.explainJob && !digest(S.explainEvents).done)) e.preventDefault();
});

render();
boot();
}
