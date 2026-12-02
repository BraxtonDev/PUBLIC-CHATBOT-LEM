// Runs LEM inside a Web Worker so the page stays responsive.
let engine = null;
let stopRequested = false;
let queue = Promise.resolve();

const post = (msg) => self.postMessage(msg);

async function fetchWithProgress(url, label) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("Could not download " + label + " (" + response.status + ")");
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    post({ type: "progress", label, loaded, total });
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) { out.set(c, offset); offset += c.length; }
  return out;
}

async function loadModelBytes(url) {
  let cache = null;
  try { cache = await caches.open("lem-model-v1"); } catch (e) { cache = null; }
  if (cache) {
    try {
      const hit = await cache.match(url);
      if (hit) {
        post({ type: "status", text: "Loading model from this device..." });
        return new Uint8Array(await hit.arrayBuffer());
      }
    } catch (e) {}
  }
  const bytes = await fetchWithProgress(url, "model");
  if (cache) {
    try { await cache.put(url, new Response(bytes)); } catch (e) {}
  }
  return bytes;
}

async function init(base, modelFile) {
  importScripts(base + "ort/ort.wasm.min.js", base + "lem_engine.js");
  ort.env.wasm.wasmPaths = base + "ort/";
  ort.env.wasm.numThreads = 1;
  post({ type: "status", text: "Loading tokenizer..." });
  const tokJson = await (await fetch(base + "model/tokenizer.json")).json();
  const meta = await (await fetch(base + "model/lem_meta.json")).json();
  const bytes = await loadModelBytes(base + "model/" + modelFile);
  post({ type: "status", text: "Starting model..." });
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  engine = new LEM.LEMEngine({ ort, session, tokenizer: new LEM.LEMTokenizer(tokJson), meta });
  post({ type: "ready", step: meta.training_step, val: meta.best_val_loss });
}

async function ask(id, text, options) {
  stopRequested = false;
  try {
    const answer = await engine.ask(text, options, async (partial) => {
      post({ type: "partial", id, text: partial });
      await new Promise((r) => setTimeout(r, 0));
      return !stopRequested;
    });
    post({ type: "done", id, text: answer });
  } catch (e) {
    post({ type: "error", id, message: String(e && e.message || e) });
  }
}

self.onmessage = (event) => {
  const m = event.data;
  if (m.type === "stop") { stopRequested = true; return; }
  if (m.type === "init") {
    init(m.base, m.modelFile).catch((e) => post({ type: "error", message: String(e && e.message || e) }));
  } else if (m.type === "reset") {
    if (engine) engine.reset();
  } else if (m.type === "ask") {
    queue = queue.then(() => ask(m.id, m.text, m.options));
  }
};
