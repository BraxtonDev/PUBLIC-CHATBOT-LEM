// LEM browser engine: tokenizer, sampling, and a chat loop that mirrors model/generate.py.
(function (root) {
  "use strict";

  const SPECIAL_RE_CACHE = new Map();

  function utf8Encode(text) {
    return new TextEncoder().encode(text);
  }

  // ---- Tokenizer ----------------------------------------------------------------------------
  class LEMTokenizer {
    constructor(obj) {
      this.special = obj.special_tokens;
      this.byteIds = {};
      for (const [k, v] of Object.entries(obj.byte_ids)) this.byteIds[Number(k)] = Number(v);
      this.vocab = obj.vocab;
      this.pattern = new RegExp(obj.pretokenize_pattern || "\\s+|[^\\s]+", "g");
      this.tokenToId = {};
      this.idToToken = {};
      for (const [token, id] of Object.entries(obj.vocab)) {
        this.tokenToId[token] = Number(id);
        this.idToToken[Number(id)] = token;
      }
      this.mergeRank = new Map();
      this.mergeResult = [];
      obj.merges.forEach(([left, right], rank) => {
        const l = left < 256 ? this.byteIds[left] : left;
        const r = right < 256 ? this.byteIds[right] : right;
        this.mergeRank.set(l + "," + r, rank);
        this.mergeResult.push(Number(obj.vocab[left + " " + right]));
      });
      const escaped = [...this.special].sort((a, b) => b.length - a.length).map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
      this.specialSplit = new RegExp("(" + escaped.join("|") + ")");
      this.specialSet = new Set(this.special);
      this.chunkCache = new Map();
      this.bytesCache = new Map();
      this.decoder = new TextDecoder("utf-8");
    }

    get vocabSize() {
      return Object.keys(this.idToToken).length;
    }

    encodeChunk(chunk) {
      let seq = Array.from(utf8Encode(chunk), (b) => this.byteIds[b]);
      while (seq.length > 1) {
        let bestRank = Infinity;
        let bestPos = -1;
        for (let i = 0; i < seq.length - 1; i++) {
          const rank = this.mergeRank.get(seq[i] + "," + seq[i + 1]);
          if (rank !== undefined && rank < bestRank) {
            bestRank = rank;
            bestPos = i;
          }
        }
        if (bestPos < 0) break;
        seq.splice(bestPos, 2, this.mergeResult[bestRank]);
      }
      return seq;
    }

    encode(text) {
      const ids = [];
      for (const part of String(text).split(this.specialSplit)) {
        if (!part) continue;
        if (this.specialSet.has(part)) {
          ids.push(this.tokenToId[part]);
          continue;
        }
        const chunks = part.match(this.pattern) || [];
        for (const chunk of chunks) {
          let cached = this.chunkCache.get(chunk);
          if (!cached) {
            cached = this.encodeChunk(chunk);
            if (this.chunkCache.size < 200000) this.chunkCache.set(chunk, cached);
          }
          for (const id of cached) ids.push(id);
        }
      }
      return ids;
    }

    tokenBytes(id) {
      if (id >= 4 && id < 260) return [id - 4];
      let cached = this.bytesCache.get(id);
      if (cached) return cached;
      const name = this.idToToken[id];
      if (name === undefined) throw new Error("Unknown token id " + id);
      const [l, r] = name.split(" ").map(Number);
      cached = this.tokenBytes(l < 256 ? this.byteIds[l] : l).concat(this.tokenBytes(r < 256 ? this.byteIds[r] : r));
      this.bytesCache.set(id, cached);
      return cached;
    }

    decode(ids) {
      let out = "";
      let bytes = [];
      const flush = () => {
        if (bytes.length) {
          out += this.decoder.decode(Uint8Array.from(bytes));
          bytes = [];
        }
      };
      for (const id of ids) {
        const name = this.idToToken[id];
        if (name === undefined) throw new Error("Unknown token id " + id);
        if (this.specialSet.has(name)) {
          flush();
          out += name;
        } else {
          for (const b of this.tokenBytes(id)) bytes.push(b);
        }
      }
      flush();
      return out;
    }
  }

  // ---- Input cleanup (same as clean_message in generate.py) ---------------------------------
  const QUESTION_WORDS = new Set(["what", "what's", "whats", "who", "who's", "where", "when", "why", "how", "which", "can", "could", "do", "does", "is", "are", "will", "would", "should"]);

  function cleanMessage(text) {
    text = String(text).split(/\s+/).filter(Boolean).join(" ");
    if (!text) return text;
    const space = text.indexOf(" ");
    const first = (space < 0 ? text : text.slice(0, space)).toLowerCase().replace(/^[,.!?]+|[,.!?]+$/g, "");
    const rest = space < 0 ? "" : text.slice(space + 1);
    if (first === "whats") text = ("what's " + rest).trim();
    if (!".!?".includes(text[text.length - 1]) && QUESTION_WORDS.has(first)) text += "?";
    return text[0].toUpperCase() + text.slice(1);
  }

  // ---- Random numbers ----------------------------------------------------------------------
  function makeRng(seed) {
    if (seed === undefined || seed === null) return Math.random;
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // ---- Engine -------------------------------------------------------------------------------
  const DEFAULTS = { maxNewTokens: 160, temperature: 0.3, topK: 10, topP: 0.9, repetitionPenalty: 1.1, seed: null };

  class LEMEngine {
    constructor({ ort, session, tokenizer, meta }) {
      this.ort = ort;
      this.session = session;
      this.tok = tokenizer;
      this.meta = meta;
      const t = tokenizer.tokenToId;
      this.bos = t["<|bos|>"];
      this.user = t["<|user|>"];
      this.assistant = t["<|assistant|>"];
      this.eos = t["<|eos|>"];
      this.reset();
    }

    reset() {
      this.turns = [];
      this.fed = [];
      this.pastK = null;
      this.pastV = null;
    }

    emptyCache() {
      const { n_layer: L, n_head: H, head_size: D } = this.meta;
      const make = () => new this.ort.Tensor("float32", new Float32Array(0), [L, 1, H, 0, D]);
      this.pastK = make();
      this.pastV = make();
      this.fed = [];
    }

    context(newTurn, maxNew) {
      const block = this.meta.block_size;
      const budget = block - 1 - maxNew;
      const turns = this.turns.slice();
      const size = () => turns.reduce((n, t) => n + t.length, 0);
      while (turns.length && size() + newTurn.length > budget) turns.shift();
      let ctx = [this.bos];
      for (const t of turns) for (const x of t) ctx.push(x);
      for (const x of newTurn) ctx.push(x);
      if (ctx.length >= block) ctx = ctx.slice(ctx.length - (block - 1));
      return ctx;
    }

    async feed(tokens) {
      const ids = new this.ort.Tensor("int64", BigInt64Array.from(tokens.map(BigInt)), [1, tokens.length]);
      const out = await this.session.run({ input_ids: ids, past_k: this.pastK, past_v: this.pastV });
      this.pastK = out.present_k;
      this.pastV = out.present_v;
      for (const x of tokens) this.fed.push(x);
      return out.logits.data;
    }

    sample(rawLogits, generated, o, rng) {
      const V = rawLogits.length;
      const logits = Float64Array.from(rawLogits);
      const temp = Math.max(o.temperature, 1e-5);
      for (let i = 0; i < V; i++) logits[i] /= temp;
      if (o.repetitionPenalty !== 1 && generated.length) {
        for (const id of new Set(generated)) {
          const v = logits[id];
          logits[id] = v > 0 ? v / o.repetitionPenalty : v * o.repetitionPenalty;
        }
      }
      if (o.topK > 0) {
        const k = Math.min(o.topK, V);
        const kth = Array.from(logits).sort((a, b) => b - a)[k - 1];
        for (let i = 0; i < V; i++) if (logits[i] < kth) logits[i] = -Infinity;
      }
      if (o.topP > 0 && o.topP < 1) {
        const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => logits[b] - logits[a]);
        const max = logits[order[0]];
        let sum = 0;
        const exps = order.map((i) => {
          const e = Math.exp(logits[i] - max);
          sum += e;
          return e;
        });
        let cum = 0;
        for (let j = 0; j < V; j++) {
          const p = exps[j] / sum;
          cum += p;
          if (cum - p > o.topP) logits[order[j]] = -Infinity;
        }
      }
      let max = -Infinity;
      for (let i = 0; i < V; i++) if (logits[i] > max) max = logits[i];
      if (!Number.isFinite(max)) return null;
      let sum = 0;
      const probs = new Float64Array(V);
      for (let i = 0; i < V; i++) {
        probs[i] = Number.isFinite(logits[i]) ? Math.exp(logits[i] - max) : 0;
        sum += probs[i];
      }
      if (!(sum > 0)) return null;
      let r = rng() * sum;
      for (let i = 0; i < V; i++) {
        r -= probs[i];
        if (r <= 0) return i;
      }
      return V - 1;
    }

    async ask(message, options, onUpdate) {
      const o = Object.assign({}, DEFAULTS, options || {});
      const rng = makeRng(o.seed);
      const clean = cleanMessage(String(message).replace(/<\|[a-z]+\|>/g, " "));
      const newTurn = [this.user, ...this.tok.encode(clean + "\n"), this.assistant];
      const ctx = this.context(newTurn, o.maxNewTokens);

      // Reuse the cache when it already holds the start of this context; otherwise start over.
      let reuse = this.pastK !== null && this.fed.length > 0 && this.fed.length <= ctx.length;
      if (reuse) for (let i = 0; i < this.fed.length; i++) if (this.fed[i] !== ctx[i]) { reuse = false; break; }
      if (!reuse) this.emptyCache();

      let logits = await this.feed(ctx.slice(this.fed.length));
      const generated = [];
      const block = this.meta.block_size;
      for (let n = 0; n < o.maxNewTokens; n++) {
        const l = Float64Array.from(logits.subarray ? logits.subarray(logits.length - this.meta.vocab_size) : logits);
        l[this.bos] = -Infinity;
        l[this.assistant] = -Infinity;
        const token = this.sample(l, generated, o, rng);
        if (token === null || token === this.eos || token === this.user) break;
        generated.push(token);
        if (onUpdate) {
          const keepGoing = await onUpdate(this.tok.decode(generated).trim());
          if (keepGoing === false) break;
        }
        if (this.fed.length + 1 >= block) break;
        logits = await this.feed([token]);
      }
      this.turns.push(newTurn.concat(generated));
      return this.tok.decode(generated).trim();
    }
  }

  const api = { LEMTokenizer, LEMEngine, cleanMessage, DEFAULTS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.LEM = api;
})(typeof self !== "undefined" ? self : this);
