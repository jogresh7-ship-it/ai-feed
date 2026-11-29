// Feed AI inference in JavaScript. Mirrors feed_lm.py exactly (same architecture, same math).
// Works in the browser (global FeedAI) and in Node (module.exports).
(function (root) {
  function load(json) {
    const t = {};
    for (const name of Object.keys(json.tensors)) {
      t[name] = { shape: json.tensors[name].shape, data: Float32Array.from(json.tensors[name].data) };
    }
    const stoi = {};
    json.chars.forEach((c, i) => { stoi[c] = i; });
    return { chars: json.chars, stoi, config: json.config, t };
  }

  // X: Float32Array (rows x inDim), W: tensor with shape [inDim, outDim]
  function matmul(X, rows, inDim, W, outDim, bias) {
    const out = new Float32Array(rows * outDim);
    for (let r = 0; r < rows; r++) {
      for (let j = 0; j < outDim; j++) {
        let s = bias ? bias[j] : 0;
        for (let i = 0; i < inDim; i++) s += X[r * inDim + i] * W[i * outDim + j];
        out[r * outDim + j] = s;
      }
    }
    return out;
  }

  // Returns the logits for the last position of a sequence of character ids.
  function lastLogits(model, ids) {
    const { d, heads, layers, ff } = model.config;
    const T = ids.length;
    const dh = d / heads;
    const t = model.t;
    const V = model.chars.length;

    // embeddings
    let x = new Float32Array(T * d);
    for (let i = 0; i < T; i++) {
      for (let j = 0; j < d; j++) {
        x[i * d + j] = t.E.data[ids[i] * d + j] + t.P.data[i * d + j];
      }
    }

    for (let l = 0; l < layers; l++) {
      const q = matmul(x, T, d, t[`${l}.Wq`].data, d);
      const k = matmul(x, T, d, t[`${l}.Wk`].data, d);
      const v = matmul(x, T, d, t[`${l}.Wv`].data, d);
      const o = new Float32Array(T * d);
      const scale = 1 / Math.sqrt(dh);
      for (let h = 0; h < heads; h++) {
        const off = h * dh;
        for (let i = 0; i < T; i++) {
          // causal scores for query i over keys 0..i
          const s = new Float64Array(i + 1);
          let max = -Infinity;
          for (let j = 0; j <= i; j++) {
            let dot = 0;
            for (let c = 0; c < dh; c++) dot += q[i * d + off + c] * k[j * d + off + c];
            s[j] = dot * scale;
            if (s[j] > max) max = s[j];
          }
          let total = 0;
          for (let j = 0; j <= i; j++) { s[j] = Math.exp(s[j] - max); total += s[j]; }
          for (let j = 0; j <= i; j++) {
            const a = s[j] / total;
            for (let c = 0; c < dh; c++) o[i * d + off + c] += a * v[j * d + off + c];
          }
        }
      }
      const attn = matmul(o, T, d, t[`${l}.Wo`].data, d);
      const x1 = new Float32Array(T * d);
      for (let n = 0; n < T * d; n++) x1[n] = x[n] + attn[n];

      const h1 = matmul(x1, T, d, t[`${l}.W1`].data, ff, t[`${l}.b1`].data);
      for (let n = 0; n < h1.length; n++) h1[n] = Math.max(h1[n], 0);
      const f = matmul(h1, T, ff, t[`${l}.W2`].data, d, t[`${l}.b2`].data);
      const x2 = new Float32Array(T * d);
      for (let n = 0; n < T * d; n++) x2[n] = x1[n] + f[n];
      x = x2;
    }

    // logits for the last position only
    const last = x.slice((T - 1) * d, T * d);
    return matmul(last, 1, d, t.Wout.data, V, t.bout.data);
  }

  // Same sampling as sample_text() in feed_lm.py: temperature and top-k.
  function sampleNext(logits, temperature, topK, rand) {
    const z = Array.from(logits, (v) => v / Math.max(temperature, 1e-6));
    if (topK && topK < z.length) {
      const sorted = z.slice().sort((a, b) => b - a);
      const cut = sorted[topK - 1];
      for (let i = 0; i < z.length; i++) if (z[i] < cut) z[i] = -Infinity;
    }
    const max = Math.max(...z.filter((v) => Number.isFinite(v)));
    const p = z.map((v) => (Number.isFinite(v) ? Math.exp(v - max) : 0));
    const total = p.reduce((a, b) => a + b, 0);
    let r = rand() * total;
    for (let i = 0; i < p.length; i++) {
      r -= p[i];
      if (r <= 0) return i;
    }
    return p.length - 1;
  }

  // Continue `prompt` for `length` characters.
  function generate(model, prompt, length, temperature, topK, rand) {
    rand = rand || Math.random;
    const ctx = model.config.ctx;
    let ids = [];
    for (const c of prompt) if (c in model.stoi) ids.push(model.stoi[c]);
    if (ids.length === 0) ids = [0];
    let out = prompt;
    for (let n = 0; n < length; n++) {
      const window = ids.slice(-ctx);
      const next = sampleNext(lastLogits(model, window), temperature, topK, rand);
      ids.push(next);
      out += model.chars[next];
    }
    return out;
  }

  // Reply to a chat history like agent.py's feed_reply(): last 6 messages, first line only.
  function reply(model, messages, options) {
    const opts = Object.assign({ chars: 120, temperature: 0.6, topK: 8 }, options || {});
    const transcript = messages.slice(-6).map(
      (m) => (m.role === "user" ? "User: " : "Assistant: ") + m.content + "\n"
    ).join("");
    const prompt = transcript + "Assistant: ";
    const text = generate(model, prompt, opts.chars, opts.temperature, opts.topK).slice(prompt.length);
    return text.split("\n")[0].trim() || "(no reply)";
  }

  const api = { load, lastLogits, generate, reply };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.FeedAI = api;
})(typeof window !== "undefined" ? window : globalThis);
