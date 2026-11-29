#!/usr/bin/env python3
"""Feed AI: a small character-level transformer trained from scratch.

Pure NumPy. Every gradient is written by hand (see backward()) and checked
numerically by test_gradients.py. No PyTorch, no pretrained weights.

Architecture: character embedding + learned position embedding, then
N causal self-attention blocks (multi-head, residual), each followed by a
ReLU feed-forward layer (residual), then a linear layer to character scores.

Commands:
  python3 feed_lm.py train data/*.txt --steps 20000
  python3 feed_lm.py generate --prompt "User: hi\\nAssistant: " --length 120
  python3 feed_lm.py info
"""

import argparse
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.npz")


class FeedLM:
    def __init__(self, chars, ctx=64, d=64, heads=4, layers=2, ff=256, seed=0, dtype=np.float32):
        assert d % heads == 0
        rng = np.random.default_rng(seed)
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.ctx, self.d, self.heads, self.layers, self.ff = ctx, d, heads, layers, ff
        self.dtype = dtype
        V = len(self.chars)
        p = {
            "E": rng.normal(0, 0.02, (V, d)),
            "P": rng.normal(0, 0.02, (ctx, d)),
            "Wout": rng.normal(0, 1 / np.sqrt(d), (d, V)),
            "bout": np.zeros(V),
        }
        for l in range(layers):
            for name, shape in [("Wq", (d, d)), ("Wk", (d, d)), ("Wv", (d, d)), ("Wo", (d, d)),
                                ("W1", (d, ff)), ("W2", (ff, d))]:
                p[f"{l}.{name}"] = rng.normal(0, 1 / np.sqrt(shape[0]), shape)
            p[f"{l}.b1"] = np.zeros(ff)
            p[f"{l}.b2"] = np.zeros(d)
        self.p = {k: v.astype(dtype) for k, v in p.items()}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.trained_steps = 0

    # ---------- forward ----------
    def forward(self, idx):
        """idx: (B, T) int array. Returns logits (B, T, V) and a cache for backward()."""
        p, H = self.p, self.heads
        B, T = idx.shape
        dh = self.d // H
        causal = np.tril(np.ones((T, T), dtype=bool))
        x = p["E"][idx] + p["P"][:T]
        caches = []
        for l in range(self.layers):
            q = x @ p[f"{l}.Wq"]
            k = x @ p[f"{l}.Wk"]
            v = x @ p[f"{l}.Wv"]
            qh = q.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            kh = k.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            vh = v.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            s = (qh @ kh.transpose(0, 1, 3, 2)) / np.sqrt(dh)
            s = np.where(causal, s, -1e9)
            s = s - s.max(axis=-1, keepdims=True)
            a = np.exp(s)
            a = a / a.sum(axis=-1, keepdims=True)
            oh = a @ vh
            o = oh.transpose(0, 2, 1, 3).reshape(B, T, self.d)
            x1 = x + o @ p[f"{l}.Wo"]
            h = x1 @ p[f"{l}.W1"] + p[f"{l}.b1"]
            r = np.maximum(h, 0)
            x2 = x1 + r @ p[f"{l}.W2"] + p[f"{l}.b2"]
            caches.append((x, qh, kh, vh, a, o, x1, h, r))
            x = x2
        logits = x @ p["Wout"] + p["bout"]
        return logits, (idx, x, caches)

    # ---------- backward (hand-written) ----------
    def loss_and_grads(self, idx, targets):
        p, H, d = self.p, self.heads, self.d
        logits, (_, x_final, caches) = self.forward(idx)
        B, T, V = logits.shape
        z = logits.reshape(-1, V)
        z = z - z.max(axis=1, keepdims=True)
        probs = np.exp(z)
        probs /= probs.sum(axis=1, keepdims=True)
        flat_t = targets.reshape(-1)
        n = B * T
        loss = float(-np.log(probs[np.arange(n), flat_t] + 1e-12).mean())

        dz = probs
        dz[np.arange(n), flat_t] -= 1
        dz /= n
        dlogits = dz.reshape(B, T, V)

        g = {k: np.zeros_like(v) for k, v in p.items()}
        xf = x_final.reshape(-1, d)
        g["Wout"] = xf.T @ dz
        g["bout"] = dz.sum(axis=0)
        dx = (dz @ p["Wout"].T).reshape(B, T, d)

        dh_ = d // H
        for l in reversed(range(self.layers)):
            x, qh, kh, vh, a, o, x1, h, r = caches[l]
            # x2 = x1 + r @ W2 + b2
            df = dx
            dr = df @ p[f"{l}.W2"].T
            g[f"{l}.W2"] = (r.reshape(-1, self.ff)).T @ df.reshape(-1, d)
            g[f"{l}.b2"] = df.reshape(-1, d).sum(axis=0)
            # r = relu(h), h = x1 @ W1 + b1
            dh = dr * (h > 0)
            g[f"{l}.W1"] = x1.reshape(-1, d).T @ dh.reshape(-1, self.ff)
            g[f"{l}.b1"] = dh.reshape(-1, self.ff).sum(axis=0)
            dx1 = dx + dh @ p[f"{l}.W1"].T
            # x1 = x + o @ Wo
            g[f"{l}.Wo"] = o.reshape(-1, d).T @ dx1.reshape(-1, d)
            do = (dx1 @ p[f"{l}.Wo"].T).reshape(B, T, H, dh_).transpose(0, 2, 1, 3)
            # oh = a @ vh
            da = do @ vh.transpose(0, 1, 3, 2)
            dvh = a.transpose(0, 1, 3, 2) @ do
            # softmax backward
            ds = a * (da - (da * a).sum(axis=-1, keepdims=True))
            scale = 1 / np.sqrt(dh_)
            dqh = (ds @ kh) * scale
            dkh = (ds.transpose(0, 1, 3, 2) @ qh) * scale
            dq = dqh.transpose(0, 2, 1, 3).reshape(B, T, d)
            dk = dkh.transpose(0, 2, 1, 3).reshape(B, T, d)
            dv = dvh.transpose(0, 2, 1, 3).reshape(B, T, d)
            xr = x.reshape(-1, d)
            g[f"{l}.Wq"] = xr.T @ dq.reshape(-1, d)
            g[f"{l}.Wk"] = xr.T @ dk.reshape(-1, d)
            g[f"{l}.Wv"] = xr.T @ dv.reshape(-1, d)
            dx = dx1 + dq @ p[f"{l}.Wq"].T + dk @ p[f"{l}.Wk"].T + dv @ p[f"{l}.Wv"].T
        # embeddings
        g["P"] = np.zeros_like(p["P"])
        g["P"][:T] = dx.sum(axis=0)
        g["E"] = np.zeros_like(p["E"])
        np.add.at(g["E"], idx, dx)
        return loss, g

    def loss(self, idx, targets):
        logits, _ = self.forward(idx)
        B, T, V = logits.shape
        z = logits.reshape(-1, V)
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float((lse - z[np.arange(B * T), targets.reshape(-1)]).mean())

    # ---------- optimizer ----------
    def adam_step(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k in self.p:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - b1 ** self.t)
            v_hat = self.v[k] / (1 - b2 ** self.t)
            self.p[k] = (self.p[k] - lr * m_hat / (np.sqrt(v_hat) + eps)).astype(self.dtype)

    # ---------- save / load ----------
    def config(self):
        return {"ctx": self.ctx, "d": self.d, "heads": self.heads, "layers": self.layers, "ff": self.ff}

    def save(self, path=MODEL_PATH):
        np.savez(path, chars=np.array(self.chars), steps=self.trained_steps,
                 config=np.array(list(self.config().values())), **self.p)

    @classmethod
    def load(cls, path=MODEL_PATH):
        z = np.load(path)
        chars = [str(c) for c in z["chars"]]
        ctx, d, heads, layers, ff = [int(v) for v in z["config"]]
        model = cls(chars, ctx=ctx, d=d, heads=heads, layers=layers, ff=ff)
        for k in model.p:
            model.p[k] = z[k].astype(model.dtype)
        model.trained_steps = int(z["steps"])
        return model


# ---------- data ----------
def encode(model, text):
    return np.array([model.stoi[c] for c in text if c in model.stoi], dtype=np.int64)


def sample_batch(ids, B, T, rng):
    starts = rng.integers(0, len(ids) - T - 1, B)
    idx = starts[:, None] + np.arange(T)[None, :]
    return ids[idx], ids[idx + 1]


def val_loss(model, ids, T=64, n=256):
    """Average loss on evenly spaced windows of held-out text."""
    starts = np.linspace(0, len(ids) - T - 2, n).astype(int)
    idx = starts[:, None] + np.arange(T)[None, :]
    return model.loss(ids[idx], ids[idx + 1])


def train(model, train_ids, val_ids, steps, lr, B, rng, save_every, path, stop_on_overfit=True):
    T = model.ctx
    best = val_loss(model, val_ids, T)
    print(f"starting validation loss {best:.3f}")
    start = time.time()
    run = 0.0
    for step in range(1, steps + 1):
        x, y = sample_batch(train_ids, B, T, rng)
        loss, grads = model.loss_and_grads(x, y)
        cur_lr = lr * max(0.05, 1 - step / steps)
        model.adam_step(grads, cur_lr)
        model.trained_steps += 1
        run += loss
        if step % save_every == 0:
            v = val_loss(model, val_ids, T)
            print(f"step {step:>6}/{steps}  train {run / save_every:.3f}  val {v:.3f}  ({time.time() - start:.0f}s)")
            run = 0.0
            if v < best:
                best = v
                model.save(path)
                print(f"  saved {path} (validation loss {best:.3f})")
            elif stop_on_overfit:
                print("  validation stopped improving; stopping early and keeping the best checkpoint")
                break
    return best


# ---------- generation ----------
def sample_text(model, prompt, length, temperature=0.7, top_k=10, rng=None):
    rng = rng or np.random.default_rng()
    ids = [model.stoi[c] for c in prompt if c in model.stoi] or [0]
    out = list(prompt)
    for _ in range(length):
        window = np.array([ids[-model.ctx:]])
        logits, _ = model.forward(window)
        z = logits[0, -1] / max(temperature, 1e-6)
        if top_k and top_k < len(z):
            cut = np.sort(z)[-top_k]
            z = np.where(z < cut, -np.inf, z)
        z = z - z[np.isfinite(z)].max()
        pr = np.exp(z)
        pr /= pr.sum()
        nxt = int(rng.choice(len(pr), p=pr))
        ids.append(nxt)
        out.append(model.chars[nxt])
    return "".join(out)


def read_texts(paths):
    out = []
    for path in paths:
        with open(path, encoding="utf-8", errors="ignore") as f:
            out.append(f.read())
    return "".join(out)


def cmd_train(args):
    text = read_texts(args.files)
    if args.resume and os.path.exists(args.model):
        model = FeedLM.load(args.model)
        print(f"Continuing {args.model} ({model.trained_steps} steps so far).")
    else:
        model = FeedLM(sorted(set(text)), ctx=args.ctx, d=args.d, heads=args.heads,
                       layers=args.layers, ff=args.ff, seed=args.seed)
        n = sum(v.size for v in model.p.values())
        print(f"New model: {len(model.chars)} characters, {n:,} parameters.")
    ids = encode(model, text)
    split = int(len(ids) * 0.95)
    rng = np.random.default_rng(args.seed + model.trained_steps)
    train(model, ids[:split], ids[split:], args.steps, args.lr, args.batch, rng,
          args.save_every, args.model, args.stop_on_overfit)


def cmd_generate(args):
    model = FeedLM.load(args.model)
    print(sample_text(model, args.prompt.replace("\\n", "\n"), args.length, args.temperature, args.top_k))


def cmd_info(args):
    model = FeedLM.load(args.model)
    n = sum(v.size for v in model.p.values())
    print(f"characters {len(model.chars)}  config {model.config()}  parameters {n:,}  steps {model.trained_steps}")


def build_parser():
    p = argparse.ArgumentParser(description="Feed AI: a small transformer trained from scratch.")
    p.add_argument("--model", default=MODEL_PATH)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("files", nargs="+")
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--save-every", type=int, default=1000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--ctx", type=int, default=64)
    t.add_argument("--d", type=int, default=64)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--ff", type=int, default=256)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--no-stop-on-overfit", dest="stop_on_overfit", action="store_false")
    g = sub.add_parser("generate")
    g.add_argument("--prompt", default="User: hello\\nAssistant: ")
    g.add_argument("--length", type=int, default=120)
    g.add_argument("--temperature", type=float, default=0.7)
    g.add_argument("--top-k", type=int, default=10)
    sub.add_parser("info")
    return p


def main():
    args = build_parser().parse_args()
    {"train": cmd_train, "generate": cmd_generate, "info": cmd_info}[args.cmd](args)


if __name__ == "__main__":
    main()
