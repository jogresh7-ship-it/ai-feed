#!/usr/bin/env python3
"""tiny_lm: a small character-level language model trained from scratch.

Pure NumPy, no PyTorch. The gradients are written by hand and the optimizer is Adam.

Model: read the last CONTEXT characters, embed each one, pass the joined vectors
through one tanh hidden layer, and predict a probability for every next character.

Usage:
  python3 tiny_lm.py train data/*.txt --steps 20000     # train (or keep training) a model
  python3 tiny_lm.py generate --prompt "The " --length 300
  python3 tiny_lm.py chat                              # talk to it, teach it, use tools
  python3 tiny_lm.py info

Chat commands:
  /learn <text>     add text to data/learned.txt and train on it right away
  /temp <number>    set sampling temperature (lower = more predictable)
  !ls [folder]      list a folder          (tools run in your terminal, not by the model)
  !read <file>      show the start of a text file
  !open <url>       open a web page in your browser
  /exit             quit
"""

import argparse
import os
import sys
import time

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.npz")
LEARNED_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "learned.txt")

DEFAULTS = {"context": 8, "embed": 16, "hidden": 128}


class TinyLM:
    def __init__(self, chars, context=8, embed=16, hidden=128, seed=0):
        rng = np.random.default_rng(seed)
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        V = len(self.chars)
        self.context, self.embed, self.hidden = context, embed, hidden
        self.p = {
            "E": rng.normal(0, 0.1, (V, embed)).astype(np.float32),
            "W1": rng.normal(0, 1 / np.sqrt(context * embed), (context * embed, hidden)).astype(np.float32),
            "b1": np.zeros(hidden, np.float32),
            "W2": rng.normal(0, 1 / np.sqrt(hidden), (hidden, V)).astype(np.float32),
            "b2": np.zeros(V, np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, X):
        x = self.p["E"][X].reshape(X.shape[0], -1)
        h = np.tanh(x @ self.p["W1"] + self.p["b1"])
        logits = h @ self.p["W2"] + self.p["b2"]
        return x, h, logits

    def loss_and_grads(self, X, Y):
        """Cross-entropy loss and its gradient for every parameter (backprop by hand)."""
        B = X.shape[0]
        x, h, logits = self.forward(X)
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), Y] + 1e-12).mean()

        d = probs                      # gradient of loss w.r.t. logits
        d[np.arange(B), Y] -= 1
        d /= B
        grads = {"W2": h.T @ d, "b2": d.sum(axis=0)}
        dh = (d @ self.p["W2"].T) * (1 - h * h)
        grads["W1"] = x.T @ dh
        grads["b1"] = dh.sum(axis=0)
        dx = (dh @ self.p["W1"].T).reshape(B, self.context, self.embed)
        gE = np.zeros_like(self.p["E"])
        np.add.at(gE, X, dx)           # scatter gradients back to the embedding rows
        grads["E"] = gE
        return loss, grads

    def adam_step(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k in self.p:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - b1 ** self.t)
            v_hat = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def save(self, path=MODEL_PATH):
        np.savez(
            path,
            chars=np.array(self.chars),
            context=self.context,
            embed=self.embed,
            hidden=self.hidden,
            steps=self.t,
            **self.p,
        )

    @classmethod
    def load(cls, path=MODEL_PATH):
        z = np.load(path)
        chars = [str(c) for c in z["chars"]]
        model = cls(chars, int(z["context"]), int(z["embed"]), int(z["hidden"]))
        for k in model.p:
            model.p[k] = z[k].astype(np.float32)
        model.t = int(z["steps"])
        return model


def make_windows(ids, context):
    n = len(ids) - context
    idx = np.arange(context)[None, :] + np.arange(n)[:, None]
    return ids[idx], ids[context:]


def encode(model, text):
    return np.array([model.stoi[c] for c in text if c in model.stoi], dtype=np.int64)


def train_on(model, ids, steps, lr, batch, rng, log_every=500, val=None):
    X, Y = make_windows(ids, model.context)
    if len(X) == 0:
        sys.exit("Not enough text to train on. Add more data.")
    start = time.time()
    running = 0.0
    for step in range(1, steps + 1):
        pick = rng.integers(0, len(X), batch)
        loss, grads = model.loss_and_grads(X[pick], Y[pick])
        current_lr = lr * max(0.1, 1 - step / steps)  # linear decay to 10% of lr
        model.adam_step(grads, current_lr)
        running += loss
        if step % log_every == 0:
            msg = f"step {step:>6}/{steps}  train loss {running / log_every:.3f}"
            if val is not None:
                vx, vy = val
                _, _, logits = model.forward(vx)
                logits -= logits.max(axis=1, keepdims=True)
                p = np.exp(logits)
                p /= p.sum(axis=1, keepdims=True)
                msg += f"  val loss {-np.log(p[np.arange(len(vy)), vy] + 1e-12).mean():.3f}"
            print(msg + f"  ({time.time() - start:.0f}s)")
            running = 0.0
    return model


def val_loss(model, vx, vy):
    _, _, logits = model.forward(vx)
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return float(-np.log(probs[np.arange(len(vy)), vy] + 1e-12).mean())


def sample(model, prompt, length, temperature=0.8, top_k=12, rng=None):
    rng = rng or np.random.default_rng()
    ids = [model.stoi[c] for c in prompt if c in model.stoi]
    if not ids:
        ids = [0]
    out = list(prompt)
    for _ in range(length):
        ctx = ids[-model.context:]
        ctx = [0] * (model.context - len(ctx)) + ctx
        _, _, logits = model.forward(np.array([ctx]))
        logits = logits[0] / max(temperature, 1e-6)
        if top_k and top_k < len(logits):
            cutoff = np.sort(logits)[-top_k]
            logits = np.where(logits < cutoff, -np.inf, logits)
        logits = logits - logits[np.isfinite(logits)].max()
        probs = np.exp(logits)
        probs /= probs.sum()
        nxt = int(rng.choice(len(probs), p=probs))
        ids.append(nxt)
        out.append(model.chars[nxt])
    return "".join(out)


def read_texts(paths):
    texts = []
    for path in paths:
        with open(path, encoding="utf-8", errors="ignore") as f:
            texts.append(f.read())
    return "".join(texts)


def cmd_train(args):
    text = read_texts(args.files)
    if args.resume and os.path.exists(args.model):
        model = TinyLM.load(args.model)
        print(f"Continuing model {args.model} ({model.t} steps so far). Characters outside its vocabulary are dropped.")
    else:
        chars = sorted(set(text))
        model = TinyLM(chars, args.context, args.embed, args.hidden, seed=args.seed)
        print(f"New model: {len(chars)} characters, {sum(v.size for v in model.p.values()):,} parameters.")

    ids = encode(model, text)
    split = int(len(ids) * 0.95)
    train_ids, val_ids = ids[:split], ids[split:]
    vx, vy = make_windows(val_ids, model.context)
    vx, vy = vx[:5000], vy[:5000]
    rng = np.random.default_rng(args.seed + model.t)

    best = val_loss(model, vx, vy)
    print(f"starting validation loss {best:.3f}")
    done = 0
    while done < args.steps:
        chunk = min(args.save_every, args.steps - done)
        train_on(model, train_ids, chunk, args.lr, args.batch, rng,
                 log_every=min(500, chunk), val=(vx, vy))
        done += chunk
        current = val_loss(model, vx, vy)
        if current < best:
            best = current
            model.save(args.model)
            print(f"saved {args.model} (validation loss {best:.3f})")
        else:
            # Validation got worse: the model is starting to memorize. Keep the earlier checkpoint.
            print(f"validation loss rose to {current:.3f}; keeping the best checkpoint ({best:.3f})")
            if args.stop_on_overfit:
                print("stopping early (use --no-stop-on-overfit to keep going)")
                break


def cmd_generate(args):
    model = TinyLM.load(args.model)
    print(sample(model, args.prompt, args.length, args.temperature, args.top_k))


def cmd_info(args):
    model = TinyLM.load(args.model)
    params = sum(v.size for v in model.p.values())
    print(f"characters: {len(model.chars)}  context: {model.context}  embed: {model.embed}  "
          f"hidden: {model.hidden}  parameters: {params:,}  training steps: {model.t}")


def learn(model, text, steps, lr, rng):
    os.makedirs(os.path.dirname(LEARNED_PATH), exist_ok=True)
    with open(LEARNED_PATH, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    ids = encode(model, text + "\n")
    if len(ids) <= model.context:
        return "That text is too short, or uses characters the model has never seen."
    train_on(model, ids, steps, lr, batch=32, rng=rng, log_every=steps)
    model.save()
    return f"Learned {len(text)} characters ({steps} training steps). Saved."


def cmd_chat(args):
    import tools

    model = TinyLM.load(args.model)
    rng = np.random.default_rng()
    temperature = args.temperature
    print(f"Tiny LM ready ({model.t} training steps). It only continues text; it does not follow instructions yet.")
    print("Type a beginning and it will continue it. Commands: /learn <text>, /temp <n>, !ls, !read, !open, /exit\n")
    while True:
        try:
            line = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        line = line.strip("\n")
        if not line.strip():
            continue
        if line.strip() == "/exit":
            break
        if line.startswith("/temp "):
            try:
                temperature = float(line.split()[1])
                print(f"temperature = {temperature}\n")
            except (ValueError, IndexError):
                print("Usage: /temp 0.8\n")
            continue
        if line.startswith("/learn "):
            print(learn(model, line[len("/learn "):], args.learn_steps, args.lr, rng) + "\n")
            continue
        if line.startswith("!"):
            print(tools.run(line[1:]) + "\n")
            continue
        print(sample(model, line, args.length, temperature, args.top_k, rng) + "\n")


def build_parser():
    p = argparse.ArgumentParser(description="A tiny character-level language model you train yourself.")
    p.add_argument("--model", default=MODEL_PATH)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a new model or keep training one")
    t.add_argument("files", nargs="+", help="plain-text files to learn from")
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--save-every", type=int, default=5000)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--context", type=int, default=DEFAULTS["context"])
    t.add_argument("--embed", type=int, default=DEFAULTS["embed"])
    t.add_argument("--hidden", type=int, default=DEFAULTS["hidden"])
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", action="store_true", help="continue the existing model instead of starting over")
    t.add_argument("--no-stop-on-overfit", dest="stop_on_overfit", action="store_false",
                   help="keep training even when validation loss stops improving")

    g = sub.add_parser("generate", help="continue a piece of text once")
    g.add_argument("--prompt", default="The ")
    g.add_argument("--length", type=int, default=300)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top-k", type=int, default=12)

    c = sub.add_parser("chat", help="interactive chat with learning and tools")
    c.add_argument("--length", type=int, default=200)
    c.add_argument("--temperature", type=float, default=0.8)
    c.add_argument("--top-k", type=int, default=12)
    c.add_argument("--learn-steps", type=int, default=300)
    c.add_argument("--lr", type=float, default=1e-3)

    sub.add_parser("info", help="show model size and training progress")
    return p


def main():
    args = build_parser().parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "generate":
        cmd_generate(args)
    elif args.cmd == "chat":
        cmd_chat(args)
    elif args.cmd == "info":
        cmd_info(args)


if __name__ == "__main__":
    main()
