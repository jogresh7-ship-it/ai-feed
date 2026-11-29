#!/usr/bin/env python3
"""Export model.npz to app/model.json so the browser app can run the same model."""

import json
import os

import numpy as np

from feed_lm import FeedLM

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    model = FeedLM.load(os.path.join(HERE, "model.npz"))
    tensors = {}
    for name, value in model.p.items():
        tensors[name] = {
            "shape": list(value.shape),
            # 6 significant digits is plenty for this model and keeps the file small.
            "data": [float(f"{v:.6g}") for v in value.reshape(-1)],
        }
    out = {
        "chars": model.chars,
        "config": model.config(),
        "tensors": tensors,
    }
    os.makedirs(os.path.join(HERE, "app"), exist_ok=True)
    path = os.path.join(HERE, "app", "model.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print(f"wrote {path} ({os.path.getsize(path):,} bytes)")

    # A fixed test case so the JavaScript version can be checked against Python.
    idx = np.array([[model.stoi[c] for c in "User: say hello\nAssistant: "]])
    logits, _ = model.forward(idx)
    check = {"input": idx[0].tolist(), "last_logits": logits[0, -1].tolist()}
    with open(os.path.join(HERE, "app", "check.json"), "w", encoding="utf-8") as f:
        json.dump(check, f)
    print("wrote app/check.json for testing")


if __name__ == "__main__":
    main()
