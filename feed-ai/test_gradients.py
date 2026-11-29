#!/usr/bin/env python3
"""Check every hand-written gradient against a numerical estimate.

Run: python3 test_gradients.py   (prints PASS or FAIL for each parameter group)
"""

import sys
import numpy as np

from feed_lm import FeedLM


def main():
    rng = np.random.default_rng(1)
    chars = list("abcdefgh ")
    model = FeedLM(chars, ctx=6, d=8, heads=2, layers=2, ff=12, seed=3, dtype=np.float64)
    idx = rng.integers(0, len(chars), (2, 6))
    targets = rng.integers(0, len(chars), (2, 6))

    _, grads = model.loss_and_grads(idx, targets)
    eps = 1e-5
    failed = False
    for name, param in model.p.items():
        flat = param.reshape(-1)
        picks = rng.choice(flat.size, size=min(4, flat.size), replace=False)
        worst = 0.0
        for i in picks:
            old = flat[i]
            flat[i] = old + eps
            plus = model.loss(idx, targets)
            flat[i] = old - eps
            minus = model.loss(idx, targets)
            flat[i] = old
            numeric = (plus - minus) / (2 * eps)
            analytic = grads[name].reshape(-1)[i]
            denom = max(1e-8, abs(numeric) + abs(analytic))
            # Pass on relative error, or on tiny absolute error (for very small gradients,
            # float rounding makes the relative error look large even when the gradient is right).
            rel = abs(numeric - analytic) / denom
            worst = max(worst, rel if abs(numeric - analytic) > 1e-7 else 0.0)
        ok = worst < 1e-3
        failed |= not ok
        print(f"{name:10s} max relative error {worst:.2e}  {'PASS' if ok else 'FAIL'}")
    print("ALL GRADIENTS OK" if not failed else "SOME GRADIENTS WRONG")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
