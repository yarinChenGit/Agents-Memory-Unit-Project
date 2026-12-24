"""
Stream tuning on conversations 0-2 only (docs/PLAN_STREAM_LEARNING.md 6.4).

    python -m hybrid_memory.stream_tune

Tuning stream = conversations 0-1 (231 questions), tuning held-out =
conversation 2 (152). 3 orders, teacher gte3 (the chosen teacher), start tuned,
SNN seed 1. Criterion: held-out fused recall@30 at the end of the stream, mean
over orders. One mechanism at a time (coordinate search):
  (c)  eta x g_A (9) at delta_df .02, lam_d 0; then delta_df in {.01, .05}; then lam_d 1e-3
  (d)  eta_A x a_max (6)
  (f)  eta_A x a_max (6), same grid, for the dense control
If no setting beats "no learning" for a mechanism, the least harmful setting
is kept and flagged (reported as such, as was done for LIMIT).
Writes tuning/locomo_stream.json (new file) and results/stream/tuning_log.json.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .stream_eval import OUT, World, run

ORDERS = (1, 2, 3)


def score(world, mech, params):
    vals = [run(world, "tuned", mech, "gte3", o, 1, params=params, mode="tune", save=False)
            ["checkpoints"][-1]["held"]["fused_r30"] for o in ORDERS]
    return float(np.mean(vals)), vals


def main():
    t0 = time.time()
    world = World()
    log = []
    base, _ = score(world, "a", None)
    print(f"no learning: held-out fused R@30 {base:.4f} [{time.time() - t0:.0f}s]", flush=True)

    def best_of(mech, grid, key):
        res = []
        for p in grid:
            s, v = score(world, mech, {key: p})
            res.append((s, p))
            log.append({"mech": mech, "params": p, "score": s, "per_order": v})
            print(f"  ({mech}) {p}: {s:.4f} ({s - base:+.4f}) [{time.time() - t0:.0f}s]", flush=True)
        return max(res, key=lambda x: x[0])

    sc, pc = best_of("c", [{"eta": e, "g_a": g, "delta_df": 0.02, "lam_d": 0.0}
                           for e in (0.05, 0.2, 0.5) for g in (0.1, 0.3, 1.0)], "c")
    s2, p2 = best_of("c", [{**pc, "delta_df": d} for d in (0.01, 0.05)], "c")
    if s2 > sc:
        sc, pc = s2, p2
    s3, p3 = best_of("c", [{**pc, "lam_d": 1e-3}], "c")
    if s3 > sc:
        sc, pc = s3, p3
    sd, pd = best_of("d", [{"eta": e, "a_max": a} for e in (0.01, 0.05, 0.2) for a in (1.0, 2.0)], "d")
    sf, pf = best_of("f", [{"eta": e, "a_max": a} for e in (0.01, 0.05, 0.2) for a in (1.0, 2.0)], "f")
    out = {"criterion": "tuning held-out (conversation 2) fused recall@30, mean of 3 orders, teacher gte3",
           "no_learning": base,
           "params": {"c": pc, "d": pd, "f": pf},
           "scores": {"c": sc, "d": sd, "f": sf},
           "beats_no_learning": {"c": sc > base, "d": sd > base, "f": sf > base},
           "fixed": {"lam_neg": 0.5, "kappa": 1.0, "k_post": 64, "k_a": 256, "row_budget": 256, "m_max": 1.0,
                     "lam_a": 0.0, "eta_b": 1e-3, "A": "full 1024 x 1024 (rank-32 not tried)",
                     "reward": "+-1 (the calibrated teacher; confidence scaling not tried)"},
           "seconds": time.time() - t0}
    os.makedirs("tuning", exist_ok=True)
    json.dump(out, open("tuning/locomo_stream.json", "w"), indent=1)
    json.dump(log, open(f"{OUT}/tuning_log.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
