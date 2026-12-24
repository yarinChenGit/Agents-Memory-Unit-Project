"""
Confirmation of the within-conversation re-tune on the pilot's untouched
held-out sets (H_q = 149 q of conversations 3-8, H_conv = conversation 9).

    python -m hybrid_memory.stream_confirm          # runs (resumable) + report

Same stream, orders 1-5 and SNN seed 1 as the pilot; checkpoints only at the
start and the end (no learning curves). Conditions:
  ref    no learning, SNN weight x1   (baseline; re-run because the pilot did not record fused R@20)
  a_x2   no learning, SNN weight x2
  e_x1   (e) re-tuned settings, x1, gte3
  e_x2   (e) re-tuned settings, x2, gte3
  e_x2o  (e) re-tuned settings, x2, oracle
  c_x2   (c) eta .5 g_A 3 alone, x2, gte3
Every condition is compared with ref, paired per question (delta averaged over
the 5 orders): bootstrap 95% CI + sign-flip p; sig = CI excludes 0 and p < .05.
new gold = gold chunks in the learned SNN top 10 that are in neither the
no-learning SNN top 10 nor the no-learning fused top 20.
Writes results/stream/confirm/*.json and results/stream/confirm_summary.json.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import stream_eval
from .rr_choice import _paired_p
from .stream_eval import System, World, run

OUT = "results/stream/confirm"
SETS = ("H_q", "H_conv")
MET = ("fused_r20", "hit1", "fused_r30", "snn_r10")


def conditions():
    t = json.load(open("tuning/locomo_stream_within.json"))
    pe = {k: v for k, v in t["best"]["e"]["params"].items() if k != "fusion"}
    pc = t["best"]["c"]["params"]
    x2 = {"fusion": {"w_snn_mult": 2.0}}
    return {"ref": ("a", "none", None), "a_x2": ("a", "none", x2), "e_x1": ("e", "gte3", pe),
            "e_x2": ("e", "gte3", {**pe, **x2}), "e_x2o": ("e", "oracle", {**pe, **x2}),
            "c_x2": ("c", "gte3", {**pc, **x2})}


def boot(d, n=5000):
    m = np.random.default_rng(0).choice(d, size=(n, len(d))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    stream_eval.CHECK_EVERY = 10 ** 9                 # start and end checkpoints only
    os.makedirs(OUT, exist_ok=True)
    w = World()
    base = System(w, "tuned", 1, "a")
    bl = {}
    for i in w.h_q + w.h_conv:
        _, L = base.answer(i)
        bl[i] = (set(L["sl"][:10]), set(L["fused"][:20]))
    conds = conditions()
    for name, (mech, teacher, params) in conds.items():
        for o in range(1, 6):
            f = f"{OUT}/{name}__o{o}.json"
            if os.path.exists(f):
                continue
            r = run(w, "tuned", mech, teacher, o, 1, params=params, save=False)
            sysm = r.pop("system")
            new = {s: 0 for s in SETS}
            if mech != "a":
                for s, qs in (("H_q", w.h_q), ("H_conv", w.h_conv)):
                    for i in qs:
                        sl10 = set(sysm.answer(i)[1]["sl"][:10])
                        new[s] += len(((w.s.gold[i] & sl10) - bl[i][0]) - bl[i][1])
            r["new_gold_outside_base_fused20"] = new
            json.dump(r, open(f, "w"), default=float)
            cp = r["checkpoints"][-1]
            print(f"{name} o{o}: {r['seconds']:.0f}s misses {r['live_misses']} | H_q R@20 {cp['H_q']['fused_r20']:.3f} "
                  f"hit1 {cp['H_q']['hit1']:.3f} | H_conv R@20 {cp['H_conv']['fused_r20']:.3f} "
                  f"hit1 {cp['H_conv']['hit1']:.3f} | new {new}", flush=True)
    # ---------------------------------------------------------------- report
    R = {n: [json.load(open(f"{OUT}/{n}__o{o}.json")) for o in range(1, 6)] for n in conds}
    summ = {}
    for s in SETS:
        print(f"\n== {s} ==")
        ref = R["ref"]
        absref = {m: np.mean([r["checkpoints"][-1][s][m] for r in ref]) for m in MET}
        print("ref (no learning x1): " + "  ".join(f"{m} {absref[m]:.3f}" for m in MET))
        for n in conds:
            if n == "ref":
                continue
            row = {"new_gold_outside_base_fused20_per_run": float(np.mean(
                [r["new_gold_outside_base_fused20"][s] for r in R[n]]))}
            for m in MET:
                d = np.mean([[R[n][k]["checkpoints"][-1][s + "_perq"][q][m] - ref[k]["checkpoints"][-1][s + "_perq"][q][m]
                              for q in sorted(ref[k]["checkpoints"][-1][s + "_perq"])] for k in range(5)], axis=0)
                lo, hi = boot(d)
                p = _paired_p(d, np.zeros_like(d))
                row[m] = {"abs": absref[m] + float(d.mean()), "delta": float(d.mean()), "lo": lo, "hi": hi, "p": p,
                          "sig": bool((lo > 0 or hi < 0) and p < 0.05)}
            summ[f"{n}|{s}"] = row
            print(f"{n:6s} " + "  ".join(
                f"{m} {row[m]['abs']:.3f} ({row[m]['delta']:+.3f} [{row[m]['lo']:+.3f},{row[m]['hi']:+.3f}] "
                f"p {row[m]['p']:.3f}{' SIG' if row[m]['sig'] else ''})" for m in MET)
                  + f"  new-gold/run {row['new_gold_outside_base_fused20_per_run']:.1f}")
    json.dump({"conditions": {k: [v[0], v[1], v[2]] for k, v in conds.items()}, "results": summ},
              open("results/stream/confirm_summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
