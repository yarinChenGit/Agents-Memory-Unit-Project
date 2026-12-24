"""
Within-conversation stream re-tune (approved after the pilot).

    python -m hybrid_memory.stream_tune_within

Pooled memory; conversations 0-2 only. Stream = a random order of 85% of
their questions; held-out = the other 15% (stratified by conversation, seed 0):
new questions from the same conversations, as H_q in the pilot. 3 orders,
teacher gte3, start tuned, SNN seed 1. Criterion: held-out fused R@20 at the
end of the stream (mean over orders); tie-break hit@1 after gte_mb.
Grid (stronger than the first tuning):
  (c) g_A in {0.3, 1, 3} x eta in {0.2, 0.5, 1}             (delta_df .02, lam_d 0)
  (d) eta in {0.05, 0.2} x a_max in {2, 4, 8}
  (b) word gain in {0.1, 0.3, 1} x eta in {0.5, 1}
  (e) the best and second-best (c, d) pairs
  fusion: the best (e) with the SNN's RRF weight x2 (0.5 -> 1.0), plus no
          learning at x2 as its reference
Also logged per setting: held-out gold chunks newly found in the SNN top 10
(vs no learning) and how many of them were OUTSIDE the no-learning fused top
20 (the ones that can change the answer).
Writes tuning/locomo_stream_within.json and results/stream/tuning_within_log.json
(new files; tuning/locomo_stream.json is not changed).
"""
from __future__ import annotations

import json
import time

import numpy as np

from .stream_eval import OUT, System, World, run

ORDERS = (1, 2, 3)


def main():
    t0 = time.time()
    w = World()
    held = w.tw_held
    print(f"within-conversation split: stream {len(w.tw_stream)} q, held-out {len(held)} q", flush=True)
    base_sys = System(w, "tuned", 1, "a")
    base = {}
    for i in held:
        m, L = base_sys.answer(i)
        base[i] = (m, set(L["sl"][:10]), set(L["fused"][:20]))
    log = []

    def score(mech, params, label):
        vals = []
        new = out20 = 0
        for o in ORDERS:
            r = run(w, "tuned", mech, "gte3", o, 1, params=params, mode="tune_w", save=False)
            cp = r["checkpoints"][-1]["held"]
            vals.append((cp["fused_r20"], cp["hit1"], cp["fused_r30"], cp["snn_r10"]))
            sysm = r.pop("system")
            if mech != "a":
                for i in held:
                    sl10 = set(sysm.answer(i)[1]["sl"][:10])
                    nw = (w.s.gold[i] & sl10) - base[i][1]
                    new += len(nw)
                    out20 += len(nw - base[i][2])
        v = np.mean(np.array(vals), axis=0)
        row = {"label": label, "mech": mech, "params": params, "fused_r20": v[0], "hit1": v[1], "fused_r30": v[2],
               "snn_r10": v[3], "per_order": vals, "new_gold_snn10": new, "new_gold_outside_base_fused20": out20}
        log.append(row)
        print(f"  {label}: fused R@20 {v[0]:.4f}  hit@1 {v[1]:.4f}  fused R@30 {v[2]:.4f}  SNN R@10 {v[3]:.4f}  "
              f"new gold {new} (outside base fused20: {out20})  [{time.time() - t0:.0f}s]", flush=True)
        return row

    b0 = score("a", None, "no learning")
    key = lambda r: (round(r["fused_r20"], 6), round(r["hit1"], 6))
    cs = [score("c", {"c": {"eta": e, "g_a": g}}, f"(c) eta {e} g_A {g}") for g in (0.3, 1.0, 3.0) for e in (0.2, 0.5, 1.0)]
    ds = [score("d", {"d": {"eta": e, "a_max": a}}, f"(d) eta {e} a_max {a}") for e in (0.05, 0.2) for a in (2.0, 4.0, 8.0)]
    bs = [score("b", {"b": {"word_gain": g, "eta": e}}, f"(b) word gain {g} eta {e}") for g in (0.1, 0.3, 1.0) for e in (0.5, 1.0)]
    cs_s, ds_s = sorted(cs, key=key, reverse=True), sorted(ds, key=key, reverse=True)
    es = []
    for k in (0, 1):
        p = {**cs_s[k]["params"], **ds_s[k]["params"]}
        es.append(score("e", p, f"(e) c#{k + 1} + d#{k + 1}"))
    be = max(es, key=key)
    bw = score("a", {"fusion": {"w_snn_mult": 2.0}}, "no learning, SNN weight x2")
    ew = score("e", {**be["params"], "fusion": {"w_snn_mult": 2.0}}, "best (e), SNN weight x2")
    best = {m: max([r for r in log if r["mech"] == m], key=key) for m in ("b", "c", "d", "e")}
    out = {"criterion": "within-conversation held-out (15% of conversations 0-2) fused R@20, tie-break hit@1; "
                        "mean of 3 orders; teacher gte3",
           "n_stream": len(w.tw_stream), "n_held": len(held),
           "no_learning": b0, "no_learning_snn_x2": bw, "best_e_snn_x2": ew,
           "best": best,
           "beats_no_learning": {m: key(best[m]) > key(b0) for m in best},
           "seconds": time.time() - t0}
    json.dump(out, open("tuning/locomo_stream_within.json", "w"), indent=1, default=float)
    json.dump(log, open(f"{OUT}/tuning_within_log.json", "w"), indent=1, default=float)
    print(f"done in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
