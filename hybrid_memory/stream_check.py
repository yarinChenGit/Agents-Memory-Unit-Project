"""
Check of the pilot explanation (no new learning runs): when a learned SNN finds
a held-out gold chunk that the no-learning SNN missed in its top 10, was that
chunk already in the no-learning fused top 20 / top 30?

    python -m hybrid_memory.stream_check

The runs store per-question metrics, not lists. The no-learning lists are
static (no learning), so they are recomputed here and checked against the saved
no-learning metrics. For each (condition, order, held-out question) with a
higher learned SNN R@10 than no learning, the newly found gold is one of
U = gold \\ base SNN top 10. If |U| equals the number of new gold hits
(always so for single-evidence questions), U is exactly the new chunks;
otherwise the case is counted as ambiguous and reported separately.
Writes results/stream/check_new_gold.json.
"""
from __future__ import annotations

import glob
import json
from collections import defaultdict

import numpy as np

from .stream_eval import System, World

SETS = ("H_q", "H_conv")


def main():
    w = World()
    base = System(w, "tuned", 1, "a")
    lists = {}
    for sset, qs in (("H_q", w.h_q), ("H_conv", w.h_conv)):
        for i in qs:
            m, L = base.answer(i)
            lists[i] = (m, L["sl"][:10], L["fused"][:20], L["fused"][:30])
    # verify against the saved no-learning runs
    b = json.load(open("results/stream/runs/tuned__a__none__o1__s1.json"))["checkpoints"][-1]
    bad = sum(abs(b[s + "_perq"][str(i)][k] - lists[i][0][k]) > 1e-12
              for s in SETS for i in map(int, b[s + "_perq"]) for k in ("snn_r10", "fused_r30", "hit1"))
    print(f"recomputed no-learning lists vs saved metrics: {bad} mismatches")
    out = {"mismatches": bad, "by_condition": {}}
    tot = defaultdict(lambda: defaultdict(int))
    for f in sorted(glob.glob("results/stream/runs/tuned__*__s1.json")):
        r = json.load(open(f))
        if r["mech"] in ("a", "f", "c"):
            continue
        cond = f"{r['mech']}|{r['teacher']}"
        cp = r["checkpoints"][-1]
        for sset in SETS:
            for q, mq in cp[sset + "_perq"].items():
                i = int(q)
                m0, s10, f20, f30 = lists[i]
                g = w.s.gold[i]
                k = round((mq["snn_r10"] - m0["snn_r10"]) * len(g))
                if k <= 0:
                    continue
                U = g - set(s10)
                c = tot[(cond, sset)]
                c["cases"] += 1
                if len(U) != k:
                    c["ambiguous"] += 1
                    continue
                c["chunks"] += k
                c["in_f20"] += len(U & set(f20))
                c["in_f30"] += len(U & set(f30))
                c["learned_fused30_changed"] += int(mq["fused_r30"] != m0["fused_r30"])
    agg = defaultdict(lambda: defaultdict(int))
    for (cond, sset), c in sorted(tot.items()):
        out["by_condition"][f"{cond}|{sset}"] = dict(c)
        for kk, v in c.items():
            agg[sset][kk] += v
    for sset in SETS:
        a = agg[sset]
        print(f"{sset}: cases {a['cases']} (ambiguous {a['ambiguous']}), new gold chunks {a['chunks']}: "
              f"in no-learning fused top 20 {a['in_f20']} ({a['in_f20'] / max(a['chunks'], 1):.1%}), "
              f"top 30 {a['in_f30']} ({a['in_f30'] / max(a['chunks'], 1):.1%})")
    for key, c in out["by_condition"].items():
        print(f"  {key}: chunks {c.get('chunks', 0)}, f20 {c.get('in_f20', 0)}, f30 {c.get('in_f30', 0)}, "
              f"ambiguous {c.get('ambiguous', 0)}")
    out["total"] = {s: dict(agg[s]) for s in SETS}
    json.dump(out, open("results/stream/check_new_gold.json", "w"), indent=1)


if __name__ == "__main__":
    main()
