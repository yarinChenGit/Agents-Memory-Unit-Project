"""
Tables and decision for W1, W2, R3 (rule: docs/PLAN_CONTEXT_RERANK.md, section 2).
Written while the Colab run was going, before any W1/W2/R3 score was seen.
LoCoMo tuning questions only. Nothing is scored here.

    python -m hybrid_memory.context_rerank_analysis     # -> results/context_rerank/decision.json

Condition 4 (at most 5 s per question on the laptop) must be measured
separately; it is reported as "not measured".
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import bench_data
from .context_rerank import NEW, RES, tops
from .context_teacher import SCORES
from .reranker_zoo import ZooCache
from .rr_choice import _paired_p

B = 5000


def load():
    ds = bench_data.load("locomo")
    out = {"A0": ZooCache(ds.work, ds.chunks, ds.qs, "gte_mb").scores}
    for f, names in ((SCORES, ("A1", "A2", "A3")), (f"{RES}/scores.npz", NEW)):
        z = np.load(f)
        keys = list(zip(z["q"].tolist(), z["c"].tolist()))
        out.update({n: dict(zip(keys, z[n].astype(float).tolist())) for n in names})
    return ds, out


def analyse(ds, S):
    top, gold = tops(), ds.settings["pooled"][0].gold
    qs = list(top)
    assert len(qs) == 383 and all(ds.qs[q]["conv"] <= 2 for q in qs), "tuning questions only"
    conv = np.array([ds.qs[q]["conv"] for q in qs])
    norm = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    H, R = {}, {}
    for m in ["A0", "A3", *NEW, "A0+A3", *(f"A0+{f}" for f in NEW)]:
        h, r = [], []
        for q in qs:
            v = [norm(np.array([S[f][q, c] for c in top[q]], float)) for f in m.split("+")]
            v = np.mean(v, axis=0) if len(v) > 1 else np.array([S[m][q, c] for c in top[q]], float)
            o = [top[q][j] for j in sorted(range(20), key=lambda j: (-v[j], top[q][j]))]
            h.append(o[0] in gold[q]); r.append(len(gold[q] & set(o[:5])) / len(gold[q]))
        H[m], R[m] = np.array(h, float), np.array(r)
    ix = np.random.default_rng(1).integers(0, len(qs), (B, len(qs)))

    def diff(X, a, b):
        d = X[a] - X[b]
        return {"gain": float(d.mean()), "ci": [float(v) for v in np.quantile(d[ix].mean(1), [.025, .975])],
                "p": float(_paired_p(X[a], X[b])), "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
    res = {"n_q": len(qs), "methods": {}}
    for m in H:
        res["methods"][m] = {"hit@1": float(H[m].mean()), "recall@5": float(R[m].mean()),
                             "hit@1_by_conversation": [float(H[m][conv == c].mean()) for c in (0, 1, 2)],
                             **{f"{n} vs {b}": diff(X, m, b) for b in ("A0", "A0+A3") for n, X in (("hit@1", H), ("recall@5", R)) if m != b}}
    cand = [f"A0+{f}" for f in NEW]
    order, held = sorted(cand, key=lambda m: res["methods"][m]["hit@1 vs A0"]["p"]), 0.0
    for i, m in enumerate(order):                              # Holm over the 3 candidates
        held = max(held, min(1.0, (len(order) - i) * res["methods"][m]["hit@1 vs A0"]["p"]))
        res["methods"][m]["holm_p"] = held
    base = res["methods"]["A0"]["hit@1_by_conversation"]
    for m in cand:
        x = res["methods"][m]
        x["conditions"] = {
            "1 hit@1 above A0 (interval, Holm p < .05)": x["hit@1 vs A0"]["ci"][0] > 0 and x["holm_p"] < .05,
            "2 hit@1 above A0+A3 (interval)": x["hit@1 vs A0+A3"]["ci"][0] > 0,
            "3 recall@5 not below A0+A3, and above A0 (interval)":
                x["recall@5"] >= res["methods"]["A0+A3"]["recall@5"] and x["recall@5 vs A0"]["ci"][0] > 0,
            "4 at most 5 s per question": "not measured",
            "5 hit@1 not below A0 in any conversation": all(a >= b for a, b in zip(x["hit@1_by_conversation"], base))}
    ok = [m for m in cand if all(v is True for k, v in res["methods"][m]["conditions"].items() if not k.startswith("4"))]
    res["pass_all_but_speed"] = sorted(ok, key=lambda m: -res["methods"][m]["hit@1"])
    return res


def show(res):
    f = lambda d: f"{d['gain']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] p {d['p']:.4f} (+{d['better']}/-{d['worse']})"
    for m, x in res["methods"].items():
        print(f"{m:6s} hit@1 {x['hit@1']:.4f} R@5 {x['recall@5']:.4f} conv {np.round(x['hit@1_by_conversation'], 3).tolist()}")
        for k, v in x.items():
            if " vs " in k:
                print(f"         {k}: {f(v)}")
        if "conditions" in x:
            print(f"         Holm p {x['holm_p']:.4f}", {k[0]: v for k, v in x["conditions"].items()})
    print("PASS ALL BUT SPEED:", res["pass_all_but_speed"])


if __name__ == "__main__":
    r = analyse(*load())
    os.makedirs(RES, exist_ok=True)
    json.dump(r, open(f"{RES}/decision.json", "w"), indent=1)
    show(r)
