"""
Teacher error rates: the final gte_mb rule next to the old MiniLM rule, on
the same fixed judged sets (proposed system, SNN seed 1, no learning).

    python -m hybrid_memory.rr_teacher_errors

Judged set = fused top 30 (LoCoMo pooled) / top 100 (LIMIT) + the SNN's top 10.
  gte_mb  rr_teacher_final: z-scored, +1 z > T_POS and raw > FLOOR, -1 z < T_NEG, cap 3 (and cap 1)
  MiniLM  reward.reranker_rewards (top 3 above logit 0 -> +1; SNN top 10 ranked >= 20
          and below 0 -> -1), as in learning.py; the historic 67% / 40% were measured
          while the SNN learned, so the static numbers here can differ.
Question sets:
  LoCoMo report      conversations 4-10, 1,152 questions (never used to calibrate either rule)
  LoCoMo tune-rep    the reporting half of the tuning questions (as in RERANKER_CHOICE §10)
  LIMIT tune-rep     the reporting half of LIMIT's tuning queries
LIMIT report queries: gte_mb has only their top 20 cached, not the top 100 the
rule judges, so they are counted and skipped (no CPU scoring).
"""
from __future__ import annotations

import json

import numpy as np

from . import bench_data
from .fusion import rrf
from .hybrid_benchmark import RERANK_MAXLEN, snn_kwargs
from .rerank import BenchReranker
from .reranker_zoo import ZooCache
from .retrievers import bm25_for, dense_for, snn_for
from .reward import reranker_rewards
from .rr_choice import RES

DEEP = {"locomo": 30, "limit": 100}


def judged_sets(name, qidx):
    ds = bench_data.load(name)
    sname = "pooled" if name == "locomo" else "limit"
    tuned = json.load(open(f"tuning/{name}.json"))[sname]
    s = ds.settings[sname][0]
    w = tuned["rrf_weights"]
    bm, de = bm25_for(ds, s, tuned["bm25_k1"], tuned["bm25_b"]), dense_for(ds, s)
    snn = snn_for(ds, s, seed=1, **snn_kwargs(tuned))
    out = {}
    for i in qidx:
        bl = [c for c, _ in bm.search(ds.qs[i]["question"], ds.n_each)]
        dl = [c for c, _ in de.search(ds.Q[i], ds.n_each)]
        sl = [int(c) for c, _ in snn.retrieve(ds.qs[i]["question"], ds.Q[i], top_k=ds.n_each)]
        fused = [int(c) for c, _ in rrf([bl, dl, sl], weights=[w["bm25"], w["dense"], w["snn"]], top=DEEP[name])]
        out[i] = {"judge": list(dict.fromkeys(fused + sl[:10])), "snn10": sl[:10], "gold": set(s.gold[i])}
    return ds, s, out


def gte_rule(z_all, raw, snn_mask, p, cap):
    z = (raw - raw.mean()) / (raw.std() + 1e-9)
    pos = (z > p["t_pos"]) & (raw > p["floor"])
    cand = np.where(snn_mask & (z < p["t_neg"]) & ~pos)[0]
    neg = np.zeros_like(pos)
    neg[cand[np.argsort(z[cand], kind="stable")][:cap]] = True
    return pos, neg


def rates(js, ds, p):
    gte = ZooCache(ds.work, ds.chunks, ds.qs, "gte_mb").scores
    mini = BenchReranker(ds.work, ds.chunks, ds.qs, max_length=RERANK_MAXLEN[ds.name]).scores
    need = {(q, c) for q, r in js.items() for c in r["judge"]}
    miss_g, miss_m = len(need - gte.keys()), len(need - mini.keys())
    if miss_g or miss_m:
        return {"missing_gte": miss_g, "missing_minilm": miss_m}
    res = {"n_questions": len(js)}
    for cap in (3, 1):
        a = np.zeros(5)
        for q, r in js.items():
            raw = np.array([gte[(q, c)] for c in r["judge"]])
            snn = np.array([c in set(r["snn10"]) for c in r["judge"]])
            g = np.array([c in r["gold"] for c in r["judge"]])
            pos, neg = gte_rule(None, raw, snn, p, cap)
            a += (pos.sum(), np.sum(pos & ~g), neg.sum(), np.sum(neg & g), np.sum(pos & g))
        n = len(js)
        res[f"gte_mb cap {cap}"] = {"plus_per_q": a[0] / n, "wrong_plus_rate": a[1] / max(a[0], 1),
                                   "correct_plus_per_q": a[4] / n, "minus_per_q": a[2] / n,
                                   "wrong_minus_rate": a[3] / max(a[2], 1)}
    a = np.zeros(5)
    for q, r in js.items():
        rw = reranker_rewards({c: mini[(q, c)] for c in r["judge"]}, r["snn10"])
        pos = [c for c, v in rw.items() if v > 0]
        neg = [c for c, v in rw.items() if v < 0]
        a += (len(pos), sum(c not in r["gold"] for c in pos), len(neg), sum(c in r["gold"] for c in neg),
              sum(c in r["gold"] for c in pos))
    n = len(js)
    res["MiniLM old rule"] = {"plus_per_q": a[0] / n, "wrong_plus_rate": a[1] / max(a[0], 1),
                              "correct_plus_per_q": a[4] / n, "minus_per_q": a[2] / n,
                              "wrong_minus_rate": a[3] / max(a[2], 1)}
    return res


def main():
    p = json.load(open(f"{RES}/teacher_final.json"))
    out = {}
    for name in ("locomo", "limit"):
        ds = bench_data.load(name)
        sname = "pooled" if name == "locomo" else "limit"
        s = ds.settings[sname][0]
        tune = sorted(i for i in s.q_index if s.split[i] == "tune")
        rng = np.random.default_rng(0)
        cal = set(rng.choice(tune, len(tune) // 2, replace=False).tolist())
        sets = {"tune-rep": [i for i in tune if i not in cal],
                "report": sorted(i for i in s.q_index if s.split[i] == "report")}
        for lab, qidx in sets.items():
            ds, s, js = judged_sets(name, qidx)
            r = rates(js, ds, p)
            out[f"{name} {lab}"] = r
            print(f"{name} {lab}: {json.dumps(r, default=float)[:600]}", flush=True)
    json.dump(out, open(f"{RES}/teacher_errors.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
