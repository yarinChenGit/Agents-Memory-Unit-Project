"""
Choosing the rerankers (teacher and answering model) on TUNING questions only.

    python -m hybrid_memory.rr_choice build        # shortlists, depth table, colab_rr/ export
    python -m hybrid_memory.rr_choice merge DIR    # Colab outputs -> work*/rr_cache_<key>.npz (new files)
    python -m hybrid_memory.rr_choice analyze      # teacher + answering tables -> results/reranker_choice/

Data (SNN seed 1, the tuned settings of tuning/<dataset>.json, i.e. the
proposed system BM25 + dense + SNN with RRF):
  LoCoMo  conversations 1-3 (0-based 0-2, 383 questions); the fused top 30 per
          question, both per conversation and pooled, plus the SNN's own top 10
          (the -1 rule judges the SNN's top 10, as in learning.py)
  LIMIT   the 200 tuning queries of work_limit/split.json; the fused top 100
          plus the SNN's top 10
Depth table: for each cut-off k, the share of questions with at least one gold
chunk in the fused top k, and the mean recall@k.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

import numpy as np

from . import bench_data
from .fusion import rrf
from .hybrid_benchmark import snn_kwargs
from .retrievers import bm25_for, dense_for, snn_for

RES = "results/reranker_choice"
OUT = "colab_rr"
DEPTHS = {"locomo": (10, 15, 20, 30), "limit": (10, 15, 20, 30, 50, 100)}


def shortlists():
    """{(dataset, setting): {q: {"fused": [...], "snn10": [...], "gold": [...]}}}"""
    out = {}
    for name in ("locomo", "limit"):
        ds = bench_data.load(name)
        tuned_all = json.load(open(f"tuning/{name}.json"))
        deep = 30 if name == "locomo" else 100
        for sname, settings in ds.settings.items():
            tuned = tuned_all[sname if sname in tuned_all else next(iter(tuned_all))]
            w = tuned["rrf_weights"]
            rows = {}
            for s in settings:
                qidx = [i for i in s.q_index if s.split[i] == "tune"]
                if not qidx:
                    continue
                t0 = time.time()
                bm, de = bm25_for(ds, s, tuned["bm25_k1"], tuned["bm25_b"]), dense_for(ds, s)
                snn = snn_for(ds, s, seed=1, **snn_kwargs(tuned))
                for i in qidx:
                    bl = [c for c, _ in bm.search(ds.qs[i]["question"], ds.n_each)]
                    dl = [c for c, _ in de.search(ds.Q[i], ds.n_each)]
                    sl = [c for c, _ in snn.retrieve(ds.qs[i]["question"], ds.Q[i], top_k=ds.n_each)]
                    fused = [c for c, _ in rrf([bl, dl, sl], weights=[w["bm25"], w["dense"], w["snn"]], top=deep)]
                    rows[i] = {"fused": [int(c) for c in fused], "snn10": [int(c) for c in sl[:10]],
                               "gold": sorted(int(g) for g in s.gold[i])}
                print(f"  {name} / {sname} / {s.name}: {len(qidx)} tuning questions [{time.time() - t0:.0f}s]", flush=True)
            out[(name, sname)] = rows
    return out


def depth_table(sl):
    tab = {}
    for (name, sname), rows in sl.items():
        for k in DEPTHS[name]:
            anyg = np.mean([bool(set(r["fused"][:k]) & set(r["gold"])) for r in rows.values()])
            rec = np.mean([len(set(r["fused"][:k]) & set(r["gold"])) / len(r["gold"]) for r in rows.values()])
            tab[f"{name}/{sname}/{k}"] = {"any_gold": float(anyg), "recall": float(rec), "n": len(rows)}
    return tab


def build():
    os.makedirs(RES, exist_ok=True)
    sl = shortlists()
    json.dump({f"{a}|{b}": {str(q): r for q, r in rows.items()} for (a, b), rows in sl.items()},
              open(f"{RES}/shortlists.json", "w"))
    tab = depth_table(sl)
    json.dump(tab, open(f"{RES}/depth.json", "w"), indent=1)
    print("\nshare of tuning questions with a gold chunk in the fused top k (mean recall@k)")
    for key, v in tab.items():
        print(f"  {key:32s} {v['any_gold']:.3f}  ({v['recall']:.3f})  n={v['n']}")
    # ---- export for Colab
    os.makedirs(OUT, exist_ok=True)
    works = {"locomo": "work", "limit": "work_limit"}
    pairs = {"locomo": set(), "limit": set()}
    for (name, _), rows in sl.items():
        for q, r in rows.items():
            pairs[name].update((q, c) for c in r["fused"] + r["snn10"])
    rng = np.random.default_rng(0)
    pooled = sl[("locomo", "pooled")]
    lim = sl[("limit", "limit")]
    cq_loc = sorted(rng.choice(sorted(pooled), 10, replace=False).tolist())
    cq_lim = sorted(rng.choice(sorted(lim), 2, replace=False).tolist())
    check = [("work", q, c) for q in cq_loc for c in pooled[q]["fused"][:30]] + \
            [("work_limit", q, c) for q in cq_lim for c in lim[q]["fused"][:100]]
    for name, w in works.items():
        ds = bench_data.load(name)
        keys = sorted(pairs[name])
        np.savez(f"{OUT}/pairs_{w}.npz", q=np.array([k[0] for k in keys], np.int64),
                 c=np.array([k[1] for k in keys], np.int64))
        need = set(keys)
        json.dump({"questions": {str(q): ds.qs[q]["question"] for q in sorted({k[0] for k in need})},
                   "chunks": {str(c): ds.chunks[c]["text"] for c in sorted({k[1] for k in need})}},
                  open(f"{OUT}/texts_{w}.json", "w", encoding="utf-8"))
        print(f"wrote {OUT}/pairs_{w}.npz: {len(keys):,} pairs")
    np.savez(f"{OUT}/check.npz", work=np.array([c[0] for c in check]),
             q=np.array([c[1] for c in check], np.int64), c=np.array([c[2] for c in check], np.int64))
    here = os.path.dirname(__file__)
    for f in ("reranker_zoo.py", "colab_rr.py"):
        shutil.copyfile(f"{here}/{f}", f"{OUT}/{f}")
    print(f"wrote {OUT}/check.npz ({len(check)} pairs: 10 LoCoMo questions x 30, 2 LIMIT queries x 100), "
          f"reranker_zoo.py, colab_rr.py")


def merge(src):
    from .reranker_zoo import MODELS, ZooCache
    rep = json.load(open(f"{src}/colab_report.json"))
    for name, w in (("locomo", "work"), ("limit", "work_limit")):
        ds = bench_data.load(name)
        for key in MODELS:
            f = f"{src}/scores_{key}_{w}.npz"
            if not os.path.exists(f):
                print(f"  {f} missing"); continue
            z = np.load(f)
            assert np.isfinite(z["s"]).all()
            zc = ZooCache(ds.work, ds.chunks, ds.qs, key)
            n0 = len(zc.scores)
            zc.add(z["q"], z["c"], z["s"], precision=rep[key]["precision"])
            zc.save()
            print(f"  {key} {w}: {n0:,} -> {len(zc.scores):,} pairs ({rep[key]['precision']})")


def _load_sl():
    raw = json.load(open(f"{RES}/shortlists.json"))
    return {tuple(k.split("|")): {int(q): r for q, r in v.items()} for k, v in raw.items()}


def _paired_p(a, b, n=20000, seed=0):
    """two-sided sign-flip permutation p for mean(a - b)"""
    d = np.asarray(a, float) - np.asarray(b, float)
    if not d.any():
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    flips = rng.choice((-1.0, 1.0), size=(n, len(d)))
    return float(((np.abs((flips * d).mean(1)) >= obs - 1e-12).sum() + 1) / (n + 1))


def teacher_measures(score, rows, thr):
    from .reward import reranker_rewards
    tp = np_ = fn = wneg = nneg = 0
    for q, r in rows.items():
        judge = list(dict.fromkeys(r["fused"] + r["snn10"]))
        g = set(r["gold"])
        rw = reranker_rewards({c: score(q, c) for c in judge}, r["snn10"], threshold=thr)
        pos = {c for c, v in rw.items() if v > 0}
        neg = {c for c, v in rw.items() if v < 0}
        tp += len(pos & g); np_ += len(pos)
        fn += len((g & set(judge)) - pos)
        wneg += len(neg & g); nneg += len(neg)
    prec = tp / np_ if np_ else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return {"precision": prec, "recall": rec, "n_plus": np_, "neg_on_gold": wneg / nneg if nneg else 0.0,
            "n_minus": nneg}


def calibrate(score, rows, seed=0):
    """threshold on the raw score, picked on a fixed random half to maximise
    F0.5 of the +1 rewards (precision weighted twice recall); reported on the other half"""
    qs = sorted(rows)
    rng = np.random.default_rng(seed)
    cal = set(rng.choice(qs, len(qs) // 2, replace=False).tolist())
    A = {q: rows[q] for q in qs if q in cal}
    B = {q: rows[q] for q in qs if q not in cal}
    vals = np.array([score(q, c) for q, r in A.items() for c in set(r["fused"][:3]) | set(r["snn10"])])
    grid = np.unique(np.quantile(vals, np.linspace(0, 0.995, 120)))
    best, bt = -1, 0.0
    for t in grid:
        m = teacher_measures(score, A, t)
        if not m["n_plus"]:
            continue
        f = 1.25 * m["precision"] * m["recall"] / (0.25 * m["precision"] + m["recall"] + 1e-12)
        if f > best:
            best, bt = f, float(t)
    return bt, teacher_measures(score, B, bt), teacher_measures(score, B, 0.0)


def analyze():
    from .reranker_zoo import MODELS, ZooCache, cache_path
    sl = _load_sl()
    caches = {}
    for name, w in (("locomo", "work"), ("limit", "work_limit")):
        ds = bench_data.load(name)
        for key in MODELS:
            if os.path.exists(cache_path(ds.work, key)):
                caches[(name, key)] = ZooCache(ds.work, ds.chunks, ds.qs, key)
    keys = [k for k in MODELS if ("locomo", k) in caches and ("limit", k) in caches]
    out = {"answering": {}, "teacher": {}, "perq": {}}
    mets = {"locomo": (("hit@1", 1), ("R@5", 5), ("R@10", 10)), "limit": (("R@2", 2), ("R@10", 10))}
    for (name, sname), rows in sl.items():
        for k in DEPTHS[name]:
            for key in ["none"] + keys:
                vals = {m: [] for m, _ in mets[name]}
                for q in sorted(rows):
                    r = rows[q]
                    cand = r["fused"][:k]
                    if key != "none":
                        cz = caches[(name, key)]
                        cand = sorted(cand, key=lambda c: (-cz.scores[(q, c)], c))
                    g = set(r["gold"])
                    for m, kk in mets[name]:
                        vals[m].append(float(cand[0] in g) if m == "hit@1" else len(g & set(cand[:kk])) / len(g))
                out["answering"][f"{name}|{sname}|{k}|{key}"] = {m: float(np.mean(v)) for m, v in vals.items()}
                out["perq"][f"{name}|{sname}|{k}|{key}"] = vals
    for name, sname in (("locomo", "pooled"), ("locomo", "per_conversation"), ("limit", "limit")):
        rows = sl[(name, sname)]
        for key in keys:
            cz = caches[(name, key)]
            thr, cal, zero = calibrate(lambda q, c: cz.scores[(q, c)], rows)
            out["teacher"][f"{name}|{sname}|{key}"] = {"threshold": thr, "calibrated": cal, "threshold0": zero}
    json.dump(out, open(f"{RES}/analysis.json", "w"), indent=1)
    print(f"wrote {RES}/analysis.json ({len(keys)} models)")
    return out


if __name__ == "__main__":
    {"build": lambda: build(), "merge": lambda: merge(sys.argv[2]), "analyze": lambda: analyze()}[sys.argv[1]]()
