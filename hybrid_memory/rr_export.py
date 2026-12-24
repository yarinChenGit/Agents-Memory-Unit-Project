"""
Step 8 export: every (question, chunk) pair the chosen model (gte_mb, both
roles) must score, minus the pairs already in its cache.

    python -m hybrid_memory.rr_export count     # counts only
    python -m hybrid_memory.rr_export export    # + writes colab_gte/

Pairs:
  benchmarks   every method's shortlist cut to the answering depth (20), for
               locomo (per conversation + pooled), limit, limit_small; SNN
               seeds 1-3 as in hybrid_benchmark.main
  stream pool  LoCoMo pooled, all questions: union of BM25, dense and SNN
               top 100, SNN starts tuned / draft (SNN_DEFAULTS) / blank
               (tuned, entity and concept gains 0) x seeds 1-5. This covers
               the teacher's judged set (fused top 30 + SNN top 10) and the
               answering shortlist (fused top 20) while the SNN drifts.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

import numpy as np

from . import bench_data
from .hybrid_benchmark import run_setting, snn_kwargs
from .reranker_zoo import ZooCache
from .retrievers import bm25_for, dense_for, snn_for

KEY = "gte_mb"
DEPTH = 20
BENCH_SEEDS = (1, 2, 3)
STREAM_SEEDS = (1, 2, 3, 4, 5)
POOL = 100
OUT = "colab_gte"


def benchmark_keys(name):
    ds = bench_data.load(name)
    tuned_all = json.load(open(f"tuning/{name}.json"))
    keys = set()
    for sname, settings in ds.settings.items():
        tuned = tuned_all[sname if sname in tuned_all else next(iter(tuned_all))]
        records, pending = [], []
        run_setting(ds, sname, settings, tuned, BENCH_SEEDS, records, pending)
        keys |= {(i, int(c)) for _, _, _, i, cand in pending for c in cand[:DEPTH]}
    return ds, keys


def stream_starts(tuned):
    blank = dict(snn_kwargs(tuned))
    blank["gains"] = {**tuned["gains"], "entity": 0.0, "concept": 0.0}
    return {"tuned": snn_kwargs(tuned), "draft": {}, "blank": blank}


def stream_keys():
    ds = bench_data.load("locomo")
    tuned = json.load(open("tuning/locomo.json"))["pooled"]
    s = ds.settings["pooled"][0]
    t0 = time.time()
    bm, de = bm25_for(ds, s, tuned["bm25_k1"], tuned["bm25_b"]), dense_for(ds, s)
    keys = set()
    for i in s.q_index:
        keys |= {(i, int(c)) for c, _ in bm.search(ds.qs[i]["question"], POOL)}
        keys |= {(i, int(c)) for c, _ in de.search(ds.Q[i], POOL)}
    print(f"  stream pool: BM25 + dense {len(keys):,} pairs [{time.time() - t0:.0f}s]", flush=True)
    for start, kw in stream_starts(tuned).items():
        for seed in STREAM_SEEDS:
            snn = snn_for(ds, s, seed=seed, **kw)
            for i in s.q_index:
                keys |= {(i, int(c)) for c, _ in snn.retrieve(ds.qs[i]["question"], ds.Q[i], top_k=POOL)}
            print(f"  stream pool: SNN {start} seed {seed}: {len(keys):,} pairs [{time.time() - t0:.0f}s]", flush=True)
    return keys


def main(write):
    plan = {}
    for name in ("locomo", "limit_small", "limit"):
        t0 = time.time()
        ds, keys = benchmark_keys(name)
        print(f"{name}: benchmark pairs {len(keys):,} [{time.time() - t0:.0f}s]", flush=True)
        if name == "locomo":
            sk = stream_keys()
            print(f"locomo: stream pool {len(sk):,}, union {len(keys | sk):,}", flush=True)
            keys |= sk
        cache = ZooCache(ds.work, ds.chunks, ds.qs, KEY)
        todo = sorted(keys - cache.scores.keys())
        print(f"{name}: {len(keys):,} pairs needed, {len(keys) - len(todo):,} cached, {len(todo):,} to score", flush=True)
        plan[name] = (ds, todo)
    total = sum(len(t) for _, t in plan.values())
    print(f"TOTAL to score: {total:,} pairs; T4 fp32 at 87 pairs/s about {total / 87 / 3600:.1f} h", flush=True)
    if not write:
        return
    os.makedirs(OUT, exist_ok=True)
    for name, (ds, todo) in plan.items():
        w = os.path.basename(ds.work)
        np.savez(f"{OUT}/pairs_{w}.npz", q=np.array([k[0] for k in todo], np.int64),
                 c=np.array([k[1] for k in todo], np.int64))
        json.dump({"questions": {str(q): ds.qs[q]["question"] for q in sorted({k[0] for k in todo})},
                   "chunks": {str(c): ds.chunks[c]["text"] for c in sorted({k[1] for k in todo})}},
                  open(f"{OUT}/texts_{w}.json", "w", encoding="utf-8"))
        print(f"wrote {OUT}/pairs_{w}.npz ({len(todo):,})", flush=True)
    # 500 already-cached tuning pairs, rescored on Colab as a consistency check
    rng = np.random.default_rng(0)
    chk = []
    for w in ("work", "work_limit"):
        z = np.load(f"{w}/rr_cache_{KEY}.npz")
        sel = rng.choice(len(z["q"]), 250, replace=False)
        chk += [(w, int(z["q"][j]), int(z["c"][j]), float(z["s"][j])) for j in sel]
    texts = {}
    for name in ("locomo", "limit"):
        ds = bench_data.load(name)
        w = os.path.basename(ds.work)
        texts[w] = {"questions": {str(q): ds.qs[q]["question"] for ww, q, _, _ in chk if ww == w},
                    "chunks": {str(c): ds.chunks[c]["text"] for ww, _, c, _ in chk if ww == w}}
    json.dump({"pairs": chk, "texts": texts}, open(f"{OUT}/check.json", "w", encoding="utf-8"))
    here = os.path.dirname(__file__)
    for f in ("reranker_zoo.py", "colab_gte.py"):
        shutil.copyfile(f"{here}/{f}", f"{OUT}/{f}")
    print(f"wrote {OUT}/check.json (500 cached pairs), reranker_zoo.py, colab_gte.py", flush=True)


def merge(src=f"{OUT}/out"):
    """Colab scores -> work*/rr_cache_gte_mb.npz; then verify every exported pair is present"""
    for name in ("locomo", "limit_small", "limit"):
        ds = bench_data.load(name)
        w = os.path.basename(ds.work)
        z = np.load(f"{src}/scores_{KEY}_{w}.npz")
        p = np.load(f"{OUT}/pairs_{w}.npz")
        assert np.isfinite(z["s"]).all(), w
        assert len(z["q"]) == len(p["q"]), (w, len(z["q"]), len(p["q"]))
        cache = ZooCache(ds.work, ds.chunks, ds.qs, KEY)
        n0 = len(cache.scores)
        cache.add(z["q"], z["c"], z["s"], precision="float32")
        cache.save()
        back = ZooCache(ds.work, ds.chunks, ds.qs, KEY)        # reload from disk
        want = set(zip(p["q"].tolist(), p["c"].tolist()))
        missing = want - back.scores.keys()
        print(f"{w}: cache {n0:,} -> {len(back.scores):,} pairs; exported {len(want):,}, missing after merge {len(missing)}",
              flush=True)
        assert not missing


if __name__ == "__main__":
    {"count": lambda: main(False), "export": lambda: main(True), "merge": lambda: merge()}[sys.argv[1]]()
