"""
Tune the SNN, BM25 and RRF settings on TUNING QUESTIONS ONLY.

    python -m hybrid_memory.tune_snn locomo
    python -m hybrid_memory.tune_snn limit_small
    python -m hybrid_memory.tune_snn limit          (after the full LIMIT embedding)

LoCoMo: questions of conversations 1-3 (per-conversation memories 1-3, and
the pooled memory with all turns stored). LIMIT: the 200 tuning queries of
split.json. Nothing from the report questions is read.

Step A  population code (n_pop, pop_k), population group alone
Step B  group_norm, entity / concept gains, ent_norm_power, all groups (theta small)
Step C  BM25 (k1, b); then theta and the SNN's RRF weight in BM25 + dense + SNN
Criterion: recall@10 on LoCoMo, recall@2 on LIMIT for steps A-B (the SNN's own
ranking); for step C the recall of the fused list at the reranker depth
(recall@30 LoCoMo; recall@100 full LIMIT; recall@2 limit-small, where 46
documents make recall@100 automatic). Seed 1. Writes tuning/<dataset>.json.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

import numpy as np

from . import bench_data
from .fusion import rrf
from .retrievers import SNN_DEFAULTS, bm25_for, dense_for, snn_for


def tune_settings(ds):
    """(setting name, [Settings], tuning question ids per Setting)."""
    out = []
    for sname, settings in ds.settings.items():
        groups = []
        for s in settings:
            q = [i for i in s.q_index if s.split[i] == "tune"]
            if q:
                groups.append((s, q))
        out.append((sname, groups))
    return out


def crit_snn(ds):
    return 10 if ds.name == "locomo" else 2


def crit_fused(ds):
    return {"locomo": 30, "limit_small": 2, "limit": 100}[ds.name]


def mean_recall(lists, golds, k):
    """(recall@k, MRR over the gold chunks) -- the MRR only breaks ties."""
    rec = np.mean([len(g & set(l[:k])) / len(g) for l, g in zip(lists, golds)])
    mrr = np.mean([np.mean([1.0 / (l.index(c) + 1) if c in l else 0.0 for c in g])
                   for l, g in zip(lists, golds)])
    return (round(float(rec), 6), float(mrr))


def snn_lists(ds, mems, groups, k, sel=None):
    lists, golds = [], []
    for m, (s, q) in zip(mems, groups):
        for i in q:
            lists.append([c for c, _ in m.retrieve(ds.qs[i]["question"], ds.Q[i], top_k=k, groups=sel)])
            golds.append(s.gold[i])
    return lists, golds


def run(name):
    ds = bench_data.load(name)
    os.makedirs("tuning", exist_ok=True)
    result = {}
    kc, kf = crit_snn(ds), crit_fused(ds)
    for sname, groups in tune_settings(ds):
        nq = sum(len(q) for _, q in groups)
        print(f"\n=== {name} / {sname}: {len(groups)} memories, {nq} tuning questions ===", flush=True)
        best = {}

        # ---- A: population code
        print(f"A. population only, recall@{kc}")
        scoreA = {}
        for n_pop, pop_k in itertools.product((4096, 8192, 16384, 32768, 65536), (64, 128, 256, 512, 1024)):
            t0 = time.time()
            mems = [snn_for(ds, s, n_pop=n_pop, pop_k=pop_k, theta=1e-3) for s, _ in groups]
            r = mean_recall(*snn_lists(ds, mems, groups, kc, ("population",)), kc)
            scoreA[(n_pop, pop_k)] = r
            print(f"   n_pop {n_pop:6d} pop_k {pop_k:4d}: {r[0]:.3f} (MRR {r[1]:.3f})   [{time.time() - t0:.1f}s]", flush=True)
        n_pop, pop_k = max(scoreA, key=scoreA.get)
        best.update(n_pop=n_pop, pop_k=pop_k)
        print(f"   -> n_pop={n_pop} pop_k={pop_k}")

        # ---- B: groups
        print(f"B. all groups, recall@{kc} (theta 1e-3)")
        scoreB = {}
        for gn in (True, False):
            for enp in (0.0, 0.25, 0.5):
                mems = [snn_for(ds, s, n_pop=n_pop, pop_k=pop_k, theta=1e-3, group_norm=gn,
                                ent_norm_power=enp) for s, _ in groups]
                acts = [[m.encode_query(ds.qs[i]["question"], ds.Q[i]) for i in q]
                        for m, (s, q) in zip(mems, groups)]
                ent_grid = (0.0, 0.1, 0.25, 0.5, 1.0) if gn else (0.0, 0.01, 0.05, 0.25, 1.0)
                con_grid = (0.0, 0.15, 0.3, 0.6) if gn else (0.0, 0.01, 0.05, 0.3)
                for ge, gc in itertools.product(ent_grid, con_grid):
                    lists, golds = [], []
                    for m, (s, q), A in zip(mems, groups, acts):
                        m.gains.update(entity=ge, concept=gc, population=1.0)
                        for i, a in zip(q, A):
                            t = m.spike_times(m.input_current(a))
                            fin = np.flatnonzero(np.isfinite(t))
                            lists.append(fin[np.lexsort((fin, t[fin]))][:kc].tolist())
                            golds.append(s.gold[i])
                    scoreB[(gn, enp, ge, gc)] = mean_recall(lists, golds, kc)
                top = sorted(((v, k) for k, v in scoreB.items() if k[:2] == (gn, enp)), reverse=True)[:3]
                print(f"   group_norm={gn!s:5s} ent_norm_power={enp}: best "
                      + "; ".join(f"entity {k[2]} concept {k[3]} -> {v[0]:.3f}" for v, k in top), flush=True)
        gn, enp, ge, gc = max(scoreB, key=scoreB.get)
        best.update(group_norm=gn, ent_norm_power=enp,
                    gains={"entity": ge, "concept": gc, "population": 1.0, "word": 1.0})
        print(f"   -> group_norm={gn} ent_norm_power={enp} entity={ge} concept={gc} "
              f"({scoreB[(gn, enp, ge, gc)][0]:.3f})")

        # ---- C: BM25, theta, RRF weight
        print(f"C. fused BM25 + dense + SNN, recall@{kf} of the fused list")
        depth = ds.n_each
        dense = [dense_for(ds, s) for s, _ in groups]
        dl = {i: [c for c, _ in d.search(ds.Q[i], depth)] for d, (s, q) in zip(dense, groups) for i in q}
        golds = [s.gold[i] for s, q in groups for i in q]
        order = [i for s, q in groups for i in q]
        scoreBM = {}
        bl_by = {}
        for k1, b in ((0.9, 0.4), (1.2, 0.75)):
            bms = [bm25_for(ds, s, k1, b) for s, _ in groups]
            bl = {i: [c for c, _ in bm.search(ds.qs[i]["question"], depth)] for bm, (s, q) in zip(bms, groups) for i in q}
            bl_by[(k1, b)] = bl
            scoreBM[(k1, b)] = mean_recall([[c for c, _ in rrf([bl[i], dl[i]], top=kf)] for i in order],
                                           golds, kf)
            print(f"   BM25 k1={k1} b={b}: BM25 alone recall@{kf} "
                  f"{mean_recall([bl[i] for i in order], golds, kf)[0]:.3f}; BM25 + dense {scoreBM[(k1, b)][0]:.3f}")
        k1, b = max(scoreBM, key=scoreBM.get)
        best.update(bm25_k1=k1, bm25_b=b)
        bl = bl_by[(k1, b)]
        mems = [snn_for(ds, s, **{k: best[k] for k in ("n_pop", "pop_k", "group_norm", "ent_norm_power", "gains")},
                        theta=1e-3) for s, _ in groups]
        acts = {i: m.encode_query(ds.qs[i]["question"], ds.Q[i]) for m, (s, q) in zip(mems, groups) for i in q}
        mem_of = {i: m for m, (s, q) in zip(mems, groups) for i in q}
        scoreC = {}
        for theta in (0.01, 0.05, 0.1, 0.2, 0.3):
            sl = {}
            for i in order:
                m = mem_of[i]
                m.theta = theta
                t = m.spike_times(m.input_current(acts[i]))
                fin = np.flatnonzero(np.isfinite(t))
                sl[i] = fin[np.lexsort((fin, t[fin]))][:depth].tolist()
            for w in (0.5, 1.0, 2.0):
                scoreC[(theta, w)] = mean_recall(
                    [[c for c, _ in rrf([bl[i], dl[i], sl[i]], weights=[1, 1, w], top=kf)] for i in order],
                    golds, kf)
            print(f"   theta {theta:4.2f}: SNN weight 0.5/1/2 -> "
                  + " / ".join(f"{scoreC[(theta, w)][0]:.3f}" for w in (0.5, 1.0, 2.0))
                  + f"   (median SNN list {int(np.median([len(v) for v in sl.values()]))})", flush=True)
        theta, w = max(scoreC, key=scoreC.get)
        best.update(theta=theta, rrf_weights={"bm25": 1.0, "dense": 1.0, "snn": w})
        print(f"   -> theta={theta} SNN RRF weight={w} ({scoreC[(theta, w)][0]:.3f}); "
              f"BM25 + dense alone {scoreBM[(k1, b)][0]:.3f}")
        result[sname] = best
    path = f"tuning/{name}.json"
    json.dump(result, open(path, "w"), indent=1)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    run(sys.argv[1])
