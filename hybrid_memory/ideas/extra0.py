"""
Two extra checks after Step 0 (rules: docs/ideas/PRE_0b.md). Nothing is scored.

    PYTHONHASHSEED=1 python -m hybrid_memory.ideas.extra0 links   # -> results/ideas/links_reserved.json
    PYTHONHASHSEED=1 python -m hybrid_memory.ideas.extra0 limit   # -> results/ideas/limit_listlength.json
"""
from __future__ import annotations

import gc
import json
import sys

import numpy as np

from .. import bench_data, link_test as lt
from ..fusion import rrf
from ..hybrid_benchmark import snn_kwargs
from ..retrievers import bm25_for, dense_for, snn_for
from .harness import RES, frozen_R, merge, paired, require_hashseed, reserve, save_json


def links():
    R, (ds, s, t, snn) = frozen_R(), lt.world()
    bm, de = bm25_for(ds, s, t["bm25_k1"], t["bm25_b"]), dense_for(ds, s)
    qs = [q for q in s.q_index if s.split[q] == "tune"]
    assert len(qs) == 383 and all(ds.qs[q]["conv"] <= 2 for q in qs)
    M, w = len(ds.chunks), t["rrf_weights"]
    link = {"T": lt.turn_links(ds.chunks), "F": [v for _, v in sorted(lt.related(ds, snn, range(M)).items())]}
    old = json.load(open("results/links/link_test.json"))
    top = {}
    put = lambda *k, l: top.setdefault(k, []).append(l[:20])
    order = lambda x, n: [int(c) for c in np.lexsort((np.arange(M), -x))[:n] if x[c] > 0]
    for q in qs:
        text, emb = ds.qs[q]["question"], ds.Q[q]
        b, d = [c for c, _ in bm.search(text, 50)], [c for c, _ in de.search(emb, 50)]
        x = snn.normalised_current(snn.input_current(snn.encode_query(text, emb)))
        x = np.where(x > snn.theta, x, 0.0)
        own = order(x, 50)
        fused = rrf([b, d, own], weights=[w["bm25"], w["dense"], w["snn"]])
        ids, y, pos = [c for c, _ in fused], np.zeros(M), {}
        for i, (c, v) in enumerate(fused):
            y[c], pos[c] = v / fused[0][1], i
        put("S0", "x1", 0, l=ids)
        put("S0", "R", 0, l=reserve(ids, own, R))
        for g in lt.GRID:
            for a, k in (("SNN-T", "T"), ("SNN-F", "F")):
                n = order(lt.boost(x, own[:20], link[k], g), 50)
                put(a, "x1", g, l=merge((b, d, n), w))
                put(a, "R", g, l=merge((b, d, n), w, ("R", R)))
            z = lt.boost(y, ids[:20], link["T"], g)
            m = sorted(np.flatnonzero(z > 0).tolist(), key=lambda c: (-z[c], pos.get(c, M + c)))
            put("MERGED-T", "x1", g, l=m)
            put("MERGED-T", "R", g, l=reserve(m, own, R))
    gold = [s.gold[q] for q in qs]
    rec = {k: np.array([len(g & set(r)) / len(g) for g, r in zip(gold, v)]) for k, v in top.items()}
    hit = {k: v > 0 for k, v in rec.items()}
    cal = set(np.random.default_rng(0).choice(sorted(qs), len(qs) // 2, replace=False).tolist())
    H = [np.array([i for i, q in enumerate(qs) if (q in cal) == h]) for h in (True, False)]
    rng = np.random.default_rng(1)
    draws = [[h[rng.integers(0, len(h), len(h))] for h in H] for _ in range(lt.B)]
    pick = lambda a, o, i: max(lt.GRID, key=lambda g: (round(rec[a, o, g][i].mean(), 12), -g))
    out = {"R": R, "S0": {o: {"recall@20": float(rec["S0", o, 0].mean()), "questions_with_right_chunk": int(hit["S0", o, 0].sum())} for o in ("x1", "R")}, "arms": {}}
    for a in ("SNN-T", "SNN-F", "MERGED-T"):
        for o in ("x1", "R"):
            g = [pick(a, o, h) for h in H]
            v, ht = np.zeros(len(qs)), np.zeros(len(qs), bool)
            for h, x in zip(H, g[::-1]):
                v[h], ht[h] = rec[a, o, x][h], hit[a, o, x][h]
            r = out["arms"][f"{a} {o}"] = {"g_chosen": g, "recall@20": float(v.mean()), "questions_with_right_chunk": int(ht.sum())}
            G = [[pick(a, o, h) for h in d] for d in draws]
            for ref in ("x1", "R"):
                b0 = rec["S0", ref, 0]
                boot = [np.concatenate([rec[a, o, x[1 - k]][d[k]] - b0[d[k]] for k in (0, 1)]).mean() for d, x in zip(draws, G)]
                r[f"against S0 {ref}"] = {"gain": float((v - b0).mean()), "ci": [float(c) for c in np.quantile(boot, [.025, .975])], "p": float(lt._paired_p(v, b0)),
                                          "better": int((v > b0 + 1e-12).sum()), "worse": int((v < b0 - 1e-12).sum())}
            r["passes the old rule"] = r["against S0 x1"]["ci"][0] > 0 and r["questions_with_right_chunk"] >= out["S0"]["x1"]["questions_with_right_chunk"]
            if o == "x1":                                         # must be last night's numbers
                assert abs(r["against S0 x1"]["gain"] - old["arms"][a]["gain"]) < 1e-12 and np.allclose(r["against S0 x1"]["ci"], old["arms"][a]["gain_ci"], atol=1e-12)
    save_json(f"{RES}/links_reserved.json", out)
    print(json.dumps(out, indent=1))


def limit():
    ds, t = bench_data.load("limit"), json.load(open("tuning/limit.json"))["limit"]
    s, w = ds.settings["limit"][0], t["rrf_weights"]
    qs = [q for q in s.q_index if s.split[q] == "tune"]
    old = json.load(open("results/night/exp1.json"))["per_question"]
    assert len(qs) == 200 and sorted(old) == sorted(map(str, qs))
    z = np.load("work_limit/rr_cache_gte_mb.npz")
    keep = np.isin(z["q"], qs)
    S = {(int(q), int(c)): float(v) for q, c, v in zip(z["q"][keep], z["c"][keep], z["s"][keep])}
    base = {q: (old[str(q)]["bm25"], old[str(q)]["dense"]) for q in qs}
    V, missing, same, changed = {}, {50: set(), 100: set()}, 0, 0
    for seed in (1, 2, 3):
        gc.collect()
        m = snn_for(ds, s, seed=seed, **snn_kwargs(t))
        for q in qs:
            text, g = ds.qs[q]["question"], s.gold[q]
            full = [int(c) for c, _ in m.retrieve(text, ds.Q[q], top_k=100)]
            assert [int(c) for c, _ in m.retrieve(text, ds.Q[q], top_k=50)] == full[:50]
            tops = {}
            for n in (100, 50):
                f = merge([l[:n] for l in (*base[q], full)], w)
                top = tops[n] = f[:20]
                for k in (2, 10, 20, 100):
                    V.setdefault((n, f"merged recall@{k}"), []).append(len(g & set(f[:k])) / len(g))
                no = [c for c in top if (q, c) not in S]
                missing[n].update((q, c) for c in no)
                for name, right, wrong in (("lowest", -1e9, 1e9), ("highest", 1e9, -1e9)):   # unknown scores, worst and best case
                    o = sorted(top, key=lambda c: (-S.get((q, c), right if c in g else wrong), c))
                    for k in (2, 10):
                        V.setdefault((n, f"after gte_mb recall@{k}, {name} possible"), []).append(len(g & set(o[:k])) / len(g))
            assert tops[100] == old[str(q)]["merged"][f"BM25+dense+SNN|0|{seed}"][:20], (seed, q)
            same += 1
            changed += set(tops[100]) != set(tops[50])
        del m
        print(f"seed {seed} done", flush=True)
    A = {k: np.reshape(v, (3, len(qs))) for k, v in V.items()}
    out = {"n_q": len(qs), "lists equal to the saved ones": same, "lists whose top 20 changes": changed, "missing scores": {str(n): len(v) for n, v in missing.items()}, "measures": {}}
    for m in dict.fromkeys(k for _, k in A):
        a, b = A[100, m], A[50, m]
        out["measures"][m] = {"100": float(a.mean()), "50": float(b.mean()), "by seed 100": a.mean(1).tolist(), "by seed 50": b.mean(1).tolist(), **paired(b.mean(0), a.mean(0))}
    X = out["measures"]
    lo, hi = X["after gte_mb recall@2, lowest possible"]["50"], X["after gte_mb recall@2, highest possible"]["100"]
    out["worse"] = [n for n, bad in (("recall@2 after gte_mb", lo < hi - 1e-12), *((k, X[k]["50"] < X[k]["100"] - 1e-12) for k in ("merged recall@2", "merged recall@20"))) if bad]
    save_json(f"{RES}/limit_listlength.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    require_hashseed()
    {"links": links, "limit": limit}[sys.argv[1]]()
