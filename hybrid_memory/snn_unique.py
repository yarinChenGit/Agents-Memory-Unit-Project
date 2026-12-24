"""
Where does the SNN find right chunks that BM25 and dense both miss, and is it new information?
Descriptive study, LoCoMo TUNING questions only (conversations 0-2). Nothing is scored or tuned.
Report: docs/SNN_UNIQUE.md

    python -m hybrid_memory.snn_unique build pooled 1            # one SNN seed (repeat: pooled 1-6)
    python -m hybrid_memory.snn_unique build per_conversation 1 2 3 4 5 6 7 8 9 10
    python -m hybrid_memory.snn_unique study pooled              # -> results/snn_unique/<setting>.json, _gold.csv
    python -m hybrid_memory.snn_unique study per_conversation
    python -m hybrid_memory.snn_unique reach pooled              # -> reach_<setting>.json: upper bounds, feature groups
    python -m hybrid_memory.snn_unique reach per_conversation
    python -m hybrid_memory.snn_unique misses                    # -> results/snn_unique/misses.txt, to read by hand

Lists are rebuilt on the laptop. Input currents go to a temporary folder (they can be rebuilt).
Controls for "one more list": the same dense search again, centred dense (the embedding
the population code starts from, without neurons), and noisy copies of both whose
top-50 overlap with the clean list is set equal to the SNN's.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile

import numpy as np

from . import bench_data
from .bm25 import tokenize
from .fusion import rrf
from .hybrid_benchmark import snn_kwargs
from .link_test import turn_links
from .retrievers import bm25_for, dense_for, snn_for
from .rr_choice import _load_sl, _paired_p
from .snn_memory import entities

RES, TMP = "results/snn_unique", os.path.join(tempfile.gettempdir(), "snn_unique")
FAR, N = 9999, 50                      # FAR = not returned at all


def world(sname):
    ds = bench_data.load("locomo")
    S = [s for s in ds.settings[sname] if any(s.split[q] == "tune" for q in s.q_index)]
    qs = [q for s in S for q in s.q_index if s.split[q] == "tune"]
    assert len(qs) == 383 and all(ds.qs[q]["conv"] <= 2 for q in qs)
    gold = {q: s.gold[q] for s in S for q in s.q_index if s.split[q] == "tune"}
    return ds, S, qs, gold, json.load(open("tuning/locomo.json"))[sname], max(int(s.chunk_ids.max()) for s in S) + 1


def build(sname, seeds):
    ds, S, qs, _, t, M = world(sname)
    row = {q: i for i, q in enumerate(qs)}
    os.makedirs(TMP, exist_ok=True)
    for seed in seeds:
        I = np.zeros((len(qs), M)); P = np.zeros((len(qs), M), np.float32); G = {g: np.zeros((len(qs), M), np.float32) for g in ("entity", "concept")}
        for s in S:
            m = snn_for(ds, s, seed=seed, **snn_kwargs(t))
            for q in s.q_index:
                if q not in row:
                    continue
                act = m.encode_query(ds.qs[q]["question"], ds.Q[q])
                x = m.normalised_current(m.input_current(act))
                n = len(x)
                I[row[q], :n] = np.where(x > m.theta, x, 0.0)
                if s.q_index.index(q) % 40 == 0:                 # our order is the module's order
                    a = [c for c, _ in m.retrieve(ds.qs[q]["question"], ds.Q[q], top_k=N)]
                    assert a == [int(c) for c in np.lexsort((np.arange(n), -I[row[q], :n]))[:len(a)]]
                P[row[q], :n] = m.input_current(act, ("population",))
                for g in G:
                    if m.gains[g]:
                        G[g][row[q], :n] = m.input_current(act, (g,))
        np.savez(f"{TMP}/{sname}_{seed}.npz", I=I, population=P, **G)
        print(sname, "seed", seed, "saved", flush=True)


def ranks(X):
    """1-based ranks, ties to the smaller id; score <= 0 or masked (-inf) = FAR"""
    o = np.argsort(-X, axis=1, kind="stable")
    R = np.empty(X.shape, np.int32)
    np.put_along_axis(R, o, np.arange(1, X.shape[1] + 1)[None].repeat(len(X), 0), 1)
    return np.where(np.isfinite(X), R, FAR)


def lists(R, n=N):
    o = np.argsort(R, axis=1, kind="stable")[:, :n]
    return [[int(c) for c in a if R[i, c] < FAR] for i, a in enumerate(o)]


def load(sname, seeds):
    ds, S, qs, gold, t, M = world(sname)
    row = {q: i for i, q in enumerate(qs)}
    mask = np.full((len(qs), M), -np.inf)
    D, C, B = mask.copy(), mask.copy(), mask.copy()
    noise = {}                                     # (kind, seed) -> unit noise scores
    bm50 = [None] * len(qs)
    for s in S:
        bm, de, ids = bm25_for(ds, s, t["bm25_k1"], t["bm25_b"]), dense_for(ds, s), s.chunk_ids
        q_ = [q for q in s.q_index if q in row]
        r = np.array([row[q] for q in q_])
        X = ds.X[ids].astype(float); X /= np.linalg.norm(X, axis=1, keepdims=True)
        mu = ds.X[ids].astype(float).mean(0)
        Xc = ds.X[ids].astype(float) - mu; Xc /= np.linalg.norm(Xc, axis=1, keepdims=True)
        Q = ds.Q[q_].astype(float); Qc = Q - mu; Qc /= np.linalg.norm(Qc, axis=1, keepdims=True)
        D[np.ix_(r, ids)], C[np.ix_(r, ids)] = Q @ X.T, Qc @ Xc.T
        for k in range(1, 11):
            g = np.random.default_rng(1000 + k).normal(size=X.shape) / np.sqrt(X.shape[1])
            for kind, qq in (("dense", Q), ("centred", Qc)):
                noise.setdefault((kind, k), np.zeros((len(qs), M)))[np.ix_(r, ids)] = qq @ g.T * np.sqrt(X.shape[1])
        for q in q_:
            x = bm.scores(ds.qs[q]["question"])
            B[row[q], ids] = np.where(x > 0, x, -np.inf)
            bm50[row[q]] = [c for c, _ in bm.search(ds.qs[q]["question"], N)]
            assert [c for c, _ in de.search(ds.Q[q], N)] == [int(c) for c in np.lexsort((np.arange(M), -D[row[q]]))[:N]]
    RB = ranks(B)
    for i, l in enumerate(bm50):                   # ties at rank 50: keep what the system returns
        inn = np.zeros(M, bool); inn[l] = True
        RB[i][(RB[i] <= N) & ~inn] = N + 1
        RB[i][l] = np.arange(1, len(l) + 1)
    Z = {k: dict(np.load(f"{TMP}/{sname}_{k}.npz")) for k in seeds}
    I = {k: z["I"] for k, z in Z.items()}
    RS = {k: ranks(np.where(x > 0, x, -np.inf)) for k, x in I.items()}
    return dict(ds=ds, qs=qs, gold=gold, t=t, M=M, D=D, C=C, noise=noise, RB=RB, RD=ranks(D), RC=ranks(C), RS=RS, Z=Z)


def overlap(A, B_):
    return float(np.mean([len(set(a) & set(b)) / max(len(a), 1) for a, b in zip(A, B_)]))


def recalls(L, gold, qs, ks=(20,)):
    return np.array([[len(gold[q] & set(l[:k])) / len(gold[q]) for k in ks] for q, l in zip(qs, L)])


def noisy(w, kind, target, clean):
    """noise size so that the mean top-50 overlap with the clean list equals the SNN's"""
    X, lo, hi = (w["D"] if kind == "dense" else w["C"]), 0.0, 0.5
    for _ in range(12):
        mid = (lo + hi) / 2
        o = np.mean([overlap(lists(ranks(X + mid * w["noise"][kind, k])), clean) for k in (1, 2)])
        lo, hi = (mid, hi) if o > target else (lo, mid)
    return mid, {k: ranks(X + mid * w["noise"][kind, k]) for k in range(1, 11)}


def excess(R, pool_out, ref, w, width=10):
    """Is R's top 50 better than chance GIVEN the clean rank `ref`? For each gold chunk outside
    pool_out: found by R (0/1) against the share of right-by-rank neighbours (ref rank +- width, not gold,
    also outside) that R finds in the same question."""
    obs = exp = var = n = 0
    for i, q in enumerate(w["qs"]):
        free = pool_out[i] & (ref[i] < FAR)
        g = np.array(sorted(w["gold"][q]))
        isg = np.zeros(w["M"], bool); isg[g] = True
        for c in g[free[g]]:
            nb = np.flatnonzero(free & ~isg & (np.abs(ref[i] - ref[i, c]) <= width))
            if len(nb):
                p = float((R[i, nb] <= N).mean())
                obs += R[i, c] <= N; exp += p; var += p * (1 - p); n += 1
    return np.array([obs, exp, var, n], float)


def study(sname):
    seeds = sorted(int(f[len(sname) + 1:-4]) for f in os.listdir(TMP) if f.startswith(sname + "_"))
    w = load(sname, seeds)
    ds, qs, gold, t, RB, RD, RC, RS, M = (w[k] for k in ("ds", "qs", "gold", "t", "RB", "RD", "RC", "RS", "M"))
    ids3, wt = [k for k in seeds if k <= 3], t["rrf_weights"]
    ws, nq, T = wt["snn"], len(qs), ds.texts
    LB, LD, LC = lists(RB), lists(RD), lists(RC)
    LS = {k: lists(r) for k, r in RS.items()}
    fuse = lambda *lw: [[c for c, _ in rrf([l[i] for l, _ in lw], weights=[x for _, x in lw])] for i in range(nq)]
    F2 = fuse((LB, 1), (LD, 1))
    F3 = {k: fuse((LB, 1), (LD, 1), (LS[k], ws)) for k in seeds}
    saved = _load_sl()[("locomo", sname)]
    out = {"questions": nq, "gold chunks": sum(map(len, gold.values())), "seeds": seeds,
           "seed-1 merged lists equal to shortlists.json (top 20)": sum(F3[1][i][:20] == saved[q]["fused"][:20] for i, q in enumerate(qs)),
           "SNN list shorter than 50, questions": int(np.mean([sum(len(l) < N for l in LS[k]) for k in ids3]))}

    # 1 recall -------------------------------------------------------------
    ks = (20, 50, 100)
    r100 = lambda R: recalls(lists(R, 100), gold, qs, ks).mean(0).round(4).tolist()
    mean3 = lambda f: np.mean([f(k) for k in ids3], axis=0).round(4).tolist()
    rec = {"BM25": r100(RB), "dense": r100(RD), "centred dense": r100(RC), "SNN": mean3(lambda k: r100(RS[k]))}
    u2, u3, siz = {}, {}, {}
    for k in ks:
        a, b, z2, z3 = [], [], [], []
        for sd in ids3:
            lb, ld, ls = lists(RB, 400), lists(RD, 400), lists(RS[sd], k)
            for i, q in enumerate(qs):
                three = set(lb[i][:k]) | set(ld[i][:k]) | set(ls[i])
                two = set(lb[i][:k]) | set(ld[i][:k]); z2.append(len(two)); a0 = set(two)
                for x in range(k, 400):                          # go deeper in both until the size is equal
                    for l in (ld, lb):
                        if len(a0) < len(three) and x < len(l[i]):
                            a0.add(l[i][x])
                g = gold[q]
                a.append([len(g & two) / len(g), len(g & a0) / len(g)]); b.append(len(g & three) / len(g)); z3.append(len(three))
        a = np.mean(a, 0)
        u2[k] = {"two lists": round(a[0], 4), "size": round(np.mean(z2), 1), "two lists, deeper, equal size": round(a[1], 4),
                 "three lists": round(np.mean(b), 4), "size3": round(np.mean(z3), 1)}
    rec["union"] = u2
    rec["merged BM25+dense"] = recalls(F2, gold, qs, ks).mean(0).round(4).tolist()
    rec["merged three"] = mean3(lambda k: recalls(F3[k], gold, qs, ks).mean(0))
    out["1 recall@20/50/100"] = rec

    # controls: other third lists -------------------------------------------
    ov = {"SNN with dense": np.mean([overlap(LS[k], LD) for k in ids3]), "SNN with centred": np.mean([overlap(LS[k], LC) for k in ids3]),
          "centred with dense": overlap(LC, LD), "SNN seed with seed": np.mean([overlap(LS[a], LS[b]) for a in ids3 for b in ids3 if a < b])}
    sd_, RND = noisy(w, "dense", ov["SNN with dense"], LD)
    sc_, RNC = noisy(w, "centred", ov["SNN with centred"], LC)
    ov["noisy dense copy with copy"] = np.mean([overlap(lists(RND[a]), lists(RND[b])) for a, b in ((1, 2), (1, 3), (2, 3))])
    ov["noisy centred copy with copy"] = np.mean([overlap(lists(RNC[a]), lists(RNC[b])) for a, b in ((1, 2), (1, 3), (2, 3))])
    out["overlap of top 50"] = {k: round(float(v), 3) for k, v in ov.items()}
    out["noise size"] = {"dense": sd_, "centred": sc_}
    RM = ranks(np.where(w["D"] > -np.inf, np.mean([w["Z"][k]["I" if sname == "per_conversation" else "population"] / np.maximum(w["Z"][k]["I" if sname == "per_conversation" else "population"].max(1, keepdims=True), 1e-12) for k in seeds], 0), -np.inf))
    RP = {k: ranks(np.where(w["D"] > -np.inf, w["Z"][k]["population"], -np.inf)) for k in ids3}
    ref20 = np.mean([recalls(F3[k], gold, qs)[:, 0] for k in ids3], 0)
    base20 = recalls(F2, gold, qs)[:, 0]
    z = np.load("work/rr_cache_gte_mb.npz")
    keep = np.isin(z["q"], qs)
    gte = {(int(a), int(b)): float(s) for a, b, s in zip(z["q"][keep], z["c"][keep], z["s"][keep])}

    def final(i, L):                                    # reranked top 20; None if a score is missing
        q = qs[i]
        if any((q, c) not in gte for c in L[i][:20]):
            return None
        return sorted(L[i][:20], key=lambda c: (-gte[q, c], c))
    ref3 = [[final(i, F3[k]) for i in range(nq)] for k in ids3]

    def reranked(Ls):
        """gte_mb order of the top 20, only questions whose pairs are all cached, against the SNN merge on the same ones"""
        mt = lambda a, i: [a[0] in gold[qs[i]]] + [len(gold[qs[i]] & set(a[:k])) / len(gold[qs[i]]) for k in (5, 10)]
        A = [[final(i, L) for i in range(nq)] for L in Ls]
        ok = [i for i in range(nq) if all(a[i] for a in A)]
        f = lambda A: np.mean([[mt(a[i], i) for i in ok] for a in A], (0, 1)).round(4).tolist()
        return {"questions": len(ok), "pairs missing": sum((qs[i], c) not in gte for L in Ls for i in range(nq) for c in L[i][:20]), "hit@1 R@5 R@10": f(A), "SNN merge, same questions": f(ref3)}
    merges = {}

    def add(name, Ls):
        v = np.mean([recalls(L, gold, qs, (5, 10, 20)) for L in Ls], 0)
        d = v[:, 2] - ref20
        rng = np.random.default_rng(0)
        bt = d[rng.integers(0, nq, (5000, nq))].mean(1)
        merges[name] = {"R@5": round(v[:, 0].mean(), 4), "R@10": round(v[:, 1].mean(), 4), "R@20": round(v[:, 2].mean(), 4),
                        "minus SNN merge": round(d.mean(), 4), "ci": np.quantile(bt, [.025, .975]).round(4).tolist(), "p": round(_paired_p(v[:, 2], ref20), 4),
                        "minus BM25+dense": round((v[:, 2] - base20).mean(), 4), "p2": round(_paired_p(v[:, 2], base20), 4), "reranked": reranked(Ls)}
    add("BM25 + dense", [F2])
    for x in sorted({ws, .5, 1, 2}):
        add(f"+ SNN x{x}", [fuse((LB, 1), (LD, 1), (LS[k], x)) for k in ids3])
        add(f"+ population code only x{x}", [fuse((LB, 1), (LD, 1), (lists(RP[k]), x)) for k in ids3])
        add(f"+ dense again x{x}", [fuse((LB, 1), (LD, 1 + x))])
        add(f"+ BM25 again x{x}", [fuse((LB, 1 + x), (LD, 1))])
        add(f"+ noisy dense x{x}", [fuse((LB, 1), (LD, 1), (lists(RND[k]), x)) for k in (1, 2, 3)])
        add(f"+ centred dense x{x}", [fuse((LB, 1), (LD, 1), (LC, x))])
        add(f"+ noisy centred x{x}", [fuse((LB, 1), (LD, 1), (lists(RNC[k]), x)) for k in (1, 2, 3)])
        add(f"+ SNN averaged over {len(seeds)} seeds x{x}", [fuse((LB, 1), (LD, 1), (lists(RM), x))])
    for d in (2, 3):
        add(f"dense x{d} + SNN x{ws}", [fuse((LB, 1), (LD, d), (LS[k], ws)) for k in ids3])
        add(f"dense x{d} + SNN x1", [fuse((LB, 1), (LD, d), (LS[k], 1)) for k in ids3])
        add(f"dense x{d} + centred x1", [fuse((LB, 1), (LD, d), (LC, 1))])
        add(f"dense x{d} + noisy dense x1", [fuse((LB, 1), (LD, d), (lists(RND[k]), 1)) for k in (1, 2, 3)])
    add("lists of 100, BM25 + dense", [fuse((lists(RB, 100), 1), (lists(RD, 100), 1))])
    add("BM25 + centred instead of dense", [fuse((LB, 1), (LC, 1))])
    add("BM25 + centred x2, no dense", [fuse((LB, 1), (LC, 2))])
    out["third list: recall of the merged list"] = merges

    # 2 unique gold ----------------------------------------------------------
    pairs = [(i, q, c) for i, q in enumerate(qs) for c in sorted(gold[q])]
    I_, C_ = np.array([p[0] for p in pairs]), np.array([p[2] for p in pairs])
    rb, rd, rc, rm = RB[I_, C_], RD[I_, C_], RC[I_, C_], RM[I_, C_]
    miss = (rb > N) & (rd > N)
    un = {}
    A2 = [final(i, F2) for i in range(nq)]
    lost = {}
    for sd in ids3:
        rs = RS[sd][I_, C_]
        A3 = [final(i, F3[sd]) for i in range(nq)]
        pos = np.array([F3[sd][i].index(c) + 1 if c in F3[sd][i] else FAR for i, _, c in pairs])
        pos2 = np.array([F2[i].index(c) + 1 if c in F2[i] else FAR for i, _, c in pairs])
        fin = np.array([FAR if A3[i] is None or c not in A3[i] else A3[i].index(c) + 1 for i, _, c in pairs])
        fin2 = np.array([FAR if A2[i] is None or c not in A2[i] else A2[i].index(c) + 1 for i, _, c in pairs])
        r = {"gold missed by BM25 and dense top 50": int(miss.sum()), "questions": len(set(I_[miss])),
             "pairs without a gte_mb score (three lists / two lists)": [sum((q, c) not in gte for i, q in enumerate(qs) for c in L[i][:20]) for L in (F3[sd], F2)]}
        for k in (10, 20, 50):
            u = miss & (rs <= k)
            r[f"SNN top {k}"] = {"gold": int(u.sum()), "questions": len(set(I_[u])), "other at 51-200 (dense, BM25, either)":
                                 [int((u & (rd <= 200)).sum()), int((u & (rb <= 200)).sum()), int((u & ((rd <= 200) | (rb <= 200))).sum())],
                                 "in merged top 20": int((u & (pos <= 20)).sum()), "reranked 1-5": int((u & (fin <= 5)).sum()), "reranked 1": int((u & (fin == 1)).sum()),
                                 "question has no other gold in F2 top 20": sum(not (gold[qs[i]] & set(F2[i][:20])) for i in set(I_[u]))}
        un[sd] = r
        new, gone = (pos <= 20) & (pos2 > 20), (pos > 20) & (pos2 <= 20)
        half = lambda m: {"gold": int(m.sum()), "questions": len(set(I_[m])), "both had it in top 50": int((m & (rb <= N) & (rd <= N)).sum()),
                          "only dense": int((m & (rb > N) & (rd <= N)).sum()), "only BM25": int((m & (rb <= N) & (rd > N)).sum()), "neither": int((m & miss).sum()),
                          "median dense rank": float(np.median(rd[m])) if m.any() else None}
        lost[sd] = {"new with the SNN": {**half(new), "SNN rank <= dense rank": int((new & (rs <= rd)).sum()), "centred rank < dense rank": int((new & (rc < rd)).sum()),
                                         "reranked 1-5": int((new & (fin <= 5)).sum()), "reranked 1": int((new & (fin == 1)).sum())},
                    "lost with the SNN": {**half(gone), "reranked 1-5 without the SNN": int((gone & (fin2 <= 5)).sum()), "reranked 1 without": int((gone & (fin2 == 1)).sum())}}
        ok = [i for i in range(nq) if A2[i] and A3[i]]
        m_ = lambda A: [round(float(np.mean([A[i][0] in gold[qs[i]] for i in ok])), 4)] + [round(float(np.mean([len(gold[qs[i]] & set(A[i][:k])) / len(gold[qs[i]]) for i in ok])), 4) for k in (5, 10)]
        lost[sd]["after reranking, hit@1 R@5 R@10"] = {"n": len(ok), "BM25+dense": m_(A2), "three": m_(A3)}
    out["2 unique gold"], out["3 merged top 20: new and lost"] = un, lost

    # 5 noise or information ----------------------------------------------------
    cnt = np.sum([RS[k][I_, C_] <= N for k in seeds], 0)
    cn = np.sum([RND[k][I_, C_] <= N for k in range(1, len(seeds) + 1)], 0)
    cc = np.sum([RNC[k][I_, C_] <= N for k in range(1, len(seeds) + 1)], 0)
    hist = lambda c: {"per copy": round(float(c[miss].sum() / len(seeds)), 1), "any copy": int((c[miss] > 0).sum()), "at least half": int((c[miss] >= len(seeds) / 2).sum()), "all": int((c[miss] == len(seeds)).sum())}
    both = lambda R, pool: (lambda e: {"found": round(e[0], 1), "expected from clean rank": round(e[1], 1), "sd": round(float(np.sqrt(e[2])), 1), "gold chunks": e[3]})(np.mean([excess(x, pool, ref, w) for x in R], 0))
    outp = (RB > N) & (RD > N)
    e5 = {"missed gold found in top 50, by copies": {"SNN": hist(cnt), "noisy dense": hist(cn), "noisy centred": hist(cc)},
          "missed gold in top 50": {"centred dense": int((miss & (rc <= N)).sum()), "SNN averaged": int((miss & (rm <= N)).sum()),
                                    "dense ranks 51-75 (as many as BM25 + dense take)": int(((rb > N) & (rd > N) & (rd <= 75)).sum()), "dense 51-100": int((miss & (rd <= 100)).sum())},
          "all non-gold+gold slots outside BM25 and dense top 50, per question": {"SNN": round(float(np.mean([((RS[k] <= N) & outp).sum(1).mean() for k in ids3])), 1),
                                    "noisy dense": round(float(np.mean([((RND[k] <= N) & outp).sum(1).mean() for k in (1, 2, 3)])), 1), "centred": round(float(((RC <= N) & outp).sum(1).mean()), 1),
                                    "noisy centred": round(float(np.mean([((RNC[k] <= N) & outp).sum(1).mean() for k in (1, 2, 3)])), 1)}}
    s5 = [RS[k] for k in ids3]
    ref = RD
    e5["given the dense rank"] = {"SNN": both(s5, outp), "centred": both([RC], outp), "noisy dense": both([RND[k] for k in (1, 2, 3)], outp), "SNN averaged": both([RM], outp)}
    ref = RC
    e5["given the CENTRED rank, outside BM25 and dense"] = {"SNN": both(s5, outp), "population only": both(list(RP.values()), outp), "noisy centred": both([RNC[k] for k in (1, 2, 3)], outp)}
    e5["given the CENTRED rank, outside BM25, dense and centred"] = {"SNN": both(s5, outp & (RC > N)), "population only": both(list(RP.values()), outp & (RC > N)),
                                                                   "noisy centred": both([RNC[k] for k in (1, 2, 3)], outp & (RC > N))}
    out["5 noise or information"] = e5

    # 4 what they share -----------------------------------------------------------
    links, spk = turn_links(ds.chunks), {c: {x["text"].split(":")[0].lower() for x in ds.chunks if x["conv"] == c} for c in range(3)}
    frac = np.mean([RS[k][I_, C_] <= N for k in ids3], 0)
    top2 = [set(LB[i][:20]) | set(LD[i][:20]) for i in range(nq)]
    rows = []
    for j, (i, q, c) in enumerate(pairs):
        qt, ct = ds.qs[q]["question"], T[c]
        a, b = set(tokenize(qt, stem=True)), set(tokenize(ct, stem=True))
        sp = spk[ds.qs[q]["conv"]]
        r = dict(q=q, c=c, conv=ds.qs[q]["conv"], category=ds.qs[q]["category"], n_gold=len(gold[q]), bm25=int(rb[j]), dense=int(rd[j]), centred=int(rc[j]), snn_mean=int(rm[j]),
                 snn1=int(RS[1][i, c]), snn2=int(RS[2][i, c]), snn3=int(RS[3][i, c]), seeds_in_top50=int(cnt[j]), missed_by_both=int(miss[j]),
                 cos=round(float(w["D"][i, c]), 4), chunk_words=len(ct.split()), q_words=len(qt.split()), shared_words=len((a & b) - sp), when=int(qt.lower().startswith("when")),
                 q_other_name=int(any(e not in sp and not e[0].isdigit() and not set(e.replace("'s", "").split()) & sp for e in entities(qt))), chunk_number=int(any(ch.isdigit() for ch in ct)),
                 photo=int("[shares a photo" in ct), speaker_in_q=int(ct.split(":")[0].lower() in qt.lower()), neighbour_top20=int(any(x in top2[i] for x in links[c])), other_gold_top20=int(bool((gold[q] - {c}) & top2[i])),
                 question=qt, chunk=ct)
        for g in ("entity", "concept", "population"):
            v = np.mean([w["Z"][k][g][i, c] / max(w["Z"][k]["I"][i].max(), 1e-12) for k in ids3])
            r["I_" + g] = round(float(np.mean([w["Z"][k][g][i, c] for k in ids3])), 4)
        rows.append(r)
    os.makedirs(RES, exist_ok=True)
    with open(f"{RES}/{sname}_gold.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, rows[0]); wr.writeheader(); wr.writerows(rows)
    A = {k: np.array([r[k] for r in rows], float) for k in rows[0] if k not in ("question", "chunk")}
    groups = {"all gold": np.ones(len(rows)), "only BM25": (rb <= N) & (rd > N), "only dense": (rb > N) & (rd <= N), "missed by both": miss,
              "SNN only (share of 3 seeds)": miss * frac, "missed by all three": miss * (1 - frac)}
    tab = {}
    for g, u in groups.items():
        u = np.asarray(u, float)
        av = lambda x: round(float((x * u).sum() / max(u.sum(), 1e-9)), 3)
        tab[g] = {"n": round(float(u.sum()), 1), **{f"category {c}": av(A["category"] == c) for c in (1, 2, 3, 4)}, **{k: av(A[k]) for k in ("when", "q_other_name", "chunk_number", "photo", "speaker_in_q", "neighbour_top20", "other_gold_top20", "cos")},
                  "no shared word": av(A["shared_words"] == 0), "shared words": av(A["shared_words"]), "chunk words": av(A["chunk_words"]), "short chunk (<=12 words)": av(A["chunk_words"] <= 12), "question words": av(A["q_words"]),
                  "dense rank 51-100": av((rd > 50) & (rd <= 100)), "dense rank 101-200": av((rd > 100) & (rd <= 200)), "I_entity": av(A["I_entity"]), "I_concept": av(A["I_concept"]), "I_population": av(A["I_population"])}
    out["4 what they share"] = tab
    if sname == "pooled":                               # which group is needed?
        res = {}
        for k in ids3:
            z_, gn = w["Z"][k], t["gains"]
            u = miss & (RS[k][I_, C_] <= N)
            for name, gs in (("without entity", ("concept", "population")), ("without concept", ("entity", "population")), ("population only", ("population",)), ("entity + concept only", ("entity", "concept"))):
                x = sum(z_[g].astype(float) for g in gs)
                R = ranks(np.where(x > 0, x, -np.inf))
                hit = R[I_, C_] <= N
                res.setdefault(name, []).append([int((u & hit).sum()), int(u.sum()), int((miss & hit).sum())])
        out["4 groups: SNN-only gold still found, of, found in total"] = res
    allmiss = [i for i, q in enumerate(qs) if not any(RB[i, c] <= N or RD[i, c] <= N or RS[1][i, c] <= N for c in gold[q])]
    out["6 questions with no gold in any top 50 (seed 1)"] = [qs[i] for i in allmiss]
    json.dump(out, open(f"{RES}/{sname}.json", "w"), indent=1, default=float)
    show = lambda x, ind=0: [print(" " * ind + str(k), end=": ") or (print() or show(v, ind + 2) if isinstance(v, dict) and any(isinstance(y, dict) for y in v.values()) else print(json.dumps(v, default=float))) for k, v in x.items()]
    show(out)


MONTH = "january february march april may june july august september october november december".split()


def reach(sname):
    """Upper bounds only: how many gold chunks missing from today's merged top 20 carry each cue.
    No new ranking is merged or scored here. Also: the SNN's feature groups one by one."""
    import re
    from .context_text import ContextText
    w = load(sname, [1, 2, 3])
    ds, qs, gold, RB, RD, RC, RS = (w[k] for k in ("ds", "qs", "gold", "RB", "RD", "RC", "RS"))
    ws = w["t"]["rrf_weights"]["snn"]
    ctx = ContextText(ds.chunks)
    ses = [(c["conv"], c["dia_id"].split(":")[0]) for c in ds.chunks]
    who = [c["text"].split(":")[0].lower() for c in ds.chunks]
    LB, LD, LS = lists(RB), lists(RD), lists(RS[1])
    out, miss = {}, []
    one_list = {"BM25": 0, "dense": 0, "SNN": 0}
    for i, q in enumerate(qs):
        F = [c for c, _ in rrf([LB[i], LD[i], LS[i]], weights=[1, 1, ws])][:20]
        for c in F:
            a = [n for n, L in (("BM25", LB), ("dense", LD), ("SNN", LS)) if c in L[i]]
            if len(a) == 1:
                one_list[a[0]] += 1
        miss += [(i, q, c, F) for c in sorted(gold[q] - set(F))]
    none = {i for i, q, c, F in miss if not gold[q] & set(F)}
    out["merged top-20 places taken by chunks from only one list"] = one_list

    def dates(text):
        d = set()
        for a, m, y in re.findall(r"(\d{1,2}) (\w+),? (\d{4})", text):
            if m.lower() in MONTH:
                d.add((int(a), m.lower(), y))
        return d

    def count(f):
        m = [x for x in miss if f(*x)]
        return {"gold": len(m), "questions": len({x[0] for x in m}), "of them with no gold at all in the top 20": len({x[0] for x in m} & none)}
    near = lambda i, q, c, F, a, b: any(0 <= c + d < len(ses) and ses[c + d] == ses[c] and c + d in F for d in range(a, b + 1) if d)
    named = lambda q: {x for x in {v for c_, v in zip(ds.chunks, who) if c_["conv"] == ds.qs[q]["conv"]} if x in ds.qs[q]["question"].lower()}
    out["missing gold"] = count(lambda *a: True)
    out["one of the 3 turns before it is in the merged top 20"] = count(lambda i, q, c, F: near(i, q, c, F, -3, -1))
    out["the turn before it is"] = count(lambda i, q, c, F: near(i, q, c, F, -1, -1))
    out["one of the 3 turns after it is"] = count(lambda i, q, c, F: near(i, q, c, F, 1, 3))
    out["question gives a full date = the chunk's session date"] = count(lambda i, q, c, F: bool(dates(ds.qs[q]["question"]) & dates(ctx.date[c])))
    out["all questions that give a full date"] = sum(bool(dates(ds.qs[q]["question"])) for q in qs)
    out["question names exactly one speaker, the chunk is by that speaker"] = count(lambda i, q, c, F: named(q) == {who[c]})
    out["... and dense rank among that speaker's chunks <= 20"] = count(lambda i, q, c, F: named(q) == {who[c]} and sum(who[x] == who[c] and RD[i, x] <= RD[i, c] for x in np.flatnonzero(RD[i] <= RD[i, c])) <= 20)
    single = [(q, c) for q in qs for c in gold[q] if len(named(q)) == 1]
    out["questions naming exactly one speaker"] = sum(len(named(q)) == 1 for q in qs)
    out["gold chunks by the named speaker, share"] = round(float(np.mean([named(q) == {who[c]} for q, c in single])), 3)
    free = (RB > N) & (RD > N)
    G = {"SNN": [RS[k] for k in (1, 2, 3)]}
    if sname == "pooled":
        for n, gs in (("entity", ["entity"]), ("concept", ["concept"]), ("entity + concept", ["entity", "concept"]), ("population", ["population"])):
            G[n] = [ranks(np.where((x := sum(w["Z"][k][g].astype(float) for g in gs)) > 0, x, -np.inf)) for k in (1, 2, 3)]
        # equal currents go to the smaller chunk id, and the tuning conversations have the smallest ids: break ties at random instead
        for n, gs in (("entity", ["entity"]), ("concept", ["concept"]), ("entity + concept", ["entity", "concept"])):
            G[n + ", random ties"] = [ranks(np.where((x := sum(w["Z"][k][g].astype(float) for g in gs)) > 0, x + 1e-9 * np.random.default_rng(k).random(x.shape), -np.inf)) for k in (1, 2, 3)]
    same = {}
    for n, R in G.items():
        e = np.mean([excess(x, free, RD, w) for x in R], 0)
        same[n] = {"recall@20/50 alone": np.mean([recalls(lists(x), gold, qs, (20, 50)).mean(0) for x in R], 0).round(4).tolist(),
                   "missed gold in its top 50": round(e[0], 1), "expected from the dense rank": round(e[1], 1), "sd": round(float(np.sqrt(e[2])), 1)}
        # the fair test: compare only with chunks by the same speaker names, so that a name alone does not count
        o = x_ = v = 0
        for y in R:
            for i, q in enumerate(qs):
                nm = named(q)
                ok = free[i] & (RD[i] < FAR) & np.array([a in nm for a in who[:w["M"]]])
                isg = np.zeros(w["M"], bool); isg[list(gold[q])] = True
                for c in gold[q]:
                    if ok[c]:
                        nb = np.flatnonzero(ok & ~isg)
                        nb = nb[np.argsort(np.abs(RD[i, nb] - RD[i, c]))[:20]]
                        p = float((y[i, nb] <= N).mean()); o += y[i, c] <= N; x_ += p; v += p * (1 - p)
        same[n]["among chunks by a named speaker: found, expected, sd"] = [round(float(o) / 3, 1), round(x_ / 3, 1), round(float(np.sqrt(v / 3)), 1)]
    out["groups"] = same
    json.dump(out, open(f"{RES}/reach_{sname}.json", "w"), indent=1, default=float)
    for k, v in out.items():
        print(k, json.dumps(v, default=float))


def misses():
    from .context_text import ContextText
    ds = bench_data.load("locomo")
    ctx = ContextText(ds.chunks)
    rows = {}
    for s in ("pooled", "per_conversation"):
        rows[s] = {}
        for r in csv.DictReader(open(f"{RES}/{s}_gold.csv", encoding="utf-8")):
            rows[s].setdefault(int(r["q"]), []).append(r)
    P = json.load(open(f"{RES}/pooled.json"))["6 questions with no gold in any top 50 (seed 1)"]
    V = json.load(open(f"{RES}/per_conversation.json"))["6 questions with no gold in any top 50 (seed 1)"]
    with open(f"{RES}/misses.txt", "w", encoding="utf-8") as f:
        for q in sorted(set(P) | set(V)):
            assert ds.qs[q]["conv"] <= 2
            print(f"\n## q{q} conv{ds.qs[q]['conv']} cat{ds.qs[q]['category']} missed in: {'pooled ' * (q in P)}{'per_conversation' * (q in V)}\nQ: {ds.qs[q]['question']}", file=f)
            for r in rows["pooled"][q]:
                c = int(r["c"]); v = [x for x in rows["per_conversation"][q] if x["c"] == r["c"]][0]
                print(f" [{ctx.date[c]}] pooled BM25 {r['bm25']} dense {r['dense']} SNN {r['snn1']} | per conv {v['bm25']} {v['dense']} {v['snn1']}", file=f)
                for x in (c - 2, c - 1, c, c + 1):
                    if x >= 0 and ds.chunks[x]["dia_id"].split(":")[0] == ds.chunks[c]["dia_id"].split(":")[0] and ds.chunks[x]["conv"] == ds.chunks[c]["conv"]:
                        print(f"   {'GOLD' if x == c else '    '} {ds.chunks[x]['text']}", file=f)
    print(len(P), "pooled,", len(V), "per conversation")


if __name__ == "__main__":
    a = sys.argv
    {"build": lambda: build(a[2], list(map(int, a[3:]))), "study": lambda: study(a[2]), "reach": lambda: reach(a[2]), "misses": misses}[a[1]]()
