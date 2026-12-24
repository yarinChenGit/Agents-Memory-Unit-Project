"""
Fair LIMIT test: the same clues, with and without neurons. Rule: docs/LIMIT_FAIR_TEST.md (final before
this code). Only the 200 TUNING queries of full LIMIT; no reranker, nothing scored live.

    PYTHONHASHSEED=1 python -m hybrid_memory.limit_fair check invented   # tests on invented data only
    PYTHONHASHSEED=1 python -m hybrid_memory.limit_fair check            # + every pre-run check, s per seed
                                                                         #   -> results/limit_fair/check.json (no recall)
    PYTHONHASHSEED=1 python -m hybrid_memory.limit_fair run              # once -> results/limit_fair/result.json

PlainSearch uses no SNN class: only entities(), the clue extractor, is imported. The SNN is built in
`check` alone, for its lists, for s and for the swap test. `run` starts only if every check passed with
this same code and rule file; it uses the SNN lists that `check` built and found equal to the saved ones.

Small readings, written before any result:
 - "no cut" keeps every chunk with a score above 0, at most 100 (a chunk without any clue is not returned).
 - "names only" for a question without a known name returns nothing.
 - "same first two chunks" is counted as a set, and also in the same order.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from array import array

import numpy as np
from scipy import sparse

from .fusion import rrf
from .night_exp import limit, sha
from .rr_choice import _load_sl, _paired_p
from .snn_memory import entities

RES, RULE, OLD = "results/limit_fair", "docs/LIMIT_FAIR_TEST.md", "results/night/exp1.json"
SEEDS, B, N_LIST, CUT, GAIN = (1, 2, 3), 5000, 100, 0.3, 0.01
SYSTEMS = ("P", "P with s/3", "P with 3s", "P without the cut", "P names only")


# ------------------------------------------------------------------ the plain search
class PlainSearch:
    """score = 0.01 * weighted name match + an embedding part given from outside"""

    def __init__(self, texts):
        self.vocab, r, c, v = {}, array("i"), array("i"), array("d")
        for d, t in enumerate(texts):
            for name, w in entities(t).items():                 # phrase 1.0, its single words 0.5
                r.append(self.vocab.setdefault(name, len(self.vocab))); c.append(d); v.append(w)
        self.N = len(texts)
        self.W = sparse.csr_matrix((np.array(v), (np.array(r), np.array(c))), shape=(len(self.vocab), self.N))
        df = np.diff(self.W.indptr)
        self.rarity = np.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def names(self, question):
        """(name part of every chunk, how many names of the question are known)"""
        e = {k: w for k, w in entities(question).items() if k in self.vocab}
        x = np.zeros(self.N)
        if e:
            i = np.array([self.vocab[k] for k in e])
            a = np.array(list(e.values())) * self.rarity[i]
            for row, w in zip(i, a / a.sum()):
                s = slice(self.W.indptr[row], self.W.indptr[row + 1])
                x[self.W.indices[s]] += self.W.data[s] * w
        return x, len(e)


def ranked(x, cut=CUT, n=N_LIST):
    """chunks with score / best > cut, best first, equal scores: smaller chunk number"""
    best = x.max()
    if best <= 0:
        return []
    c = np.flatnonzero(x / best > cut)
    return c[np.lexsort((c, -x[c]))][:n].tolist()


def centred(X, mu):
    E = np.asarray(X, dtype=np.float64) - mu
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def cosines(X, Q, step=5000):
    """(cosine of centred embeddings, questions x chunks; the mean)"""
    mu = np.zeros(X.shape[1])
    for a in range(0, len(X), step):
        mu += np.asarray(X[a:a + step], dtype=np.float64).sum(0)
    mu /= len(X)
    q = centred(Q, mu)
    return np.hstack([q @ centred(X[a:a + step], mu).T for a in range(0, len(X), step)]), mu


def slope(c, p):
    """least squares through zero of p on max(0, c)"""
    c = np.maximum(c, 0)
    return float((c * p).sum() / (c * c).sum())


def merged(bm, de, third):
    return [c for c, _ in rrf([bm, de, third], weights=[1.0, 1.0, 2.0])]


# ------------------------------------------------------------------ the decision
def interval(d):
    r = np.random.default_rng(1)
    return np.quantile([d[r.integers(0, len(d), len(d))].mean() for _ in range(B)], [.025, .975]).tolist()


def decide(lo, hi, p):
    if hi < .02:
        row = "The neurons are not needed for the LIMIT gain, within 2 points."
        extra = "a real but very small gain" if lo > 0 else "the plain version is better" if hi < 0 else None
    elif lo > 0 and p < .05:
        row, extra = "The neuron version does better than this plain version", None
    else:
        row, extra = "unclear", None
    return row, extra


def compare(a, b):
    d = a - b
    lo, hi = interval(d)
    p = _paired_p(a, b)
    return {"difference": float(d.mean()), "ci": [lo, hi], "p": p, "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()), "row": decide(lo, hi, p)}


# ------------------------------------------------------------------ tests on invented data
def invented():
    from .snn_memory import FeatureSNNMemory
    T = ["Ann likes River Otters.", "Bob likes Otters.", "Cid likes tea.", "Dan likes River Boats and Otters."]
    p = PlainSearch(T)
    x, k = p.names("Who likes River Otters or Blue Whales?")
    r = lambda df: np.log(1 + (4 - df + .5) / (df + .5))
    w = np.array([1 * r(1), .5 * r(2), .5 * r(3)]); w /= w.sum()               # river otters, river, otters; whales unknown
    assert k == 3 and np.allclose(x, [w[0] + .5 * w[1] + .5 * w[2], w[2], 0, .5 * w[1] + w[2]])
    assert p.names("who likes this?")[1] == 0 and ranked(np.zeros(4)) == []
    assert ranked(np.array([1., .3, .31, 1., .2])) == [0, 3, 2]                  # strict cut; equal: smaller number
    assert ranked(np.array([1., .3, .31, 1., 0]), cut=0) == [0, 3, 2, 1] and len(ranked(np.ones(300))) == 100
    assert np.isclose(slope(np.array([1., 2, -5]), np.array([3., 6, 9])), 3)
    assert decide(.001, .015, .01)[1] == "a real but very small gain" and decide(-.03, -.01, .01)[1] == "the plain version is better"
    assert decide(.01, .02, .01)[0].startswith("The neuron version") and decide(.01, .03, .05)[0] == "unclear" and decide(-.01, .02, .5)[0] == "unclear"
    assert decide(0, 0, 1)[0].startswith("The neurons are not needed") and compare(np.ones(9), np.ones(9))["ci"] == [0, 0]
    rng = np.random.default_rng(0)
    words = [f"{a} {b}" for a in ("Red", "Blue", "Old", "New") for b in ("Fox", "Lake", "Song", "Tree", "Wine")]
    T = [f"Person{i} likes " + ", ".join(rng.choice(words, 4, replace=False)) + "." for i in range(600)]
    X, Q = rng.normal(size=(600, 64)).astype(np.float32), rng.normal(size=(21, 64)).astype(np.float32)
    qs = [f"Who likes {x}?" for x in words] + ["who sings?"]
    m = FeatureSNNMemory(64, n_pop=2048, pop_k=128, gains={"entity": .01, "concept": 0}, theta=.3, ent_norm_power=0, group_norm=False, seed=1)
    m.add(np.arange(600), T, X); m._compile()
    p, (C, mu) = PlainSearch(T), cosines(X, Q, step=70)
    bad = seed_checks(m, p, qs, Q, X, mu, [p.names(q)[0] for q in qs])
    assert bad["names: largest relative difference"] < 1e-9 and bad["swap test: lists that differ"] == 0 and bad["centring: largest difference"] < 1e-9, bad
    assert np.allclose(C, m._norm(Q) @ m._norm(X).T)
    print("invented data: all tests passed", flush=True)


def seed_checks(m, plain, questions, Q, X, mu, names, keep=None):
    """the checks that need the SNN. keep: a dict that receives lists and embedding inputs"""
    rel, differ, detail, lists, pop, ties = 0.0, 0, [], [], [], 0
    for i, text in enumerate(questions):
        act = m.encode_query(text, Q[i])
        a, b = m.input_current(act, ("entity",)), GAIN * names[i]
        assert len(a) == len(b)
        if ((a == 0) != (b == 0)).any():
            rel = np.inf
        on = a != 0
        if on.any():
            rel = max(rel, float((np.abs(a[on] - b[on]) / np.abs(a[on])).max()))
        e = m.input_current(act, ("population",))
        r = m.retrieve(text, Q[i], top_k=N_LIST)
        l, mine = [c for c, _ in r], ranked(b + e)
        ties += len(r) > 2 and r[1][1] == r[2][1]
        if l != mine:
            differ += 1
            j = next((k for k, (u, v) in enumerate(zip(l, mine)) if u != v), min(len(l), len(mine)))
            detail.append({"question": i, "lengths": [len(l), len(mine)], "first difference at": j + 1,
                           "scores": [float((b + e)[z[j]]) if j < len(z) else None for z in (l, mine)]})
        lists.append(l); pop.append(e)
    cen = max(float(np.abs(m._norm(X[a:a + 5000]) - centred(X[a:a + 5000], mu)).max()) for a in range(0, len(X), 5000))
    cen = max(cen, float(np.abs(m._norm(Q) - centred(Q, mu)).max()))
    if keep is not None:
        keep["lists"], keep["pop"] = lists, pop
    return {"names: largest relative difference": rel, "swap test: lists that differ": differ, "swap test: details": detail[:10],
            "centring: largest difference": cen, "SNN ties at place 2 (queries)": int(ties)}


def write(f, x):
    os.makedirs(RES, exist_ok=True)
    s = json.dumps(x)
    with open(f, "x") as h:                                   # never overwrites
        h.write(s)
    print("wrote", f, flush=True)


def prints():
    assert os.environ.get("PYTHONHASHSEED") == "1", "set PYTHONHASHSEED=1 before Python starts"
    return {"rule": sha(RULE), "code": sha(__file__), "exp1.json": sha(OLD), "limit.json": sha("tuning/limit.json")}


def check():
    from .hybrid_benchmark import snn_kwargs
    from .retrievers import bm25_for, dense_for, snn_for
    f, t0, H = f"{RES}/check.json", time.time(), prints()
    assert not os.path.exists(f), f"{f} exists"
    t = json.load(open("tuning/limit.json"))["limit"]
    assert t["gains"]["entity"] == GAIN and t["gains"]["concept"] == 0 and t["gains"]["population"] == 1 and t["theta"] == CUT
    assert t["group_norm"] is False and t["ent_norm_power"] == 0 and list(t["rrf_weights"].values()) == [1, 1, 2]
    ds = limit()
    s = ds.settings["limit"][0]
    qs = sorted(s.q_index)
    text, Q = [ds.qs[q]["question"] for q in qs], ds.Q[qs]
    old, saved = json.load(open(OLD))["per_question"], _load_sl()["limit", "limit"]
    assert sorted(map(int, old)) == qs == sorted(saved)
    out, L = {"sha256": H, "seeds": {}}, {}
    bm, de = bm25_for(ds, s, t["bm25_k1"], t["bm25_b"]), dense_for(ds, s)
    for i, q in enumerate(qs):
        L[q] = {"bm25": [c for c, _ in bm.search(text[i], N_LIST)], "dense": [c for c, _ in de.search(Q[i], N_LIST)], "SNN": {}}
    out["BM25 and dense lists that differ from the saved"] = sum(L[q][k] != old[str(q)][k] for q in qs for k in ("bm25", "dense"))
    del bm, de; gc.collect()
    plain = PlainSearch(ds.texts)
    nk = [plain.names(x) for x in text]
    names = [x for x, _ in nk]
    C, mu = cosines(ds.X, Q)
    pick = np.sort(np.random.default_rng(20261224).choice(len(ds.X), 2000, replace=False))
    print(f"plain search ready [{time.time() - t0:.0f}s]", flush=True)
    for seed in SEEDS:
        gc.collect()
        m, k = snn_for(ds, s, seed=seed, **snn_kwargs(t)), {}
        r = seed_checks(m, plain, text, Q, ds.X, mu, names, k)
        del m
        r["s"] = slope(C[:, pick], np.array([e[pick] for e in k["pop"]]))
        n = f"BM25+dense+SNN|0|{seed}"
        for i, q in enumerate(qs):
            L[q]["SNN"][str(seed)] = k["lists"][i]
        M = {q: merged(L[q]["bm25"], L[q]["dense"], L[q]["SNN"][str(seed)]) for q in qs}
        r["SNN lists that differ from exp1.json"] = sum(L[q]["SNN"][str(seed)] != old[str(q)]["third"][n] for q in qs)
        r["merged lists (top 20) that differ from exp1.json"] = sum(M[q][:20] != old[str(q)]["merged"][n] for q in qs)
        if seed == 1:
            r["today's saved top 2 that differ"] = sum(M[q][:2] != saved[q]["fused"][:2] for q in qs)
        out["seeds"][str(seed)] = r
        print("seed", seed, json.dumps(r), f"[{time.time() - t0:.0f}s]", flush=True)
    R = list(out["seeds"].values())
    out["passed"] = bool(out["BM25 and dense lists that differ from the saved"] == 0 and all(
        r["names: largest relative difference"] < 1e-9 and r["swap test: lists that differ"] == 0 and r["centring: largest difference"] < 1e-9
        and r["SNN lists that differ from exp1.json"] == 0 and r["merged lists (top 20) that differ from exp1.json"] == 0 and r.get("today's saved top 2 that differ", 0) == 0 for r in R))
    out["seconds"], out["lists"] = round(time.time() - t0), {str(q): v for q, v in L.items()}
    write(f, out)
    print("BM25 and dense lists that differ:", out["BM25 and dense lists that differ from the saved"], "\nALL CHECKS PASSED" if out["passed"] else "\nA CHECK FAILED: STOP")


def run():
    f, t0, H = f"{RES}/result.json", time.time(), prints()
    assert not os.path.exists(f), f"{f} exists"
    ck = json.load(open(f"{RES}/check.json"))
    assert ck["passed"] and ck["sha256"] == H, "checks not passed with this code and rule"
    ds = limit()
    s = ds.settings["limit"][0]
    qs, L, old = sorted(s.q_index), ck["lists"], json.load(open(OLD))["per_question"]
    plain, (C, _) = PlainSearch(ds.texts), cosines(ds.X, ds.Q[sorted(s.q_index)])
    rows, rec = {}, {}
    ties = {x: 0 for x in SYSTEMS}
    for i, q in enumerate(qs):
        g, l = s.gold[q], L[str(q)]
        nm, known = plain.names(ds.qs[q]["question"])
        row = rows[str(q)] = {"gold": sorted(g), "known names": known, "bm25": l["bm25"], "dense": l["dense"], "alone": {}, "merged": {}, "recall alone": {}, "recall merged": {}, "P scores": {}}
        for seed in SEEDS:
            sv, cos = ck["seeds"][str(seed)]["s"], np.maximum(C[i], 0)
            X = {"P": (GAIN * nm + sv * cos, CUT), "P with s/3": (GAIN * nm + sv / 3 * cos, CUT), "P with 3s": (GAIN * nm + 3 * sv * cos, CUT),
                 "P without the cut": (GAIN * nm + sv * cos, 0.0), "P names only": (GAIN * nm, CUT)}
            A = {"S": l["SNN"][str(seed)], **{k: ranked(*v) for k, v in X.items()}}
            row["P scores"][str(seed)] = X["P"][0][A["P"]].tolist()
            for k, a in A.items():
                n, mg = f"{k}|{seed}", merged(l["bm25"], l["dense"], a)
                row["alone"][n], row["merged"][n] = a, mg[:20]
                row["recall alone"][n], row["recall merged"][n] = len(g & set(a[:2])) / len(g), len(g & set(mg[:2])) / len(g)
                if k in X:
                    ties[k] += int(len(a) > 2 and X[k][0][a[1]] == X[k][0][a[2]])
    val = lambda what, k: np.mean([[rows[str(q)][what][f"{k}|{sd}"] for q in qs] for sd in SEEDS], 0)
    V = {w: {k: val("recall " + w, k) for k in ("S", *SYSTEMS)} for w in ("merged", "alone")}
    one = compare(V["merged"]["S"], V["merged"]["P"])
    each = lambda h: [int(sum(h(rows[str(q)], sd) for q in qs)) for sd in SEEDS]
    size = lambda k: [np.quantile([len(rows[str(q)]["alone"][f"{k}|{sd}"]) for q in qs], [0, .25, .5, .75, 1]).tolist() for sd in SEEDS]
    rec2 = lambda k: float(np.mean([len(s.gold[q] & set(L[str(q)][k][:2])) / 2 for q in qs]))
    out = {"data": "200 LIMIT tuning queries", "sha256": H, "measure": "recall@2", "s": {k: v["s"] for k, v in ck["seeds"].items()},
           "recall@2": {w: {k: float(v.mean()) for k, v in x.items()} for w, x in V.items()},
           "saved, last night": {k: float(np.mean([old[str(q)]["recall"][k + "|0|0"] for q in qs])) for k in ("BM25+dense", "BM25+dense+phrase", "phrase alone")},
           "BM25 alone": rec2("bm25"), "dense alone": rec2("dense"),
           "comparison 1 (merged, S - P), decides": one, "comparison 2 (alone, S - P), described": {k: v for k, v in compare(V["alone"]["S"], V["alone"]["P"]).items() if k != "row"},
           "S - P with another s, decides nothing": {k: compare(V["merged"]["S"], V["merged"][k]) for k in ("P with s/3", "P with 3s")},
           "per seed 1, 2, 3": {
               "queries where merged recall differs, S and P": each(lambda r, sd: r["recall merged"][f"S|{sd}"] != r["recall merged"][f"P|{sd}"]),
               "same first two chunks alone, as a set": each(lambda r, sd: set(r["alone"][f"S|{sd}"][:2]) == set(r["alone"][f"P|{sd}"][:2])),
               "same first two chunks alone, same order": each(lambda r, sd: r["alone"][f"S|{sd}"][:2] == r["alone"][f"P|{sd}"][:2]),
               "same whole list alone": each(lambda r, sd: r["alone"][f"S|{sd}"] == r["alone"][f"P|{sd}"]),
               "same whole list as a set": each(lambda r, sd: set(r["alone"][f"S|{sd}"]) == set(r["alone"][f"P|{sd}"])),
               "same first two chunks merged, as a set": each(lambda r, sd: set(r["merged"][f"S|{sd}"][:2]) == set(r["merged"][f"P|{sd}"][:2])),
               "list length, quantiles 0 25 50 75 100": {k: size(k) for k in ("S", *SYSTEMS)}},
           "questions without a known name": [q for q in qs if rows[str(q)]["known names"] == 0],
           "ties at place 2 (sum over 3 seeds)": ties, "SNN ties at place 2": [v["SNN ties at place 2 (queries)"] for v in ck["seeds"].values()],
           "seconds": round(time.time() - t0), "per_question": rows}
    write(f, out)
    print(json.dumps({k: v for k, v in out.items() if k != "per_question"}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        invented()
        if sys.argv[2:] != ["invented"]:
            check()
    elif sys.argv[1] == "run":
        run()
