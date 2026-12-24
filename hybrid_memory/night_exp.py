"""
Three small experiments: a new cue for the SNN, and the same cue for a plain search.
Rules: docs/NIGHT_EXPERIMENTS.md (fixed before this code). TUNING questions only. No reranker is
loaded and nothing is scored live; gte_mb numbers come from the existing cache.

    PYTHONHASHSEED=1 python -m hybrid_memory.night_exp check   # tests, no experiment result
    PYTHONHASHSEED=1 python -m hybrid_memory.night_exp exp1    # LIMIT: phrase search  -> results/night/exp1.json
    PYTHONHASHSEED=1 python -m hybrid_memory.night_exp exp2    # LoCoMo: memory trace  -> results/night/exp2.json
    PYTHONHASHSEED=1 python -m hybrid_memory.night_exp exp3    # LoCoMo: speaker gate  -> results/night/exp3.json

HOW THE RULES WERE READ where the document leaves room (written before any result):
Common
 a. S0's lists are today's lists, unchanged (ties to the smaller chunk id, as the modules do). Every
    single-search list built new here breaks equal scores by one fixed random order of the chunk ids.
 b. The merge is today's RRF for every system. Equal RRF scores keep today's rule (first appearance:
    BM25's list, dense's, the third), which does not depend on the chunk number. Ties at the cut are
    counted for the new lists (at their last place) and for all merged lists (at 20; at 2 on LIMIT).
 c. SNN systems: recall is averaged over seeds 1-3 per question first; one strength is chosen for all seeds.
    LIMIT uses seeds 1-3 in the same way.
 d. The bootstrap (5,000) resamples questions inside each half and repeats every system's choice of strength;
    all systems see the same resamples. LIMIT has no strength, so all 200 queries are resampled together.
    Sign-flip p: the project's rr_choice._paired_p unchanged (20,000 flips), on the values with the strength
    chosen on the other half.
 e. Holm in experiments 2 and 3: over the two settings, separately for S1 - S0 and for S1 - C1.
Experiment 1
 f. Phrase search: a document is the list of keys entities() returns (phrases and their single words). Each
    counts once, and document length = number of keys. entities()'s own weights 1.0 / 0.5 are not used, because
    BM25 has no such weights. No stop words are removed and nothing is stemmed beyond what entities() does.
 g. "The SNN adds more" and "phrase matching explains it" can both be true (an interval above 0 but below
    0.02). Then both are reported.
Experiment 2
 h. "Turns before" = the turns stored just before in the same session of the same conversation. The first
    turns of a session have fewer; nothing is rescaled for that.
 i. The summed weights are not normalised again: the rule gives the weights and says all else stays.
 j. Control: embeddings are centred on the memory's mean and set to length 1 (what the population code
    starts from), then summed with the same fading. The sum is not set to length 1 again, as in the SNN.
    Score = dot product with the centred question of length 1.
Experiment 3
 k. Speakers = the name before the first ":" of each chunk in that memory. A question names a speaker if
    the full name occurs as a whole word, in any case ("Caroline's" counts; "Mel" is not Melanie).
    The same name in two conversations of the pooled memory is one speaker.
 l. Similarities are scaled to 0-1 by the smallest and largest value over the whole memory, before the gate.
    Chunks whose gated score is 0 are not returned (an SNN neuron without input is silent too, BM25 as well).
 m. Questions the gate does not touch: SNN, BM25 and dense keep today's list; the control keeps centred dense.
 n. In the two "decides nothing" systems BM25's score is multiplied by 1 - g, dense is scaled and gated like
    the control, and one g is used for all lists of the system, chosen like the others. No Holm for them.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
from scipy import sparse

from . import bench_data
from .bm25 import BM25
from .bonus_test import halves
from .fusion import rrf
from .hybrid_benchmark import snn_kwargs
from .retrievers import bm25_for, dense_for, snn_for
from .rr_choice import _load_sl, _paired_p
from .snn_memory import FeatureSNNMemory, entities

RES, RULES, SEEDS, B = "results/night", "docs/NIGHT_EXPERIMENTS.md", (1, 2, 3), 5000
TRACE, GATE = (0.25, 0.5, 0.75), (0.25, 0.5, 1.0)
SETTINGS = ("pooled", "per_conversation")


# ------------------------------------------------------------------ data: tuning questions only
def _hide(qs, Q, keep):
    """questions that are not tuning questions are removed from memory before gold is looked up"""
    keep = set(keep)
    Q = Q.copy()
    Q[[i for i in range(len(qs)) if i not in keep]] = np.nan
    return [q if i in keep else None for i, q in enumerate(qs)], Q


def locomo():
    chunks, qs, X, Q = bench_data._load("work")
    qs, Q = _hide(qs, Q, [i for i, q in enumerate(qs) if q["conv"] < bench_data.TUNING_CONVS])
    key = {(c["conv"], c["dia_id"]): i for i, c in enumerate(chunks)}
    gold = {i: {key[q["conv"], d] for d in q["evidence"] if (q["conv"], d) in key} for i, q in enumerate(qs) if q}
    gold = {i: g for i, g in gold.items() if g}
    S = lambda name, ids, q_: bench_data.Setting(name, np.asarray(ids), q_, {q: gold[q] for q in q_}, {q: "tune" for q in q_})
    per = [S(f"conv{c + 1}", [i for i, x in enumerate(chunks) if x["conv"] == c], [q for q in gold if qs[q]["conv"] == c]) for c in range(3)]
    ds = bench_data.Dataset("locomo", "work", chunks, qs, X, Q,
                            {"per_conversation": per, "pooled": [S("pooled", np.arange(len(chunks)), sorted(gold))]}, (1, 5, 10), 30, 50)
    for sname in SETTINGS:
        used = [q for s in ds.settings[sname] for q in s.gold]
        assert len(used) == 383 and all(ds.qs[q]["conv"] in (0, 1, 2) for q in used)
        assert all(chunks[c]["conv"] == ds.qs[q]["conv"] for q in used for c in gold[q])
    assert all(q is None or q["conv"] in (0, 1, 2) for q in ds.qs)
    return ds


def limit():
    chunks, qs, X, Q = bench_data._load("work_limit")
    sp = json.load(open("work_limit/split.json"))
    tune = sorted(sp["tune"])
    assert len(set(tune)) == 200 and not set(tune) & (set(sp["report"]) | set(sp["learn_A"]) | set(sp["learn_B"]))
    qs, Q = _hide(qs, Q, tune)
    key = {c["dia_id"]: i for i, c in enumerate(chunks)}
    s = bench_data.Setting("all", np.arange(len(chunks)), tune, {q: {key[d] for d in qs[q]["evidence"]} for q in tune}, {q: "tune" for q in tune})
    assert sum(q is not None for q in qs) == 200 and all(s.gold.values())
    return bench_data.Dataset("limit", "work_limit", chunks, qs, X, Q, {"limit": [s]}, (2, 10, 100), 100, 100)


# ------------------------------------------------------------------ lists
def tie_order(M):
    return np.random.default_rng(20261224).permutation(M)


def top(x, n, floor, tie):
    """x: score per chunk id. Best n above `floor`; equal scores by the fixed random order.
    Returns (ids, is the last place tied with a chunk left out)."""
    c = np.flatnonzero(x > floor)
    if len(c) > n:
        c = c[x[c] >= np.partition(x[c], len(c) - n)[len(c) - n]]
    o = c[np.lexsort((tie[c], -x[c]))]
    return o[:n].tolist(), bool(len(o) > n)


def merge(lists, w, k):
    """today's RRF. Returns (merged ids, is place k tied with place k + 1)"""
    f = rrf(lists, weights=w)
    return [c for c, _ in f], bool(len(f) > k and f[k - 1][1] == f[k][1])


def snn_list(m, I, n, tie):
    """what retrieve() does with a raw current, but random ties"""
    return top(m.normalised_current(I), n, m.theta, tie)


# ------------------------------------------------------------------ the cues
def trace_matrix(chunks, ids, L, M):
    """T[j, i] = weight with which chunk i also carries the code of chunk j: 1 for j = i, L^k for the
    chunk k = 1..3 places before i in the same session of the same conversation"""
    ses = [(chunks[i]["conv"], chunks[i]["dia_id"].split(":")[0], int(chunks[i]["dia_id"].split(":")[1])) for i in ids]
    r, c, v = [int(i) for i in ids], [int(i) for i in ids], [1.0] * len(ids)
    for a in range(len(ids)):
        for k in (1, 2, 3):
            if L and a - k >= 0 and ses[a - k][:2] == ses[a][:2]:
                assert ses[a - k][2] < ses[a][2] and ids[a - k] < ids[a], "a later turn"
                r.append(int(ids[a - k])); c.append(int(ids[a])); v.append(L ** k)
    return sparse.csr_matrix((v, (r, c)), shape=(M, M))


def centred(X, Q):
    """unit rows after subtracting the memory's mean"""
    X, Q = np.asarray(X, float), np.atleast_2d(np.asarray(Q, float))
    mu = X.mean(0)
    X, Q = X - mu, Q - mu
    return X / np.linalg.norm(X, axis=1, keepdims=True), Q / np.linalg.norm(Q, axis=1, keepdims=True)


def speaker(chunk):
    return chunk["text"].split(":")[0].strip()


def named(question, names):
    return [n for n in names if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", question, re.I)]


def scale01(x, ids):
    """0-1 over the memory; -inf elsewhere"""
    y = np.full(len(x), -np.inf)
    lo, hi = x[ids].min(), x[ids].max()
    y[ids] = (x[ids] - lo) / (hi - lo)
    return y


def gated(x, keep, g):
    return np.where(keep, x, (1 - g) * np.where(np.isfinite(x), x, 0.0))


class PhraseBM25(BM25):
    """our BM25 over the names and phrases entities() finds"""
    def tok(self, text):
        return list(entities(text))


# ------------------------------------------------------------------ statistics
def pick(R, i):
    """strength with the best mean on questions i; tie: the smaller"""
    return max(sorted(R), key=lambda g: (round(R[g][i].mean(), 12), -g))


def cross(R, H):
    """each half judged with the strength chosen on the other (one 'half' = no choice to make)"""
    g = [pick(R, h) for h in H]
    x = np.empty(sum(map(len, H)))
    for h, gg in zip(H, g[::-1]):
        x[h] = R[gg][h]
    return x, g


def holm(p):
    out, run = [0.0] * len(p), 0.0
    for j, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        run = max(run, min(1.0, (len(p) - j) * p[i]))
        out[i] = run
    return out


def compare(sys_, pairs, H):
    """sys_: {name: {strength: value per question}}; pairs: [(a, b)]. Differences a - b."""
    X = {a: cross(R, H) for a, R in sys_.items()}
    rng, bt = np.random.default_rng(1), {p: [] for p in pairs}
    for _ in range(B):
        d = [h[rng.integers(0, len(h), len(h))] for h in H]
        v = {}
        for a in {a: 0 for p in pairs for a in p}:
            g = [pick(sys_[a], i) for i in d] if len(sys_[a]) > 1 else list(sys_[a]) * len(H)
            v[a] = np.concatenate([sys_[a][g[-1 - k]][d[k]] for k in range(len(H))])
        for a, b in pairs:
            bt[a, b].append((v[a] - v[b]).mean())
    out = {"systems": {a: {"mean": float(x.mean()), "chosen on half 1, 2": g, "strength given to half 1, 2": g[::-1],
                           "mean at fixed strength": {str(s): float(v.mean()) for s, v in sys_[a].items()}} for a, (x, g) in X.items()}, "pairs": {}}
    for a, b in pairs:
        d = X[a][0] - X[b][0]
        out["pairs"][f"{a} - {b}"] = {"difference": float(d.mean()), "ci": np.quantile(bt[a, b], [.025, .975]).tolist(), "p": _paired_p(X[a][0], X[b][0]),
                                      "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
    return out


def correct(rows):
    """Holm over the given comparisons; marks which pass"""
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = p
        r["passes"] = bool(r["ci"][0] > 0 and p < .05)


# ------------------------------------------------------------------ running
class Out:
    """per-question values + ties. A list is named system|strength|seed (seed 0 = no random part)."""
    def __init__(self, ds, s_list, k):
        self.ds, self.k, self.rows, self.ties = ds, k, {}, {}
        self.gold = {q: g for s in s_list for q, g in s.gold.items()}
        self.qs = sorted(self.gold)

    def add(self, q, name, lists, w, third=None, tied=None):
        r = self.rows.setdefault(q, {"gold": sorted(self.gold[q]), "third": {}, "merged": {}, "recall": {}})
        f, t = merge(lists, w, self.k)
        r["merged"][name] = f[:max(self.k, 20)]
        r["recall"][name] = len(self.gold[q] & set(f[:self.k])) / len(self.gold[q])
        self.tie("merged " + name, t)
        if third is not None:
            r["third"][name] = third
        if tied is not None:
            self.tie("list " + name, tied)

    def tie(self, name, t):
        self.ties[name] = self.ties.get(name, 0) + int(t)

    def table(self, system):
        """{strength: recall per question, mean over seeds}"""
        T = {}
        for n in next(iter(self.rows.values()))["recall"]:
            a, g, _ = n.split("|")
            if a == system:
                T.setdefault(float(g), []).append([self.rows[q]["recall"][n] for q in self.qs])
        return {g: np.mean(v, 0) for g, v in T.items()}


def same_as_saved(o, setting, name, saved, k):
    """today's system must still be today's system"""
    n = sum(o.rows[q]["merged"][name][:k] == saved[q]["fused"][:k] for q in o.qs)
    assert set(saved) == set(o.qs) and n == len(o.qs), f"{setting}: only {n} of {len(o.qs)} seed-1 lists equal the saved ones"


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def start(name):
    f = f"{RES}/{name}.json"
    assert not os.path.exists(f), f"{f} exists; results are never overwritten"
    assert os.environ.get("PYTHONHASHSEED") == "1", "set PYTHONHASHSEED=1 before Python starts"
    files = [RULES, __file__, "tuning/locomo.json", "tuning/limit.json"]
    print(name, time.strftime("%H:%M:%S"), flush=True)
    return f, {"experiment": name, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": {os.path.basename(x): sha(x) for x in files},
               "threads": os.environ.get("OMP_NUM_THREADS"), "numpy": np.__version__, "data": "tuning questions only"}, time.time()


def save(f, out, t0):
    out["seconds"] = round(time.time() - t0)
    os.makedirs(RES, exist_ok=True)
    text = json.dumps(out)
    with open(f, "x") as h:                              # "x": never overwrites
        h.write(text)
    print(json.dumps({k: v for k, v in out.items() if k != "per_question"}, indent=1), "\nwrote", f)


def after_gte(o, chosen, H, systems):
    """hit@1 after gte_mb, from the cache only. It decides nothing."""
    z = np.load("work/rr_cache_gte_mb.npz")
    ok = np.isin(z["q"], o.qs)
    S = {(int(q), int(c)): float(s) for q, c, s in zip(z["q"][ok], z["c"][ok], z["s"][ok])}
    H1 = set(H[0].tolist())
    hit = {a: np.full(len(o.qs), np.nan) for a in systems}
    for i, q in enumerate(o.qs):
        for a in systems:
            g = chosen[a][1 if i in H1 else 0]             # chosen on the other half
            L = [v[:20] for n, v in o.rows[q]["merged"].items() if n.split("|")[0] == a and float(n.split("|")[1]) == g]
            assert L
            if all((q, c) in S for l in L for c in l):
                hit[a][i] = np.mean([min(l, key=lambda c: (-S[q, c], c)) in o.gold[q] for l in L])
        o.rows[q]["hit@1 after gte_mb, null = a score is missing"] = {a: None if np.isnan(hit[a][i]) else float(hit[a][i]) for a in systems}
    out = {"questions missing, each system": {a: int(np.isnan(v).sum()) for a, v in hit.items()}}
    for group in (("S0", "S1", "C1"), *(("S0", a) for a in systems[3:])):       # same questions within a group
        com = np.all([~np.isnan(hit[a]) for a in group], 0)
        out[" / ".join(group)] = {"questions": int(com.sum()), "missing": int((~com).sum()),
                                  "hit@1": {a: float(hit[a][com].mean()) if com.any() else None for a in group}}
    return out


def exp1():
    f, out, t0 = start("exp1")
    ds, t = limit(), json.load(open("tuning/limit.json"))["limit"]
    s, w, n = ds.settings["limit"][0], t["rrf_weights"], ds.n_each
    o, tie = Out(ds, [s], 2), tie_order(len(ds.chunks))
    W2, W3 = [w["bm25"], w["dense"]], [w["bm25"], w["dense"], w["snn"]]
    bm, de = bm25_for(ds, s, t["bm25_k1"], t["bm25_b"]), dense_for(ds, s)
    ph = PhraseBM25(t["bm25_k1"], t["bm25_b"])
    ph.add(s.chunk_ids.tolist(), [ds.chunks[c]["text"] for c in s.chunk_ids])
    base = {}
    for q in o.qs:
        text = ds.qs[q]["question"]
        base[q] = [[c for c, _ in bm.search(text, n)], [c for c, _ in de.search(ds.Q[q], n)]]
        x = ph.scores(text)
        l, tied = top(x, n, 0.0, tie)
        o.add(q, "BM25+dense+phrase|0|0", base[q] + [l], W3, l, tied)
        o.add(q, "phrase alone|0|0", [l], [1.0])
        o.tie("phrase alone, place 2 against 3 by its own score", len(l) > 2 and x[l[1]] == x[l[2]])
        o.add(q, "BM25+dense|0|0", base[q], W2)
        o.rows[q]["bm25"], o.rows[q]["dense"] = base[q]
    print(f"plain searches done [{time.time() - t0:.0f}s]", flush=True)
    del bm, de, ph
    saved = _load_sl()["limit", "limit"]
    for seed in SEEDS:
        gc.collect()
        m = snn_for(ds, s, seed=seed, **snn_kwargs(t))
        for q in o.qs:
            r = m.retrieve(ds.qs[q]["question"], ds.Q[q], top_k=n)
            l = [c for c, _ in r]
            o.add(q, f"BM25+dense+SNN|0|{seed}", base[q] + [l], W3, l)
            o.add(q, f"SNN alone|0|{seed}", [l], [1.0])
            o.tie(f"SNN alone|0|{seed}, place 2 against 3 by spike time", len(r) > 2 and r[1][1] == r[2][1])
        del m
        if seed == 1:
            same_as_saved(o, "limit", "BM25+dense+SNN|0|1", saved, 2)
        print(f"SNN seed {seed} done [{time.time() - t0:.0f}s]", flush=True)
    P = [("BM25+dense+SNN", "BM25+dense+phrase"), ("SNN alone", "phrase alone")]
    res = compare({a: o.table(a) for a in ("BM25+dense", *P[0], *P[1])}, P, [np.arange(len(o.qs))])
    correct(list(res["pairs"].values()))
    one = res["pairs"][" - ".join(P[0])]
    adds, expl = one["passes"], bool((one["ci"][0] > -.02 and one["ci"][1] < .02) or one["ci"][1] < 0)
    out.update({"measure": "recall@2", "n_q": len(o.qs), "result": res, "verdict": {"the SNN adds more than phrase matching on LIMIT": adds, "phrase matching explains it": expl,
                                                                                 "unclear": not (adds or expl)},
                "ties at the cut (questions)": o.ties, "per_question": o.rows})
    save(f, out, t0)


def _locomo(name, build, extra):
    """shared frame of experiments 2 and 3"""
    f, out, t0 = start(name)
    ds, sl = locomo(), _load_sl()
    out.update({"measure": "recall@20 of the merged list", "settings": {}, "per_question": {}})
    for sname in SETTINGS:
        t = json.load(open("tuning/locomo.json"))[sname]
        o = Out(ds, ds.settings[sname], 20)
        for s in ds.settings[sname]:
            build(ds, s, t, o)
            print(f"{sname} {s.name} done [{time.time() - t0:.0f}s]", flush=True)
        same_as_saved(o, sname, "S0|0|1", sl["locomo", sname], 20)
        H = halves(o.qs)
        for k in (0, 1):
            for i in H[k]:
                o.rows[o.qs[i]]["half"] = k + 1
        res = compare({a: o.table(a) for a in ("S0", "S1", "C1", *extra)}, [("S1", "S0"), ("S1", "C1"), ("C1", "S0"), *((a, "S0") for a in extra)], H)
        res["after gte_mb (decides nothing)"] = after_gte(o, {a: v["chosen on half 1, 2"] for a, v in res["systems"].items()}, H, ("S0", "S1", "C1", *extra))
        res["ties at the cut (questions)"] = o.ties
        out["settings"][sname], out["per_question"][sname] = res, o.rows
    for p in ("S1 - S0", "S1 - C1"):
        correct([out["settings"][s]["pairs"][p] for s in SETTINGS])
    out["verdict"] = {s: (lambda p: {"the cue helps": p["S1 - S0"]["passes"], "the SNN adds something of its own": p["S1 - S0"]["passes"] and p["S1 - C1"]["passes"]})(out["settings"][s]["pairs"]) for s in SETTINGS}
    save(f, out, t0)


def _base(ds, s, t, o):
    """today's BM25 and dense lists, the weights, and full score rows"""
    w, bm, de, M = t["rrf_weights"], bm25_for(ds, s, t["bm25_k1"], t["bm25_b"]), dense_for(ds, s), len(ds.chunks)
    L = {}
    for q in s.q_index:
        L[q] = [[c for c, _ in bm.search(ds.qs[q]["question"], ds.n_each)], [c for c, _ in de.search(ds.Q[q], ds.n_each)]]
    return [w["bm25"], w["dense"], w["snn"]], bm, de, M, L


def full(M, ids, v, empty=-np.inf):
    x = np.full(M, empty)
    x[ids] = v
    return x


def trace_exp(ds, s, t, o, seeds=SEEDS, grid=TRACE):
    W, _, _, M, L = _base(ds, s, t, o)
    n, tie = ds.n_each, tie_order(M)
    Xc, Qc = centred(ds.X[s.chunk_ids], ds.Q[s.q_index])
    A = int(s.chunk_ids.max()) + 1
    T = {g: trace_matrix(ds.chunks, s.chunk_ids, g, A) for g in grid}
    for i, q in enumerate(s.q_index):
        c0 = full(A, s.chunk_ids, Xc @ Qc[i], 0.0)
        for g in grid:                                  # q . sum L^k x(i-k) = sum L^k q . x(i-k)
            l, tied = top(full(A, s.chunk_ids, (T[g].T @ c0)[s.chunk_ids]), n, -np.inf, tie)
            o.add(q, f"C1|{g}|0", L[q] + [l], W, l, tied)
    for seed in seeds:
        m = snn_for(ds, s, seed=seed, **snn_kwargs(t))
        act = {}
        for q in s.q_index:
            act[q] = m.encode_query(ds.qs[q]["question"], ds.Q[q])
            l = [c for c, _ in m.retrieve(ds.qs[q]["question"], ds.Q[q], top_k=n)]
            o.add(q, f"S0|0|{seed}", L[q] + [l], W, l)
            o.rows[q]["bm25"], o.rows[q]["dense"] = L[q]
        W0 = m._W["population"]
        for g in grid:
            m._W["population"] = (W0 @ T[g]).tocsr()       # new synapses, in this copy only
            for q in s.q_index:
                l, tied = snn_list(m, m.input_current(act[q]), n, tie)
                o.add(q, f"S1|{g}|{seed}", L[q] + [l], W, l, tied)


def gate_exp(ds, s, t, o, seeds=SEEDS, grid=GATE):
    W, bm, de, M, L = _base(ds, s, t, o)
    n, tie, ids = ds.n_each, tie_order(M), s.chunk_ids
    A = int(ids.max()) + 1
    who = np.array([""] * A, dtype=object)
    who[ids] = [speaker(ds.chunks[c]) for c in ids]
    names = sorted(set(who[ids]))
    keep = {}
    for q in s.q_index:
        nm = named(ds.qs[q]["question"], names)
        keep[q] = who == nm[0] if len(nm) == 1 else None
    Xc, Qc = centred(ds.X[ids], ds.Q[s.q_index])
    GL = {}
    for i, q in enumerate(s.q_index):
        cd = full(A, ids, Xc @ Qc[i])
        if keep[q] is not None:
            assert bm.ids == ids.tolist() and np.array_equal(de._ids, ids)
            b, d, cs = full(A, ids, bm.scores(ds.qs[q]["question"]), 0.0), scale01(full(A, ids, de.scores(ds.Q[q])), ids), scale01(cd, ids)
        for g in grid:
            if keep[q] is None:
                l, tied = top(cd, n, -np.inf, tie)
                GL[q, g] = L[q]
            else:
                l, tied = top(gated(cs, keep[q], g), n, 0.0, tie)
                two = [top(gated(x, keep[q], g), n, 0.0, tie) for x in (b, d)]
                GL[q, g] = [x[0] for x in two]
                for x, y in zip(("bm25", "dense"), two):
                    o.tie(f"list gated {x}|{g}|0", y[1])
            o.add(q, f"C1|{g}|0", L[q] + [l], W, l, tied)
            o.add(q, f"BM25+dense gated|{g}|0", GL[q, g], W[:2])
    for seed in seeds:
        m = snn_for(ds, s, seed=seed, **snn_kwargs(t))
        for q in s.q_index:
            r = m.retrieve(ds.qs[q]["question"], ds.Q[q], top_k=n)
            l0 = [c for c, _ in r]
            o.add(q, f"S0|0|{seed}", L[q] + [l0], W, l0)
            o.rows[q]["bm25"], o.rows[q]["dense"] = L[q]
            o.rows[q]["gated BM25, dense"] = {str(g): GL[q, g] for g in grid}
            o.rows[q]["gate"] = None if keep[q] is None else str(who[np.flatnonzero(keep[q])[0]])
            I = m.input_current(m.encode_query(ds.qs[q]["question"], ds.Q[q])) if keep[q] is not None else None
            for g in grid:
                l, tied = (l0, None) if I is None else snn_list(m, gated(I, keep[q], g), n, tie)
                o.add(q, f"S1|{g}|{seed}", L[q] + [l], W, l, tied)
                o.add(q, f"all three gated|{g}|{seed}", GL[q, g] + [l], W)


# ------------------------------------------------------------------ tests (no experiment result)
def check():
    t0 = time.time()
    say = lambda *a: print(f"[{time.time() - t0:5.1f}s]", *a, flush=True)
    # ties, merge
    x, tie = np.array([1., 2, 2, 2, 0, 3]), np.array([0, 5, 1, 3, 2, 4])
    assert top(x, 3, 0, tie) == ([5, 2, 3], True) and top(x, 4, 0, tie) == ([5, 2, 3, 1], False) and top(x, 9, 0, tie)[0] == [5, 2, 3, 1, 0]
    assert merge([[7, 8], [9, 8]], [1, 1], 2) == ([8, 7, 9], True)
    say("ties and merge: ok")

    # trace by hand: session A = chunks 0-4, session B = 5-6, another conversation with the same session name = 7-8
    ch = [dict(conv=0, dia_id=f"D1:{i + 1}", text="A: x") for i in range(5)] + [dict(conv=0, dia_id=f"D2:{i + 1}", text="A: x") for i in range(2)] + \
         [dict(conv=1, dia_id=f"D2:{i + 1}", text="A: x") for i in range(2)]
    T = trace_matrix(ch, np.arange(9), .5, 9).toarray()
    E = np.eye(9)
    E[0, 1] = E[1, 2] = E[2, 3] = E[3, 4] = E[5, 6] = E[7, 8] = .5
    E[0, 2] = E[1, 3] = E[2, 4] = .25
    E[0, 3] = E[1, 4] = .125                              # chunk 4 does not reach chunk 0 (4 places before)
    assert np.array_equal(T, E) and np.array_equal(trace_matrix(ch, np.arange(9), 0, 9).toarray(), np.eye(9))
    # and in a real small memory: weights of chunk 3 = code(3) + .5 code(2) + .25 code(1) + .125 code(0)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 32))
    m = FeatureSNNMemory(32, n_pop=256, pop_k=16, theta=.01, group_norm=True, gains={"entity": 0, "concept": 0}, seed=1)
    m.add(np.arange(9), [c["text"] for c in ch], X); m._compile()
    W0 = m._W["population"]; D = W0.toarray(); N_ = (W0 @ sparse.csr_matrix(T)).toarray()
    assert np.allclose(N_[:, 3], D[:, 3] + .5 * D[:, 2] + .25 * D[:, 1] + .125 * D[:, 0]) and np.allclose(N_[:, 5], D[:, 5]) and np.allclose(N_[:, 7], D[:, 7])
    idx, val = m.population_code(X)
    assert np.allclose(D[idx[4], 4], val[4] / 16)            # what the module stores: activation / pop_k
    say("trace: hand example, stored weights, borders of session and conversation: ok")

    # gate by hand: I = [4, 3, 2, 1], keep chunks 1 and 3, g = .5 -> [2, 3, 1, 1]
    k = np.array([False, True, False, True])
    assert gated(np.array([4., 3, 2, 1]), k, .5).tolist() == [2, 3, 1, 1] and gated(np.array([4., 3, 2, 1]), k, 1).tolist() == [0, 3, 0, 1]
    assert named("What did Caroline's friend tell john?", ["Caroline", "John", "Jon", "Mel"]) == ["Caroline", "John"] and named("Is Melanie here?", ["Mel"]) == []
    say("gate and names: ok")

    # phrase search on an invented corpus
    p = PhraseBM25(1.2, .75)
    p.add([0, 1, 2, 3], ["Ann likes River Otters and tea.", "Bob saw a river near otters.", "Cid likes Otters.", "Dan likes River Boats, Chicago Cubs and Red Pandas."])
    s_ = p.scores("Who likes River Otters?")
    assert p.tok("Who likes River Otters?") == ["river otters", "river", "otters"]
    assert s_[1] == 0 and top(s_, 4, 0, np.arange(4))[0] == [0, 2, 3]      # phrase first; small letters are no phrase; the longer list last
    N, df, dl, av = 4, 1, 4, (4 + 1 + 2 + 10) / 4                             # document 0: ann, river otters, river, otters
    assert [len(p.tok(x)) for x in ("Ann likes River Otters and tea.", "Bob saw a river near otters.", "Cid likes Otters.", "Dan likes River Boats, Chicago Cubs and Red Pandas.")] == [4, 1, 2, 10]
    idf = lambda d: np.log(1 + (N - d + .5) / (d + .5))
    assert np.isclose(s_[0], (idf(1) + 2 * idf(2)) * 2.2 / (1 + 1.2 * (.25 + .75 * dl / av)))
    say("phrase search: ok")

    # statistics on invented data
    qs = list(range(383)); H = halves(qs)
    assert sorted(np.concatenate(H).tolist()) == qs and abs(len(H[0]) - len(H[1])) <= 1
    r = np.random.default_rng(5)
    b0 = r.random(383).round(1)
    flat = {g: b0.copy() for g in TRACE}
    good = {.25: b0, .5: b0 + .1 + r.normal(0, .1, 383), .75: b0 - .05}
    noise = {g: b0 + r.normal(0, .2, 383) for g in TRACE}
    R = compare({"S0": {0: b0}, "flat": flat, "good": good, "noise": noise}, [("flat", "S0"), ("good", "S0"), ("noise", "S0"), ("good", "noise")], H)
    correct(list(R["pairs"].values())[:3])
    P = R["pairs"]
    assert R["systems"]["flat"]["chosen on half 1, 2"] == [.25, .25] and P["flat - S0"]["difference"] == 0 and P["flat - S0"]["p"] == 1 and not P["flat - S0"]["passes"]
    assert R["systems"]["good"]["chosen on half 1, 2"] == [.5, .5] and P["good - S0"]["passes"] and not P["noise - S0"]["passes"]
    two = {.25: np.where(np.isin(qs, H[0]), 1., 0), .5: np.where(np.isin(qs, H[0]), 0., 1)}
    x, g = cross(two, H)
    assert g == [.25, .5] and x.max() == 0                     # chosen on one half, judged on the other
    # one simple case against a direct bootstrap
    one = compare({"a": {0: good[.5]}, "b": {0: b0}}, [("a", "b")], [np.arange(383)])["pairs"]["a - b"]
    rg = np.random.default_rng(1); d = good[.5] - b0
    assert np.allclose(one["ci"], np.quantile([d[rg.integers(0, 383, 383)].mean() for _ in range(B)], [.025, .975]))
    assert np.allclose(holm([.03, .01, .04]), [.06, .03, .06]) and np.allclose(holm([.02, .04]), [.04, .04]) and holm([.8, .9]) == [1, 1]
    say("choice on halves, bootstrap, Holm, a case where nothing helps: ok")

    # real memories, no recall anywhere: strength 0 gives today's lists
    ds, sl = locomo(), _load_sl()
    say("data: 383 tuning questions, conversations 0-2 only: ok")
    a = [q for q in range(len(ds.qs)) if ds.qs[q] is None]
    assert np.isnan(ds.Q[a]).all() and len(a) == 1536 - sum(q is not None for q in ds.qs)
    T = trace_matrix(ds.chunks, np.arange(len(ds.chunks)), .5, len(ds.chunks)).tocoo()
    for i, j in zip(T.row, T.col):                           # i = earlier turn or itself, j = the chunk that carries it
        A, Z = ds.chunks[i], ds.chunks[j]
        assert A["conv"] == Z["conv"] and A["dia_id"].split(":")[0] == Z["dia_id"].split(":")[0] and 0 <= int(Z["dia_id"].split(":")[1]) - int(A["dia_id"].split(":")[1]) <= 3
    say(f"trace on all {len(ds.chunks)} turns: {T.nnz - len(ds.chunks)} links, never across a session, never a later turn: ok")
    for sname in SETTINGS:
        ex = no = sev = 0
        for s in ds.settings[sname]:
            names = sorted({speaker(ds.chunks[c]) for c in s.chunk_ids})
            k = [len(named(ds.qs[q]["question"], names)) for q in s.q_index]
            ex, no, sev = ex + k.count(1), no + k.count(0), sev + sum(x > 1 for x in k)
            say(f"names {sname} {s.name}: {names}")
        say(f"questions naming exactly one / none / several, {sname}: {ex} / {no} / {sev}")
    for sname in ("per_conversation", "pooled"):
        t = json.load(open("tuning/locomo.json"))[sname]
        for s in ds.settings[sname]:
            q_ = s.q_index if sname == "pooled" else s.q_index[:40]
            s = bench_data.Setting(s.name, s.chunk_ids, q_, {q: s.gold[q] for q in q_}, s.split)
            tie, A = tie_order(len(ds.chunks)), int(s.chunk_ids.max()) + 1
            m = snn_for(ds, s, seed=1, **snn_kwargs(t))
            W, bm, de, M, L = _base(ds, s, t, None)
            Xc, Qc = centred(ds.X[s.chunk_ids], ds.Q[q_])
            assert np.allclose(Xc, m._norm(ds.X[s.chunk_ids]), atol=1e-6) and np.allclose(Qc, m._norm(ds.Q[q_]), atol=1e-6)
            W0, W1 = m._W["population"], m._W["population"] @ trace_matrix(ds.chunks, s.chunk_ids, 0, A)
            keep = np.arange(A) % 2 == 0
            nt = nd = saved = 0
            for i, q in enumerate(q_):
                text, e = ds.qs[q]["question"], ds.Q[q]
                m._W["population"] = W0
                today = [c for c, _ in m.retrieve(text, e, top_k=50)]
                act = m.encode_query(text, e)
                I = m.input_current(act)
                l, tied = snn_list(m, gated(I, keep, 0), 50, tie)
                m._W["population"] = W1
                assert np.array_equal(m.input_current(act), I)       # trace of strength 0: the same currents, bit by bit
                nt += tied; nd += l != today
                saved += merge(L[q] + [today], W, 20)[0][:20] == sl["locomo", sname][q]["fused"][:20]
                d = full(A, s.chunk_ids, de.scores(e))
                assert top(gated(scale01(d, s.chunk_ids), keep, 0), 50, 0.0, tie)[0] == L[q][1]
                assert top(full(A, s.chunk_ids, Xc @ Qc[i]), 50, -np.inf, tie)[0] == top(scale01(full(A, s.chunk_ids, Xc @ Qc[i]), s.chunk_ids), 50, 0.0, tie)[0]
            say(f"{sname} {s.name}: L = 0 and g = 0, {len(q_)} questions: SNN lists different from today's: {nd}; ties at place 50: {nt}; today's merged top 20 equal to the saved: {saved}")
            assert nd == 0 and saved == len(q_)
            if sname == "per_conversation" and s.name == "conv1":      # a real trace changes only what it should
                T = trace_matrix(ds.chunks, s.chunk_ids, .5, A)
                m._W["population"] = W0
                act = m.encode_query(ds.qs[q_[0]]["question"], ds.Q[q_[0]])
                c0 = m._W["population"][act["population"][0]].T @ act["population"][1]
                m._W["population"] = (W0 @ T).tocsr()
                c1 = m._W["population"][act["population"][0]].T @ act["population"][1]
                want = c0.copy()
                ses = [x["dia_id"].split(":")[0] for x in ds.chunks[:A]]
                for c in range(A):
                    want[c] += sum(.5 ** k * c0[c - k] for k in (1, 2, 3) if c >= k and ses[c - k] == ses[c])
                assert np.allclose(c1, want)
                say("per_conversation conv1: with L = .5 the current is the fading sum of the turns' own currents: ok")
            del m, W0, W1
            gc.collect()
    say("all tests passed")


if __name__ == "__main__":
    {"check": check, "exp1": exp1, "exp2": lambda: _locomo("exp2", trace_exp, ()),
     "exp3": lambda: _locomo("exp3", gate_exp, ("all three gated", "BM25+dense gated"))}[sys.argv[1]]()
