"""
Phase A: does gte_mb recognise more right chunks when it reads them with context?
Tuning questions only (LoCoMo conversations 0-2, pooled memory). No stream runs.

    python -m hybrid_memory.context_teacher export     # question sets, length check, colab_ctx/ bundle
    python -m hybrid_memory.context_teacher merge      # colab_ctx/out -> results/context_teacher/scores.npz
    python -m hybrid_memory.context_teacher analyse    # tables (formats without scores are skipped)

Sets per question:
  ordinary  the saved shortlist of RERANKER_CHOICE (fused top 30 + SNN top 10)
  explored  ranks 21-100 of BM25, dense and the tuned SNN (seed 1), minus ordinary
Rule (fixed before any context score existed):
  z = score standardised with the mean and std of the ORDINARY set, same format;
  +1 if z > t and raw > floor. Per format, t maximises F0.5 on the ordinary set
  of the calibration half, then the floor does, given t. LoCoMo only (LIMIT has
  no context). The same t and floor are applied to the explored set.
  Halves: the ones of rr_teacher (seed 0). "cross" = each half reported with the
  thresholds of the other half, so every question counts once.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np

from . import bench_data
from .context_text import FORMATS, PREV_WORDS, ContextText
from .embed_diag import _SPEAKER, _classify
from .hybrid_benchmark import snn_kwargs
from .reranker_zoo import MODELS, ZooCache
from .retrievers import bm25_for, dense_for, snn_for
from .rr_choice import _load_sl
from .rr_teacher import f05

RES, OUT = "results/context_teacher", "colab_ctx"
SETS, SCORES = f"{RES}/sets.json", f"{RES}/scores.npz"
NEW = FORMATS[1:]


def build_sets():
    ds = bench_data.load("locomo")
    s = ds.settings["pooled"][0]
    tuned = json.load(open("tuning/locomo.json"))["pooled"]
    rows = _load_sl()[("locomo", "pooled")]
    bm, de = bm25_for(ds, s, tuned["bm25_k1"], tuned["bm25_b"]), dense_for(ds, s)
    snn = snn_for(ds, s, seed=1, **snn_kwargs(tuned))
    qs = sorted(rows)
    assert all(s.split[q] == "tune" for q in qs)
    cal = set(np.random.default_rng(0).choice(qs, len(qs) // 2, replace=False).tolist())
    speakers = {}
    for c in ds.chunks:
        m = _SPEAKER.match(c["text"])
        if m:
            speakers.setdefault(c["conv"], set()).add(m.group(1))
    out = {}
    for q in qs:
        text, emb, g = ds.qs[q]["question"], ds.Q[q], s.gold[q]
        ordinary = [int(c) for c in dict.fromkeys(rows[q]["fused"] + rows[q]["snn10"])]
        o = set(ordinary)
        dl = [int(c) for c, _ in de.search(emb, 100)]
        deep = ([int(c) for c, _ in bm.search(text, 100)][20:] + dl[20:] +
                [int(c) for c, _ in snn.retrieve(text, emb, top_k=100)][20:])
        explored = [c for c in dict.fromkeys(deep) if c not in o]
        wrong1 = next(c for c in dl if c not in g)
        sp = speakers[ds.qs[q]["conv"]]
        types = {str(c): _classify(ds, s, q, c, wrong1, {x.lower() for x in sp} | sp)[0].split(":")[0].split(" (")[0]
                 for c in sorted(g)}
        out[str(q)] = {"cal": q in cal, "gold": sorted(int(c) for c in g), "ordinary": ordinary,
                       "explored": explored, "types": types}
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(SETS, "w"))
    return ds, out


def export():
    from transformers import AutoTokenizer
    ds, sets = build_sets()
    ctx = ContextText(ds.chunks)
    tok = AutoTokenizer.from_pretrained(MODELS["gte_mb"][0], revision=MODELS["gte_mb"][1])
    cap = MODELS["gte_mb"][3]
    keys = sorted({(int(q), c) for q, r in sets.items() for c in r["ordinary"] + r["explored"]})
    a0 = ZooCache(ds.work, ds.chunks, ds.qs, "gte_mb").scores
    yb = ZooCache(ds.work, ds.chunks, ds.qs, "yuanbao06").scores
    ex = [(int(q), c) for q, r in sets.items() for c in r["explored"]]
    print(f"{len(sets)} questions; {len(keys):,} pairs per format: ordinary {len(keys) - len(ex):,}, explored {len(ex):,}; "
          f"A0 not cached: {sum(k not in a0 for k in keys)}; yuanbao06 A0 cached: ordinary "
          f"{sum((int(q), c) in yb for q, r in sets.items() for c in r['ordinary']):,}, explored {sum(k in yb for k in ex):,}")
    cids = sorted({c for _, c in keys})
    n_q = {q: len(tok(ds.qs[q]["question"], add_special_tokens=False)["input_ids"]) for q in {k[0] for k in keys}}
    os.makedirs(f"{OUT}/out", exist_ok=True)
    texts, rep = {}, {}
    maxq = {}
    for q, c in keys:
        maxq[c] = max(maxq.get(c, 0), n_q[q])
    for f in FORMATS:
        t = {c: ctx.build(c, f) for c in cids}
        n = {c: len(x) for c, x in zip(cids, tok(list(t.values()), add_special_tokens=False)["input_ids"])}
        over = sum(n[c] + n_q[q] + 3 > cap for q, c in keys)          # [CLS] q [SEP] d [SEP]
        for c in cids:                                               # shorten the previous turn first
            w = PREV_WORDS
            while n[c] + maxq[c] + 3 > cap and w > 0:
                w -= 10
                t[c] = ctx.build(c, f, w)
                n[c] = len(tok(t[c], add_special_tokens=False)["input_ids"])
        L = np.array([n[c] + n_q[q] + 3 for q, c in keys])
        rep[f] = {"over_512_before": over, "over_512_after": int((L > cap).sum()), "mean_tokens": float(L.mean()),
                  "max_tokens": int(L.max())}
        print(f, rep[f])
        texts[f] = {str(c): t[c] for c in cids}
    first = sum(ctx.prev[c] is None for c in cids)
    print(f"chunks {len(cids):,}, first turns of a session (no previous turn) {first}")
    json.dump(rep, open(f"{RES}/lengths.json", "w"), indent=1)
    np.savez(f"{OUT}/pairs.npz", q=np.array([k[0] for k in keys]), c=np.array([k[1] for k in keys]))
    json.dump({"questions": {str(q): ds.qs[q]["question"] for q in n_q}, "chunks": texts},
              open(f"{OUT}/texts.json", "w", encoding="utf-8"))
    sel = np.random.default_rng(0).choice(len(keys), 500, replace=False)
    json.dump([[*map(int, keys[j]), a0[keys[j]]] for j in sel], open(f"{OUT}/check.json", "w"))
    here = os.path.dirname(__file__)
    for f in ("reranker_zoo.py", "colab_ctx.py"):
        shutil.copyfile(f"{here}/{f}", f"{OUT}/{f}")
    print(f"TOTAL to score: {len(keys) * len(NEW):,} pairs")
    print("\nA3 examples:")
    for c in (2, next(c for c in cids if ctx.prev[c] is None), next(c for c in cids if ctx.prev[c] is not None and
              len(ctx.text[ctx.prev[c]].split()) > 60)):
        print(f"  chunk {c}: {ctx.build(c, 'A3')}")


def merge():
    p = np.load(f"{OUT}/pairs.npz")
    d = {"q": p["q"], "c": p["c"]}
    for f in NEW:
        z = np.load(f"{OUT}/out/scores_{f}.npz")
        assert np.array_equal(z["q"], p["q"]) and np.array_equal(z["c"], p["c"]) and np.isfinite(z["s"]).all(), f
        d[f] = z["s"]
    np.savez(SCORES, **d)
    print(f"merged {len(p['q']):,} pairs x {len(NEW)} formats into {SCORES}")


def items(sets, scores):
    out = []
    for q, r in sets.items():
        q, g = int(q), set(r["gold"])
        o = np.array([scores[(q, c)] for c in r["ordinary"]])
        e = np.array([scores[(q, c)] for c in r["explored"]])
        m, sd = o.mean(), o.std() + 1e-9
        out.append({"q": q, "cal": r["cal"], "types": r["types"], "ec": r["explored"], "o": o, "e": e, "oz": (o - m) / sd,
                    "ez": (e - m) / sd, "og": np.array([c in g for c in r["ordinary"]]),
                    "eg": np.array([c in g for c in r["explored"]])})
    return out


def calibrate(its):
    def score(t, fl):
        tp = n = g = 0
        for x in its:
            p = (x["oz"] > t) & (x["o"] > fl)
            tp += np.sum(p & x["og"]); n += p.sum(); g += x["og"].sum()
        return f05(tp / n, tp / g) if n and tp else 0.0
    zs = np.unique(np.quantile(np.concatenate([x["oz"] for x in its]), np.linspace(0, .999, 300)))
    t = max(zs, key=lambda v: score(v, -np.inf))
    rs = np.concatenate([[-np.inf], np.unique(np.quantile(np.concatenate([x["o"] for x in its]), np.linspace(0, .999, 300)))])
    return float(t), float(max(rs, key=lambda v: score(t, v)))


def counts(its, t, fl):
    """per question: ordinary tp, n+, gold; explored tp, n+, gold"""
    out = np.zeros((len(its), 6))
    for i, x in enumerate(its):
        a, b = (x["oz"] > t) & (x["o"] > fl), (x["ez"] > t) & (x["e"] > fl)
        out[i] = (np.sum(a & x["og"]), a.sum(), x["og"].sum(), np.sum(b & x["eg"]), b.sum(), x["eg"].sum())
    return out


def show(a):
    s, d = a.sum(0), lambda x, y: x / y if y else float("nan")
    return {"n_q": len(a), "ordinary_precision": d(s[0], s[1]), "ordinary_recall": d(s[0], s[2]), "ordinary_plus": int(s[1]),
            "explored_recall": d(s[3], s[5]), "explored_correct": int(s[3]), "explored_gold": int(s[5]),
            "explored_plus": int(s[4]), "explored_precision": d(s[3], s[4]), "explored_correct_per_q": s[3] / len(a)}


def analyse():
    sets = json.load(open(SETS))
    ds = bench_data.load("locomo")
    S = {"A0": ZooCache(ds.work, ds.chunks, ds.qs, "gte_mb").scores}
    if os.path.exists(SCORES):
        z = np.load(SCORES)
        for f in NEW:
            S[f] = dict(zip(zip(z["q"].tolist(), z["c"].tolist()), z[f].astype(float).tolist()))
    res, C = {}, {}
    rule = json.load(open("results/reranker_choice/teacher_final.json"))
    rng = np.random.default_rng(1)
    for f, sc in S.items():
        its = items(sets, sc)
        cal, rep = [x for x in its if x["cal"]], [x for x in its if not x["cal"]]
        th, th2 = calibrate(cal), calibrate(rep)
        order = [x["q"] for x in rep + cal]
        C[f] = (counts(rep, *th), np.vstack([counts(rep, *th), counts(cal, *th2)]), order)
        r = res[f] = {"threshold_z": th[0], "floor": th[1], "reporting_half": show(C[f][0]), "cross": show(C[f][1])}
        if f == "A0":
            r["current_rule_all_q"] = show(counts(its, rule["t_pos"], rule["floor"]))
            r["current_rule_reporting_half"] = show(counts(rep, rule["t_pos"], rule["floor"]))
        rk = {"all": [], "explored": []}
        ty = {}
        for x in its:
            t, fl = th2 if x["cal"] else th
            every = np.r_[x["o"], x["e"]]
            for v, inexp in [(v, False) for v in x["o"][x["og"]]] + [(v, True) for v in x["e"][x["eg"]]]:
                k = 1 + int((every > v).sum())
                rk["all"].append(k)
                if inexp:
                    rk["explored"].append(k)
            hit = (x["ez"] > t) & (x["e"] > fl)
            for j in np.flatnonzero(x["eg"]):
                k = 1 + int((every > x["e"][j]).sum())
                ty.setdefault(x["types"][str(x["ec"][j])], []).append((bool(hit[j]), k))
        r["gold_rank"] = {k: {"n": len(v), "mean": float(np.mean(v)), "median": float(np.median(v))} for k, v in rk.items()}
        r["by_type_explored_cross"] = {k: {"n": len(v), "recognised": sum(a for a, _ in v),
                                           "median_rank": float(np.median([b for _, b in v]))} for k, v in sorted(ty.items())}
        if f != "A0":
            a, b = C["A0"][1], C[f][1]
            idx = rng.integers(0, len(a), (5000, len(a)))
            sa, sb = a[idx].sum(1), b[idx].sum(1)
            for lab, i, j in (("explored_recall", 3, 5), ("ordinary_precision", 0, 1), ("ordinary_recall", 0, 2)):
                d = sb[:, i] / np.maximum(sb[:, j], 1) - sa[:, i] / np.maximum(sa[:, j], 1)
                r[f"{lab}_minus_A0_cross_ci"] = [float(np.quantile(d, .025)), float(np.quantile(d, .975))]
    ti = json.load(open("results/reranker_choice/teacher_choice.json"))["MEAN gte_mb+yuanbao06"]["locomo"]
    res["team_A0_ordinary_from_teacher_choice_json"] = {k: ti[k] for k in ("precision", "recall", "correct_plus_per_q")}
    json.dump(res, open(f"{RES}/analysis.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"export": export, "merge": merge, "analyse": analyse}[sys.argv[1]]()
