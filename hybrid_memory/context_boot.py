"""
Phase A final analysis: context_teacher.analyse plus a bootstrap that
recalibrates the thresholds in every resample.

    python -m hybrid_memory.context_boot      # -> results/context_teacher/final/

context_teacher's own bootstrap keeps the thresholds fixed, so its intervals
miss the threshold uncertainty. Here, in each of 5,000 resamples:
  1. questions are drawn with replacement WITHIN each half (a question never
     lands in both halves), the same draw for every format;
  2. t and floor are chosen again on each drawn half, with the same grids and
     rule as context_teacher.calibrate;
  3. each half is scored with the other half's new thresholds ("cross").
Intervals are percentiles; p = 2 * min(share <= 0, share >= 0) of the
differences, capped at 1. The point estimates are those of analyse().
Also: a paired sign-flip test over questions on the number of recognised
right chunks (thresholds fixed), and threshold-free ranks (descriptive).
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import bench_data
from . import context_teacher as ct
from .reranker_zoo import ZooCache
from .rr_choice import _paired_p

FINAL, B = "results/context_teacher/final", 5000
METRICS = {"explored_recall": (3, 5), "explored_precision": (3, 4), "ordinary_precision": (0, 1), "ordinary_recall": (0, 2)}


def flat(its):
    """one row per judged ordinary chunk, plus the row range of each question"""
    n = np.array([len(x["o"]) for x in its])
    return {k: np.concatenate([x[k] for x in its]) for k in ("oz", "o", "og")}, np.r_[0, np.cumsum(n)]


def best(v, gold, total, grid):
    """first grid value with the highest F0.5 when +1 means v > value"""
    k = np.argsort(v, kind="stable")
    tail = np.r_[np.cumsum(gold[k][::-1])[::-1], 0]
    i = np.searchsorted(v[k], grid, side="right")
    n, tp = len(v) - i, tail[i]
    p, r = tp / np.maximum(n, 1), tp / max(total, 1)
    f = np.where(tp > 0, 1.25 * p * r / np.where(tp > 0, .25 * p + r, 1), 0.0)
    return float(grid[np.argmax(f)])


def fast_calibrate(z, o, g):
    """the same answer as context_teacher.calibrate, on flat arrays"""
    qs = np.linspace(0, .999, 300)
    t = best(z, g, g.sum(), np.unique(np.quantile(z, qs)))
    keep = z > t
    return t, best(o[keep], g[keep], g.sum(), np.concatenate([[-np.inf], np.unique(np.quantile(o, qs))]))


def fast_counts(E, t, fl):
    """context_teacher.counts from padded arrays"""
    a, b = (E["oz"] > t) & (E["o"] > fl), (E["ez"] > t) & (E["e"] > fl)
    return np.stack([(a & E["og"]).sum(1), a.sum(1), E["og"].sum(1), (b & E["eg"]).sum(1), b.sum(1), E["eg"].sum(1)], 1)


def pad(its):
    out = {}
    for k in ("oz", "o", "og", "ez", "e", "eg"):
        w = max(len(x[k]) for x in its)
        fill = False if k in ("og", "eg") else -np.inf
        out[k] = np.array([np.r_[x[k], np.full(w - len(x[k]), fill, dtype=x[k].dtype)] for x in its])
    return out


def main():
    os.makedirs(FINAL, exist_ok=True)
    ct.RES = FINAL                                   # analyse() writes here, not over analysis.json
    ct.analyse()
    res = json.load(open(f"{FINAL}/analysis.json"))
    old = json.load(open("results/context_teacher/analysis.json"))
    assert old["A0"] == res["A0"], "A0 no longer matches the analysis made before the run"

    sets = json.load(open(ct.SETS))
    ds = bench_data.load("locomo")
    z = np.load(ct.SCORES)
    keys = list(zip(z["q"].tolist(), z["c"].tolist()))
    a0 = ZooCache(ds.work, ds.chunks, ds.qs, "gte_mb").scores
    S = {"A0": a0, **{f: dict(zip(keys, z[f].astype(float).tolist())) for f in ct.NEW}}
    # identical texts must have identical scores (first turns: A2 = A0, A3 = A1)
    T = json.load(open(f"{ct.OUT}/texts.json", encoding="utf-8"))["chunks"]
    for f, g in (("A2", "A0"), ("A3", "A1")):
        d = [abs(S[f][k] - S[g][k]) for k in keys if T[f][str(k[1])] == T[g][str(k[1])]]
        print(f"same text in {f} and {g}: {len(d):,} pairs, max score difference {max(d):.2e}")
        assert max(d) < 1e-3

    H, thr, perq = {}, {}, {}
    for f, sc in S.items():
        its = ct.items(sets, sc)
        halves = [[x for x in its if x["cal"]], [x for x in its if not x["cal"]]]
        H[f] = [(*flat(h), pad(h)) for h in halves]
        thr[f] = [ct.calibrate(h) for h in halves]
        for h, (F, _, E), th, other in zip(halves, H[f], thr[f], thr[f][::-1]):
            assert fast_calibrate(F["oz"], F["o"], F["og"]) == th
            assert np.array_equal(fast_counts(E, *other), ct.counts(h, *other))
        perq[f] = np.vstack([fast_counts(H[f][i][2], *thr[f][1 - i]) for i in (0, 1)])

    rng = np.random.default_rng(1)
    boot = {f: np.zeros((B, 6)) for f in S}
    bthr = {f: np.zeros((B, 4)) for f in S}
    sizes = [len(H["A0"][i][1]) - 1 for i in (0, 1)]
    for b in range(B):
        draw = [rng.integers(0, n, n) for n in sizes]
        for f in S:
            ths = []
            for i in (0, 1):
                F, at, _ = H[f][i]
                rows = np.concatenate([np.arange(at[j], at[j + 1]) for j in draw[i]])
                ths.append(fast_calibrate(F["oz"][rows], F["o"][rows], F["og"][rows]))
            bthr[f][b] = (*ths[0], *ths[1])
            for i in (0, 1):
                boot[f][b] += fast_counts(H[f][i][2], *ths[1 - i])[draw[i]].sum(0)

    def ratio(a, i, j):
        return np.divide(a[..., i], a[..., j], out=np.full(a[..., i].shape, np.nan), where=a[..., j] > 0)

    def ci(x):
        x = x[np.isfinite(x)]
        return [float(v) for v in np.quantile(x, [.025, .975])]
    out = {"B": B, "formats": {}, "minus_A0": {}}
    for f in S:
        tot = perq[f].sum(0)
        out["formats"][f] = {"thresholds_cal_half": thr[f][0], "thresholds_rep_half": thr[f][1],
                             "counts": dict(zip(("ord_tp", "ord_plus", "ord_gold", "exp_tp", "exp_plus", "exp_gold"), tot.tolist())),
                             "t_ci": ci(bthr[f][:, 0]),
                             **{m: {"value": float(tot[i] / tot[j]), "ci": ci(ratio(boot[f], i, j))} for m, (i, j) in METRICS.items()}}
    for f in ct.NEW:
        r = out["minus_A0"][f] = {}
        for m, (i, j) in METRICS.items():
            d = ratio(boot[f], i, j) - ratio(boot["A0"], i, j)
            ok = d[np.isfinite(d)]
            p = min(1.0, 2 * min((ok <= 0).mean(), (ok >= 0).mean()))
            c = ci(d)
            r[m] = {"diff": out["formats"][f][m]["value"] - out["formats"]["A0"][m]["value"], "ci": c, "p": float(p),
                    "valid": int(len(ok)), "significant": bool((c[0] > 0 or c[1] < 0) and p < .05)}
        for lab, i in (("explored", 3), ("ordinary", 0)):
            d = perq[f][:, i] - perq["A0"][:, i]
            r[f"{lab}_correct_signflip"] = {"net": int(d.sum()), "q_better": int((d > 0).sum()), "q_worse": int((d < 0).sum()),
                                            "p": float(_paired_p(perq[f][:, i], perq["A0"][:, i]))}
    # threshold-free: rank of each explored right chunk among all judged chunks
    rank = {}
    for f, sc in S.items():
        rank[f] = np.array([1 + sum(sc[(int(q), c)] > sc[(int(q), g)] for c in r["ordinary"] + r["explored"])
                            for q, r in sets.items() for g in r["explored"] if g in r["gold"]])
        out["formats"][f]["explored_gold_rank"] = {"median": float(np.median(rank[f])), "mean": float(rank[f].mean()),
                                                  **{f"top{k}": int((rank[f] <= k).sum()) for k in (1, 5, 10, 20)},
                                                  "better_than_A0": int((rank[f] < rank["A0"]).sum()),
                                                  "worse_than_A0": int((rank[f] > rank["A0"]).sum())}
    json.dump(out, open(f"{FINAL}/bootstrap_recalibrated.json", "w"), indent=1)
    print("BOOT", json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
