"""
Teacher choice on the cached tuning scores (no new scoring).

    python -m hybrid_memory.rr_teacher

Judged set per question = full shortlist: fused top 30 (LoCoMo, pooled memory)
or top 100 (LIMIT), plus the SNN's own top 10.

Reward rule (threshold only, no rank cut-offs):
  +1  every judged chunk whose score is above the threshold
  -1  every chunk in the SNN's top 10 whose score is below the threshold
Candidates:
  single model     raw score, one threshold
  AND team         +1 only if every member is above its own (single-model
                   calibrated) threshold; -1 only if every member is below its own
  MEAN team        per question, z-score each member over the judged set,
                   average the z-scores, one threshold
Calibration: one threshold shared by both datasets, maximising the mean of
the LoCoMo and LIMIT F0.5 (of the +1 rewards) on the calibration halves
(seed 0, the same halves as rr_choice). Everything is reported on the
reporting halves. Bootstrap (5,000, questions resampled within each dataset,
the same resamples for every candidate) against gte_mb alone.
"""
from __future__ import annotations

import json

import numpy as np

from . import bench_data
from .reranker_zoo import ZooCache
from .rr_choice import RES, _load_sl

SINGLES = ["minilm6", "minilm12", "mxbai_xs", "bge_base", "jina_v2", "gte_mb", "qwen06", "yuanbao06"]
TEAMS = [("gte_mb", "minilm12"), ("gte_mb", "yuanbao06"), ("gte_mb", "minilm12", "yuanbao06")]
DATA = (("locomo", "pooled"), ("limit", "limit"))


def f05(p, r):
    return 1.25 * p * r / (0.25 * p + r) if p + r > 0 else 0.0


def load():
    sl = _load_sl()
    data = {}
    for name, s in DATA:
        ds = bench_data.load(name)
        caches = {k: ZooCache(ds.work, ds.chunks, ds.qs, k) for k in SINGLES}
        rows = sl[(name, s)]
        qs = sorted(rows)
        rng = np.random.default_rng(0)
        cal = set(rng.choice(qs, len(qs) // 2, replace=False).tolist())
        items = []
        for q in qs:
            r = rows[q]
            judge = list(dict.fromkeys(r["fused"] + r["snn10"]))
            sc = {k: np.array([caches[k].scores[(q, c)] for c in judge]) for k in SINGLES}
            z = {k: (v - v.mean()) / (v.std() + 1e-9) for k, v in sc.items()}
            items.append({"q": q, "cal": q in cal, "gold": np.array([c in set(r["gold"]) for c in judge]),
                          "snn": np.array([c in set(r["snn10"]) for c in judge]), "raw": sc, "z": z})
        data[name] = items
    return data


def decisions(it, cand, thr):
    """(+1 mask, -1 mask) for one question"""
    kind, members = cand
    if kind == "single":
        s = it["raw"][members[0]]
        return s > thr, it["snn"] & (s < thr)
    if kind == "and":
        above = np.all([it["raw"][m] > thr[m] for m in members], axis=0)
        below = np.all([it["raw"][m] < thr[m] for m in members], axis=0)
        return above, it["snn"] & below
    s = np.mean([it["z"][m] for m in members], axis=0)
    return s > thr, it["snn"] & (s < thr)


def per_question(items, cand, thr):
    """arrays over questions: tp, n_plus, gold_in_judge, n_minus, minus_on_gold"""
    out = np.zeros((len(items), 5))
    for i, it in enumerate(items):
        pos, neg = decisions(it, cand, thr)
        out[i] = (np.sum(pos & it["gold"]), pos.sum(), it["gold"].sum(), neg.sum(), np.sum(neg & it["gold"]))
    return out


def summary(pq):
    tp, npl, g, nm, ng = pq.sum(0)
    p = tp / npl if npl else 0.0
    r = tp / g if g else 0.0
    return {"precision": p, "recall": r, "f05": f05(p, r), "correct_plus_per_q": tp / len(pq),
            "plus_per_q": npl / len(pq), "minus_per_q": nm / len(pq), "minus_on_gold": ng / nm if nm else 0.0}


def calibrate(data, cand, values):
    best, bt = -1.0, None
    for t in values:
        m = np.mean([summary(per_question([x for x in data[n] if x["cal"]], cand, t))["f05"] for n in data])
        if m > best:
            best, bt = m, float(t)
    return bt, best


def grid(data, key, field="raw"):
    v = np.concatenate([x[field][k] for n in data for x in data[n] if x["cal"] for k in key])
    return np.unique(np.quantile(v, np.linspace(0.0, 0.999, 300)))


def main():
    data = load()
    cands, thr = {}, {}
    for k in SINGLES:
        cands[k] = ("single", (k,))
        thr[k], _ = calibrate(data, cands[k], grid(data, [k]))
        print(f"  calibrated {k}: threshold {thr[k]:.3f}", flush=True)
    for t in TEAMS:
        a, m = "AND " + "+".join(t), "MEAN " + "+".join(t)
        cands[a] = ("and", t)
        thr[a] = {x: thr[x] for x in t}
        cands[m] = ("mean", t)
        zt = [x for x in t]
        vals = np.unique(np.quantile(np.concatenate(
            [np.mean([x["z"][k] for k in zt], axis=0) for n in data for x in data[n] if x["cal"]]),
            np.linspace(0.0, 0.999, 300)))
        thr[m], _ = calibrate(data, cands[m], vals)
        print(f"  calibrated {m}: z threshold {thr[m]:.3f}", flush=True)
    rep = {n: [x for x in data[n] if not x["cal"]] for n in data}
    pq = {c: {n: per_question(rep[n], cands[c], thr[c]) for n in data} for c in cands}
    res = {}
    rng = np.random.default_rng(1)
    boots = {n: rng.integers(0, len(rep[n]), (5000, len(rep[n]))) for n in data}

    def boot_f05(c):
        out = np.zeros(5000)
        for n in data:
            a = pq[c][n][boots[n]]                      # (B, nq, 5)
            s = a.sum(1)
            p = s[:, 0] / np.maximum(s[:, 1], 1)
            r = s[:, 0] / np.maximum(s[:, 2], 1)
            out += np.where(p + r > 0, 1.25 * p * r / (0.25 * p + r + 1e-12), 0) / len(data)
        return out

    def boot_stat(c, n, f):
        a = pq[c][n][boots[n]].sum(1)
        return f(a, len(rep[n]))

    base_f = boot_f05("gte_mb")
    for c in cands:
        row = {n: summary(pq[c][n]) for n in data}
        row["mean_f05"] = float(np.mean([row[n]["f05"] for n in data]))
        row["threshold"] = thr[c]
        d = boot_f05(c) - base_f
        row["mean_f05_vs_gte"] = [float(d.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))]
        for n in data:
            prec = lambda a, nq: a[:, 0] / np.maximum(a[:, 1], 1)
            cpq = lambda a, nq: a[:, 0] / nq
            for lab, f in (("precision", prec), ("correct_plus_per_q", cpq)):
                dd = boot_stat(c, n, f) - boot_stat("gte_mb", n, f)
                row[n][f"{lab}_vs_gte"] = [float(dd.mean()), float(np.quantile(dd, .025)), float(np.quantile(dd, .975))]
        res[c] = row
    json.dump(res, open(f"{RES}/teacher_choice.json", "w"), indent=1)
    for c, r in sorted(res.items(), key=lambda x: -x[1]["mean_f05"]):
        lo, li = r["locomo"], r["limit"]
        d = r["mean_f05_vs_gte"]
        print(f"{c:34s} meanF.5 {r['mean_f05']:.3f} vs gte {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}] | "
              f"LoCoMo P {lo['precision']:.3f} R {lo['recall']:.3f} ok+/q {lo['correct_plus_per_q']:.2f} +/q {lo['plus_per_q']:.2f} "
              f"-/q {lo['minus_per_q']:.2f} -gold {lo['minus_on_gold']:.3f} | LIMIT P {li['precision']:.3f} R {li['recall']:.3f} "
              f"ok+/q {li['correct_plus_per_q']:.2f} +/q {li['plus_per_q']:.2f} -/q {li['minus_per_q']:.2f} -gold {li['minus_on_gold']:.3f}")


if __name__ == "__main__":
    main()
