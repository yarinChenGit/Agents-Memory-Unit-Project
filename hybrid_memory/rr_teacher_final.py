"""
Final teacher rule: z-scored gte_mb alone, with a raw floor for +1 and a
separate, capped -1 threshold. Cached tuning scores only.

    python -m hybrid_memory.rr_teacher_final

Per question, z = gte_mb raw score z-scored over the judged set (fused top 30
/ top 100 plus the SNN's top 10).
  +1  z > T_POS and raw > FLOOR
  -1  SNN-top-10 chunk with z < T_NEG; at most NEG_CAP per question, the
      lowest-z picks first; never a chunk that got +1
Calibration (calibration halves, one value shared by both datasets):
  T_POS  = 2.88, the z threshold already calibrated (rr_teacher, F0.5)
  FLOOR  maximises the mean F0.5 of the +1s over LoCoMo and LIMIT, given T_POS
  T_NEG  the highest z threshold whose -1s hit evidence on at most NEG_MAX_GOLD
         of -1s in EACH dataset's calibration half (= as many -1s as possible
         within the evidence target)
Reported on the reporting halves, with and without the floor.
"""
from __future__ import annotations

import json

import numpy as np

from .rr_choice import RES
from .rr_teacher import f05, load

KEY = "gte_mb"
NEG_CAP = 3
NEG_MAX_GOLD = 0.015


def rewards(it, t_pos, floor, t_neg, cap=NEG_CAP):
    z, raw = it["z"][KEY], it["raw"][KEY]
    pos = (z > t_pos) & (raw > floor)
    cand = np.where(it["snn"] & (z < t_neg) & ~pos)[0]
    neg = np.zeros_like(pos)
    neg[cand[np.argsort(z[cand], kind="stable")][:cap]] = True
    return pos, neg


def measure(items, t_pos, floor, t_neg):
    a = np.zeros(6)
    for it in items:
        pos, neg = rewards(it, t_pos, floor, t_neg)
        g = it["gold"]
        a += (np.sum(pos & g), pos.sum(), g.sum(), neg.sum(), np.sum(neg & g), 1)
    tp, npl, ng, nm, nmg, nq = a
    p = tp / npl if npl else 0.0
    r = tp / ng if ng else 0.0
    return {"precision": p, "recall": r, "f05": f05(p, r), "correct_plus_per_q": tp / nq, "plus_per_q": npl / nq,
            "minus_per_q": nm / nq, "minus_on_gold": nmg / nm if nm else 0.0, "n_minus": int(nm),
            "correct_plus_per_minus": tp / nm if nm else float("inf")}


def main():
    data = load()
    cal = {n: [x for x in data[n] if x["cal"]] for n in data}
    rep = {n: [x for x in data[n] if not x["cal"]] for n in data}
    t_pos = json.load(open(f"{RES}/teacher_zsingle_diagnostic.json"))[f"z {KEY}"]["threshold"]
    raws = np.concatenate([x["raw"][KEY] for n in cal for x in cal[n]])
    best, floor = -1.0, -np.inf
    for f in np.concatenate([[-np.inf], np.unique(np.quantile(raws, np.linspace(0, 0.999, 400)))]):
        m = np.mean([measure(cal[n], t_pos, f, -np.inf)["f05"] for n in cal])
        if m > best + 1e-12:
            best, floor = m, float(f)
    zs = np.concatenate([x["z"][KEY][x["snn"]] for n in cal for x in cal[n]])
    t_neg = -np.inf
    for t in np.unique(np.quantile(zs, np.linspace(0, 1, 400))):
        if all(measure(cal[n], t_pos, floor, t)["minus_on_gold"] <= NEG_MAX_GOLD for n in cal):
            t_neg = max(t_neg, float(t))
    out = {"t_pos": t_pos, "floor": floor, "t_neg": t_neg, "neg_cap": NEG_CAP, "neg_max_gold": NEG_MAX_GOLD,
           "floor_cal_mean_f05": best}
    print(f"T_POS z {t_pos:.3f}, FLOOR raw {floor:.3f}, T_NEG z {t_neg:.3f} (cap {NEG_CAP})")
    for n in rep:
        nofloor = measure(rep[n], t_pos, -np.inf, t_neg)
        withf = measure(rep[n], t_pos, floor, t_neg)
        out[n] = {"without_floor": nofloor, "with_floor": withf}
        for lab, m in (("without floor", nofloor), ("with floor", withf)):
            print(f"  {n:6s} {lab:13s}: P {m['precision']:.3f} R {m['recall']:.3f} correct+1/q {m['correct_plus_per_q']:.2f} "
                  f"+1/q {m['plus_per_q']:.2f} | -1/q {m['minus_per_q']:.2f} on evidence {m['minus_on_gold']:.3f} "
                  f"(n {m['n_minus']}) | correct+1 per -1 {m['correct_plus_per_minus']:.2f}")
        # questions with no gold in the judged set: how many +1s they still get
        empty = [x for x in rep[n] if not x["gold"].any()]
        for lab, f in (("without floor", -np.inf), ("with floor", floor)):
            k = sum(rewards(x, t_pos, f, t_neg)[0].sum() for x in empty)
            out[n][f"plus_on_no_gold_questions_{lab.replace(' ', '_')}"] = [int(k), len(empty)]
            print(f"     {lab}: {k} +1s on the {len(empty)} reporting questions with no evidence in the shortlist")
    json.dump(out, open(f"{RES}/teacher_final.json", "w"), indent=1)


if __name__ == "__main__":
    main()
