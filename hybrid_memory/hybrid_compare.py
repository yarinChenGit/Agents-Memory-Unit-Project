"""
Is method A better than method B? Paired tests on results/<dataset>_perq.csv,
the same statistics as compare.py (paired bootstrap, 10,000 resamples, 95%
interval; sign-flip permutation test; exact McNemar), with the metrics read
from the file header and the question subsets taken from the `split` column.

Usage (cmd, from the project folder):
    python -m hybrid_memory.hybrid_compare results/locomo_perq.csv "A" "B"
    python -m hybrid_memory.hybrid_compare results/limit_small_perq.csv "A" "B"
    python -m hybrid_memory.hybrid_compare results/locomo_perq.csv list
    python -m hybrid_memory.hybrid_compare results/locomo_perq.csv main   (the standard comparisons)

McNemar uses hit@1 when the file has it; otherwise "all relevant documents
in the top k" for the smallest k (recall@2 = 1 on LIMIT). Values of methods
run with several seeds are averaged per question; McNemar uses the first seed.
Questions are treated as independent (on LoCoMo they are clustered by
conversation, so the intervals are somewhat too narrow).
"""
from __future__ import annotations

import csv
import sys

import numpy as np

from compare import N_RESAMPLES, mcnemar, paired_stats

MAIN = [("BM25 + dense + SNN (RRF) + rerank", "BM25 + dense (RRF) + rerank"),
        ("BM25 + dense + SNN (RRF)", "BM25 + dense (RRF)"),
        ("SNN population only", "dense"),
        ("SNN population only + rerank", "dense + rerank"),
        ("SNN all groups", "dense")]


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames
        metrics = [c for c in cols if c == "hit@1" or c.startswith("recall@")]
        data = {}
        for r in rd:
            d = data.setdefault(r["setting"], {}).setdefault(r["method"], {})
            d.setdefault(int(r["seed"]), {})[int(r["q"])] = (r["split"], *(float(r[m]) for m in metrics))
    return data, metrics


def compare(data, metrics, a_name, b_name):
    rng = np.random.default_rng(0)
    out = []
    for setting, methods in data.items():
        if a_name not in methods or b_name not in methods:
            print(f"\n{setting}: missing {[n for n in (a_name, b_name) if n not in methods]}")
            continue
        A, B = methods[a_name], methods[b_name]
        fa, fb = A[min(A)], B[min(B)]
        common = sorted(set(fa) & set(fb))
        split = np.array([fa[q][0] for q in common])
        print(f"\n=== {setting} ===\nA = {a_name} ({len(A)} seed(s))\nB = {b_name} ({len(B)} seed(s))")
        for label, mask in (("report questions (never used for tuning)", split == "report"),
                            ("tuning questions", split == "tune")):
            if not mask.any():
                continue
            print(f"  {label} ({int(mask.sum())})")
            print(f"  {'metric':10s} {'A':>7s} {'B':>7s} {'A - B':>8s}   {'95% interval':>18s} {'p':>7s}   verdict")
            for col, m in enumerate(metrics, start=1):
                a = np.mean([[s[q][col] for q in common] for s in A.values()], axis=0)[mask]
                b = np.mean([[s[q][col] for q in common] for s in B.values()], axis=0)[mask]
                d, lo, hi, p = paired_stats(a, b, rng)
                v = "A is better" if lo > 0 else "B is better" if hi < 0 else "tie (within the noise)"
                print(f"  {m:10s} {a.mean():7.3f} {b.mean():7.3f} {d:+8.3f}   [{lo:+.3f}, {hi:+.3f}] {p:7.3f}   {v}")
                out.append({"setting": setting, "subset": label.split()[0], "A": a_name, "B": b_name,
                            "metric": m, "A_mean": float(a.mean()), "B_mean": float(b.mean()),
                            "diff": float(d), "lo": float(lo), "hi": float(hi), "p": float(p)})
            a1 = np.array([fa[q][1] for q in common])[mask] >= 1 - 1e-9
            b1 = np.array([fb[q][1] for q in common])[mask] >= 1 - 1e-9
            oa, ob, p = mcnemar(a1.astype(int), b1.astype(int))
            what = "hit@1" if metrics[0] == "hit@1" else f"{metrics[0]} = 1"
            print(f"  McNemar on {what}: only A {oa}, only B {ob}, p = {p:.3f}")
    return out


if __name__ == "__main__":
    data, metrics = load(sys.argv[1])
    args = sys.argv[2:]
    if args[:1] == ["list"]:
        for s, ms in data.items():
            print(f"\n{s}:")
            for n, seeds in ms.items():
                print(f"  {n}   ({len(seeds)} seed(s))")
    elif args[:1] == ["main"]:
        import json, os
        res = []
        for a, b in MAIN:
            res += compare(data, metrics, a, b)
        out = os.path.splitext(sys.argv[1])[0] + "_tests.json"
        json.dump(res, open(out, "w"), indent=1)
        print(f"\nsaved {out}")
    else:
        compare(data, metrics, args[0], args[1])
