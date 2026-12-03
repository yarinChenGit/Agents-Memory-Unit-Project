"""
Significance tests and tables for the theta exploration.

Usage (cmd, from the project folder):
    python results/theta_0.2/theta_compare.py 0.2

For every dataset with results/theta_<theta>/<ds>_perq.csv, each theta-dependent
method at the new theta (A) is compared with the same method at the setting's
tuned theta (B, read from results/<ds>_perq.csv). Statistics as in
hybrid_memory/hybrid_compare.py (= compare.py): paired bootstrap (10,000
resamples, 95% interval) and sign-flip permutation p on per-question values
averaged over the 3 seeds; exact McNemar on seed 1 (hit@1 on LoCoMo, recall@2 = 1
on LIMIT). Report questions and tuning questions separately.

Writes results/theta_<theta>/theta_tests.json and theta_tables.md (tables list
every theta folder that exists, so the theta 0.4 run adds its column).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402

from compare import mcnemar, paired_stats  # noqa: E402

DATASETS = ("limit_small", "limit", "locomo")
TITLES = {"limit_small": "limit-small (46 documents, 800 report queries)",
          "limit": "full LIMIT (50,000 documents, 800 report queries)",
          "locomo": "LoCoMo (1,152 report questions, conversations 4-10)"}
SNN, PROPOSED, STANDARD = "SNN all groups", "BM25 + dense + SNN (RRF)", "BM25 + dense (RRF)"
METHODS = (SNN, PROPOSED, SNN + " + rerank", PROPOSED + " + rerank")


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        mcols = [c for c in rd.fieldnames if c == "hit@1" or c.startswith("recall@")]
        data = {}
        for r in rd:
            if r["method"] not in METHODS and r["method"] not in (STANDARD, STANDARD + " + rerank"):
                continue
            d = data.setdefault(r["setting"], {}).setdefault(r["method"], {})
            d.setdefault(int(r["seed"]), {})[int(r["q"])] = (r["split"], *(float(r[m]) for m in mcols))
    return data, mcols


def tests(theta):
    d = f"results/theta_{theta:g}"
    out = []
    for ds in DATASETS:
        path = f"{d}/{ds}_perq.csv"
        if not os.path.exists(path):
            continue
        new, mcols = load(path)
        old, _ = load(f"results/{ds}_perq.csv")
        tuned = json.load(open(f"tuning/{ds}.json"))
        for setting, methods in new.items():
            th0 = tuned.get(setting, next(iter(tuned.values())))["theta"]
            for m in METHODS:
                if m not in methods or m not in old.get(setting, {}):
                    continue
                A, B = methods[m], old[setting][m]
                fa, fb = A[min(A)], B[min(B)]
                qs = sorted(set(fa) & set(fb))
                split = np.array([fa[q][0] for q in qs])
                for subset in ("report", "tune"):
                    mask = split == subset
                    if not mask.any():
                        continue
                    rng = np.random.default_rng(0)
                    row = {"dataset": ds, "setting": setting, "method": m, "subset": subset,
                           "theta": theta, "theta_tuned": th0, "n": int(mask.sum()),
                           "seeds_A": len(A), "seeds_B": len(B)}
                    for col, mc in enumerate(mcols, start=1):
                        a = np.mean([[s[q][col] for q in qs] for s in A.values()], axis=0)[mask]
                        b = np.mean([[s[q][col] for q in qs] for s in B.values()], axis=0)[mask]
                        diff, lo, hi, p = paired_stats(a, b, rng)
                        row[mc] = {"A": float(a.mean()), "B": float(b.mean()), "diff": float(diff),
                                   "lo": float(lo), "hi": float(hi), "p": float(p),
                                   "questions_changed": int(np.sum(np.abs(a - b) > 1e-12))}
                    a1 = np.array([fa[q][1] for q in qs])[mask] >= 1 - 1e-9
                    b1 = np.array([fb[q][1] for q in qs])[mask] >= 1 - 1e-9
                    oa, ob, p = mcnemar(a1.astype(int), b1.astype(int))
                    row["mcnemar"] = {"on": "hit@1" if mcols[0] == "hit@1" else f"{mcols[0]} = 1",
                                      "only_new": oa, "only_tuned": ob, "p": float(p)}
                    out.append(row)
    json.dump(out, open(f"{d}/theta_tests.json", "w"), indent=1)
    return out


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def tables(theta, test_rows):
    d = f"results/theta_{theta:g}"
    others = sorted(float(os.path.basename(x).split("_", 1)[1]) for x in glob.glob("results/theta_*")
                    if os.path.isdir(x))
    L = []
    for ds in DATASETS:
        if not os.path.exists(f"{d}/{ds}_results.json"):
            continue
        main = json.load(open(f"results/{ds}_results.json"))
        tuned = main["settings"]
        runs = {t: json.load(open(f"results/theta_{t:g}/{ds}_results.json")) for t in others
                if os.path.exists(f"results/theta_{t:g}/{ds}_results.json")}
        mcols = ["hit@1", "recall@5", "recall@10"] if ds == "locomo" else ["recall@2", "recall@10", "recall@100"]
        L.append(f"### {TITLES[ds]}\n")
        for setting in (["per_conversation", "pooled"] if ds == "locomo" else ["limit"]):
            th0 = tuned.get(setting, next(iter(tuned.values())))["theta"]
            cols = sorted({*runs, th0})
            if ds == "locomo":
                L.append(f"**{setting.replace('_', ' ')}** (tuned θ = {th0:g})\n")
            hdr = "| method | θ | " + " | ".join(mcols) + " |"
            L += [hdr, "|" + "---|" * (len(mcols) + 2)]
            for m in METHODS:
                for t in cols:
                    src = main["report"] if t == th0 else runs[t]["report"]
                    v = src.get(f"{setting} | {m}")
                    if v is None:
                        continue
                    tag = f"**{t:g} (tuned)**" if t == th0 else f"{t:g}"
                    L.append(f"| {m} | {tag} | " + " | ".join(f"{v[c]:.3f} ± {v[c + '_std']:.3f}" for c in mcols) + " |")
            for m in (STANDARD, STANDARD + " + rerank"):
                v = main["report"].get(f"{setting} | {m}")
                if v:
                    L.append(f"| {m} (reference, no SNN) | – | " + " | ".join(f"{v[c]:.3f}" for c in mcols) + " |")
            L.append("")
            # firing
            L += ["| θ | address neurons above θ, mean (median) | listed (fired before the inhibition stop), mean "
                  "| list length set by the inhibition, not θ |", "|---|---|---|---|"]
            fr = {}
            for t, r in runs.items():
                f = r["report_firing"][setting]
                fr[t] = (f["mean_above_new"], f["median_above_new"], f["mean_fired_new"], f["share_inhibition_new"])
                fr[f["theta_tuned"]] = (f["mean_above_tuned"], f["median_above_tuned"], f["mean_fired_tuned"],
                                        f["share_inhibition_tuned"])
            topk = next(iter(runs.values()))["report_firing"][setting]["top_k"]
            for t in sorted(fr):
                a, med, n, sh = fr[t]
                tag = f"**{t:g} (tuned)**" if t == th0 else f"{t:g}"
                L.append(f"| {tag} | {a:,.1f} ({med:,.0f}) | {n:.1f} of max {topk} | {100 * sh:.1f}% |")
            L.append("")
            # tests
            rows = [r for r in test_rows if r["dataset"] == ds and r["setting"] == setting and r["subset"] == "report"]
            if rows:
                L += [f"Significance, θ {theta:g} vs tuned θ {th0:g} (report questions; A − B, 95% interval, p):", "",
                      "| method | " + " | ".join(mcols) + " | McNemar (" + rows[0]["mcnemar"]["on"] + ") |",
                      "|" + "---|" * (len(mcols) + 2)]
                for r in rows:
                    cells = []
                    for c in mcols:
                        x = r[c]
                        cells.append(f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] p {fmt_p(x['p'])}")
                    mc = r["mcnemar"]
                    L.append(f"| {r['method']} | " + " | ".join(cells) +
                             f" | only θ {theta:g}: {mc['only_new']}, only tuned: {mc['only_tuned']}, p {fmt_p(mc['p'])} |")
                L.append("")
    txt = "\n".join(L)
    open(f"{d}/theta_tables.md", "w", encoding="utf-8").write(txt + "\n")
    return txt


if __name__ == "__main__":
    th = float(sys.argv[1])
    rows = tests(th)
    print(tables(th, rows))
