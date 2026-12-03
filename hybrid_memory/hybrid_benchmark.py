"""
Hybrid memory benchmark: BM25, dense, SNN (+ ablations), BM25 + dense,
BM25 + dense + SNN, each with and without the cross-encoder reranker.

Usage (cmd, from the project folder):
    python -m hybrid_memory.hybrid_benchmark limit_small
    python -m hybrid_memory.hybrid_benchmark locomo
    python -m hybrid_memory.hybrid_benchmark limit
  options:  seeds=3   norerank   dry   (dry: count the reranker pairs, then stop)
            rerank=main  (rerank only BM25, dense, BM25 + dense, the proposed system,
                          SNN all groups and SNN population only; SNN rows on seed 1)

Settings come from tuning/<dataset>.json (made by tune_snn on tuning questions
only). Everything random (the SNN's projection and k-means) runs with seeds
1..S; BM25, dense and BM25 + dense run once (seed 0).

Reranker scores are cached on disk and saved after every block of 2,048
pairs, so an interrupted run resumes where it stopped (LoCoMo reuses the
existing cache, keyed by (question index, chunk_id = global chunk index)).

Writes results/<dataset>_results.json and results/<dataset>_perq.csv (one
row per question, method and seed; same columns as locomo_perq_*.csv, with
the dataset's metrics).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np

from . import bench_data
from .bench_data import metric_names, metrics
from .fusion import rrf
from .rerank import BenchReranker
from .retrievers import ABLATIONS, bm25_for, dense_for, snn_for

RERANK_MAXLEN = {"locomo": 256, "limit_small": 512, "limit": 512}

ABLATION_THETA = 1e-3
DEFAULT_GAINS = {"entity": 1.0, "concept": 0.3, "population": 1.0, "word": 1.0}
PROPOSED = "BM25 + dense + SNN (RRF)"
STANDARD = "BM25 + dense (RRF)"


def snn_kwargs(t):
    return {k: t[k] for k in ("n_pop", "pop_k", "group_norm", "ent_norm_power", "gains", "theta")}


def run_setting(ds, sname, settings, tuned, seeds, records, pending):
    depth, ks = ds.n_each, ds.ks
    w = tuned["rrf_weights"]
    for s in settings:
        t0 = time.time()
        bm = bm25_for(ds, s, tuned["bm25_k1"], tuned["bm25_b"])
        de = dense_for(ds, s)
        base = {}
        for i in s.q_index:
            bl = [c for c, _ in bm.search(ds.qs[i]["question"], depth)]
            dl = [c for c, _ in de.search(ds.Q[i], depth)]
            base[i] = {"BM25": bl, "dense": dl,
                       STANDARD: [c for c, _ in rrf([bl, dl], weights=[w["bm25"], w["dense"]],
                                                    top=ds.rerank_depth)]}
        for seed in seeds:
            snn = snn_for(ds, s, seed=seed, **snn_kwargs(tuned))
            for i in s.q_index:
                lists = dict(base[i]) if seed == seeds[0] else {}
                text, emb = ds.qs[i]["question"], ds.Q[i]
                for name, groups in ABLATIONS.items():
                    if groups is None:              # the SNN as used in the system: tuned theta and gains
                        lists[name] = [c for c, _ in snn.retrieve(text, emb, top_k=depth)]
                        continue
                    # ablations: full firing order (theta 1e-3) and every listed group switched on
                    # (a group tuned to gain 0 gets the default gain)
                    tuned_gains, tuned_theta = dict(snn.gains), snn.theta
                    snn.theta = ABLATION_THETA
                    snn.gains = {g: (v if v > 0 else DEFAULT_GAINS[g]) for g, v in tuned_gains.items()}
                    lists[name] = [c for c, _ in snn.retrieve(text, emb, top_k=depth, groups=groups)]
                    snn.gains, snn.theta = tuned_gains, tuned_theta
                lists[PROPOSED] = [c for c, _ in rrf([base[i]["BM25"], base[i]["dense"], lists["SNN all groups"]],
                                                     weights=[w["bm25"], w["dense"], w["snn"]],
                                                     top=ds.rerank_depth)]
                for name, ranked in lists.items():
                    sd = 0 if name in base[i] else seed
                    rec = {"setting": sname, "method": name, "seed": sd, "q": i, "conv": s.conv[i],
                           "category": s.category[i], "split": s.split[i],
                           **metrics(ranked, s.gold[i], ks), "top10": ranked[:10]}
                    records.append(rec)
                    pending.append((sname, name, sd, i, ranked[:ds.rerank_depth]))
        print(f"  {sname} {s.name}: {len(s.chunk_ids)} chunks, {len(s.q_index)} questions, "
              f"{len(seeds)} SNN seeds [{time.time() - t0:.0f}s]", flush=True)


def aggregate(records, mnames):
    by = {}
    for r in records:
        by.setdefault((r["setting"], r["method"]), {}).setdefault(r["seed"], []).append(r)
    out = {}
    for key, per_seed in by.items():
        row = {"n": len(next(iter(per_seed.values()))), "seeds": len(per_seed)}
        for m in mnames:
            vals = [float(np.mean([r[m] for r in rs])) for rs in per_seed.values()]
            row[m] = float(np.mean(vals))
            row[m + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[key] = row
    return out


def print_table(title, agg, mnames, settings):
    print(f"\n{title}")
    for sname in settings:
        rows = [(k[1], v) for k, v in agg.items() if k[0] == sname]
        if not rows:
            continue
        print(f"  [{sname}]  n = {rows[0][1]['n']} questions")
        print(f"  {'method':42s} " + " ".join(f"{m:>16s}" for m in mnames))
        for name, v in sorted(rows, key=lambda x: (x[0].endswith("+ rerank"), x[0])):
            cells = []
            for m in mnames:
                c = f"{v[m]:.3f}"
                if v["seeds"] > 1:
                    c += f"+-{v[m + '_std']:.3f}"
                cells.append(f"{c:>16s}")
            print(f"  {name:42s} " + " ".join(cells))


MAIN_RERANK = {"BM25", "dense", STANDARD, PROPOSED, "SNN all groups", "SNN population only"}


def main(name, seeds=3, rerank=True, dry=False, rerank_rows="all"):
    ds = bench_data.load(name)
    tuned_all = json.load(open(f"tuning/{name}.json"))
    seed_list = tuple(range(1, seeds + 1))
    mnames = metric_names(ds.ks)
    records, pending = [], []
    t0 = time.time()
    for sname, settings in ds.settings.items():
        tuned = tuned_all[sname if sname in tuned_all else next(iter(tuned_all))]
        print(f"{name} / {sname}: settings {json.dumps(tuned)}", flush=True)
        run_setting(ds, sname, settings, tuned, seed_list, records, pending)
    print(f"retrieval done [{time.time() - t0:.0f}s]", flush=True)

    if dry:
        sub = [p for p in pending if p[1] in MAIN_RERANK and p[2] in (0, seed_list[0])]
        for label, pp in (("rerank=all ", pending), ("rerank=main", sub)):
            k = {(i, int(c)) for _, _, _, i, cand in pp for c in cand}
            print(f"{label}: {len(k):,} distinct pairs (about {len(k) / 55 / 60:.0f} min at 55 pairs/s "
                  f"if none are cached)", flush=True)
    if rerank and rerank_rows == "main":       # budget mode: main rows only, SNN rows on seed 1 only
        pending = [p for p in pending if p[1] in MAIN_RERANK and p[2] in (0, seed_list[0])]
        print("reranking only the main rows (SNN rows: first seed only)", flush=True)
    if rerank:
        rr = BenchReranker(ds.work, ds.chunks, ds.qs, max_length=RERANK_MAXLEN[name])
        keys = sorted({(i, int(c)) for _, _, _, i, cand in pending for c in cand})
        new = [k for k in keys if k not in rr.scores]
        print(f"reranker: {len(keys):,} distinct pairs, {len(new):,} not yet cached "
              f"(about {len(new) / 55 / 60:.0f} min at 55 pairs/s)", flush=True)
        if dry:
            return
        rr.ensure(keys)
        rr.flush()
        for sname, mname, sd, i, cand in pending:
            s = next(x for x in ds.settings[sname] if i in x.gold)
            order = sorted(cand, key=lambda c: (-rr.scores[(i, int(c))], c))
            records.append({"setting": sname, "method": mname + " + rerank", "seed": sd, "q": i,
                            "conv": s.conv[i], "category": s.category[i], "split": s.split[i],
                            **metrics(order, s.gold[i], ds.ks), "top10": order[:10]})

    os.makedirs("results", exist_ok=True)
    summary = {}
    for part, sel in (("report", "report"), ("tune", "tune"), ("all", None)):
        agg = aggregate([r for r in records if sel is None or r["split"] == sel], mnames)
        summary[part] = {f"{k[0]} | {k[1]}": v for k, v in agg.items()}
        label = {"report": "REPORT questions (never used for tuning)",
                 "tune": "TUNING questions (used to choose the settings)",
                 "all": "ALL questions"}[part]
        print_table(f"{name}: {label}", agg, mnames, ds.settings)
    summary["settings"] = tuned_all
    summary["seeds"] = seeds
    json.dump(summary, open(f"results/{name}_results.json", "w"), indent=1)
    with open(f"results/{name}_perq.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["setting", "method", "seed", "q", "conv", "category", *mnames, "top10", "split"])
        for r in records:
            wr.writerow([r["setting"], r["method"], r["seed"], r["q"], r["conv"], r["category"],
                         *(f"{r[m]:.6g}" for m in mnames), " ".join(map(str, r["top10"])), r["split"]])
    print(f"\nsaved results/{name}_results.json and results/{name}_perq.csv [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    args = sys.argv[2:]
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    main(sys.argv[1], seeds=int(opts.get("seeds", 3)), rerank="norerank" not in args, dry="dry" in args,
         rerank_rows=opts.get("rerank", "all"))
