"""
Benchmark rerun with the new answering reranker, next to the old one.

    python -m hybrid_memory.rr_benchmark locomo | limit_small | limit

Same retrieval as hybrid_benchmark.main (tuned settings, SNN seeds 1-3, the
same nine reranked methods per setting); each method's shortlist is reranked
three ways:
  "+ rerank minilm6@<old>"   MiniLM-L6, the old depth (LoCoMo 30, LIMIT 100):
                             must reproduce the old results/<name>_perq.csv
  "+ rerank minilm6@20"      MiniLM-L6, depth 20 (isolates the shorter list)
  "+ rerank gte_mb@20"       gte-reranker-modernbert-base, depth 20 (the chosen model)
Scores come only from caches: the old MiniLM caches (read only, never
written: BenchReranker is used to load them, ensure()/flush() are never
called) and work*/rr_cache_gte_mb.npz. A missing pair stops the run.
Output: results/gte_mb/<name>_results.json and <name>_perq.csv (the same
format as hybrid_benchmark, so hybrid_compare works on it).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

from . import bench_data
from .bench_data import metric_names, metrics
from .hybrid_benchmark import RERANK_MAXLEN, aggregate, print_table, run_setting
from .rerank import BenchReranker
from .reranker_zoo import ZooCache

SEEDS = (1, 2, 3)
RERANKED = {"BM25", "dense", "BM25 + dense (RRF)", "BM25 + dense + SNN (RRF)", "SNN all groups",
            "SNN entity + word", "SNN entity only", "SNN population + concept", "SNN population only"}
OUT = "results/gte_mb"


def main(name):
    t0 = time.time()
    ds = bench_data.load(name)
    tuned_all = json.load(open(f"tuning/{name}.json"))
    mnames = metric_names(ds.ks)
    records, pending = [], []
    for sname, settings in ds.settings.items():
        tuned = tuned_all[sname if sname in tuned_all else next(iter(tuned_all))]
        run_setting(ds, sname, settings, tuned, SEEDS, records, pending)
    pending = [p for p in pending if p[1] in RERANKED]
    print(f"retrieval done, {len(pending):,} shortlists to rerank [{time.time() - t0:.0f}s]", flush=True)

    old = BenchReranker(ds.work, ds.chunks, ds.qs, max_length=RERANK_MAXLEN[name]).scores
    new = ZooCache(ds.work, ds.chunks, ds.qs, "gte_mb").scores
    d_old = ds.rerank_depth
    variants = ((f"minilm6@{d_old}", old, d_old), ("minilm6@20", old, 20), ("gte_mb@20", new, 20))
    for label, sc, depth in variants:
        miss = {(i, int(c)) for _, _, _, i, cand in pending for c in cand[:depth]} - sc.keys()
        print(f"{label}: {len(miss)} pairs missing from the cache", flush=True)
        if miss:
            raise SystemExit(f"{label}: {len(miss)} missing pairs - stopping (no CPU scoring)")
    for sname, mname, sd, i, cand in pending:
        s = next(x for x in ds.settings[sname] if i in x.gold)
        for label, sc, depth in variants:
            order = sorted(cand[:depth], key=lambda c: (-sc[(i, int(c))], c))
            records.append({"setting": sname, "method": f"{mname} + rerank {label}", "seed": sd, "q": i,
                            "conv": s.conv[i], "category": s.category[i], "split": s.split[i],
                            **metrics(order, s.gold[i], ds.ks), "top10": order[:10]})

    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for part, sel in (("report", "report"), ("tune", "tune"), ("all", None)):
        agg = aggregate([r for r in records if sel is None or r["split"] == sel], mnames)
        summary[part] = {f"{k[0]} | {k[1]}": v for k, v in agg.items()}
        if part == "report":
            print_table(f"{name}: REPORT questions", agg, mnames, ds.settings)
    summary["settings"] = tuned_all
    summary["seeds"] = list(SEEDS)
    summary["rerankers"] = {lab: depth for lab, _, depth in variants}
    json.dump(summary, open(f"{OUT}/{name}_results.json", "w"), indent=1)
    with open(f"{OUT}/{name}_perq.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["setting", "method", "seed", "q", "conv", "category", *mnames, "top10", "split"])
        for r in records:
            wr.writerow([r["setting"], r["method"], r["seed"], r["q"], r["conv"], r["category"],
                         *(f"{r[m]:.6g}" for m in mnames), " ".join(map(str, r["top10"])), r["split"]])
    print(f"saved {OUT}/{name}_results.json and {name}_perq.csv [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
