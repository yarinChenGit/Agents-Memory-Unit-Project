"""
Export the reranker pairs a benchmark still needs, for scoring elsewhere
(Google Colab), and merge the scores back.

    python -m hybrid_memory.export_pairs limit export      -> colab_rerank/  (upload this folder)
    python -m hybrid_memory.export_pairs limit merge PATH  (PATH = rerank_scores.npz from Colab)

export runs the benchmark's retrieval (same settings and seeds, so the same
pairs) and writes colab_rerank/:
  todo.npz       q, c         the (question index, chunk_id) pairs not yet cached
  check.npz      q, c, s      500 pairs already scored on this laptop (consistency check)
  texts.json     {"questions": {q: text}, "chunks": {c: text}} for every pair above
  colab_rerank.py             the script to run on Colab
merge checks the Colab scores against check.npz, then adds them to the cache.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np

from . import bench_data
from .hybrid_benchmark import RERANK_MAXLEN, run_setting
from .rerank import BenchReranker

OUT = "colab_rerank"


def export(name, seeds=3):
    ds = bench_data.load(name)
    tuned_all = json.load(open(f"tuning/{name}.json"))
    records, pending = [], []
    for sname, settings in ds.settings.items():
        tuned = tuned_all[sname if sname in tuned_all else next(iter(tuned_all))]
        run_setting(ds, sname, settings, tuned, tuple(range(1, seeds + 1)), records, pending)
    rr = BenchReranker(ds.work, ds.chunks, ds.qs, max_length=RERANK_MAXLEN[name])
    keys = sorted({(i, int(c)) for _, _, _, i, cand in pending for c in cand})
    todo = [k for k in keys if k not in rr.scores]
    have = [k for k in keys if k in rr.scores]
    rng = np.random.default_rng(0)
    check = [have[j] for j in rng.choice(len(have), min(500, len(have)), replace=False)] if have else []
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/todo.npz", q=np.array([k[0] for k in todo], np.int64), c=np.array([k[1] for k in todo], np.int64))
    np.savez(f"{OUT}/check.npz", q=np.array([k[0] for k in check], np.int64),
             c=np.array([k[1] for k in check], np.int64),
             s=np.array([rr.scores[k] for k in check], np.float32))
    allk = todo + check
    texts = {"questions": {str(q): ds.qs[q]["question"] for q in sorted({k[0] for k in allk})},
             "chunks": {str(c): ds.chunks[c]["text"] for c in sorted({k[1] for k in allk})},
             "model": rr.model_name, "max_length": rr.max_length}
    json.dump(texts, open(f"{OUT}/texts.json", "w", encoding="utf-8"))
    shutil.copyfile(os.path.join(os.path.dirname(__file__), "colab_rerank.py"), f"{OUT}/colab_rerank.py")
    print(f"{len(keys):,} pairs needed, {len(have):,} already cached, {len(todo):,} to score on Colab; "
          f"wrote {OUT}/ (todo.npz, check.npz, texts.json, colab_rerank.py)")


def merge(name, path):
    ds = bench_data.load(name)
    rr = BenchReranker(ds.work, ds.chunks, ds.qs, max_length=RERANK_MAXLEN[name])
    z = np.load(path)
    chk = np.load(f"{OUT}/check.npz")
    if "check_s" in z:
        d = np.abs(z["check_s"] - chk["s"])
        print(f"consistency check on {len(d)} pairs scored on both machines: max |diff| {d.max():.2e}, "
              f"mean {d.mean():.2e}")
        if d.max() > 1e-2:
            sys.exit("Colab scores differ from the laptop's: NOT merged (check the model / version / precision)")
    else:
        sys.exit("the Colab file has no consistency check: NOT merged")
    n0 = len(rr.scores)
    for q, c, s in zip(z["q"], z["c"], z["s"]):
        rr.scores.setdefault((int(q), int(c)), float(s))     # never overwrite laptop scores
    rr._save()
    print(f"merged: cache {n0:,} -> {len(rr.scores):,} pairs ({rr.path})")


if __name__ == "__main__":
    if sys.argv[2] == "export":
        export(sys.argv[1])
    else:
        merge(sys.argv[1], sys.argv[3])
