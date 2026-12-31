"""
Laptop time of one whole question through MemoryUnit: question in, ranked chunks out.

    python -u -m hybrid_memory.unit_speed      # run alone, on the charger; a few minutes

The 12 tuning questions of context_speed.py, pooled memory (5,882 chunks), SNN seed 1, the
tuned settings, learning off. Each question is asked once: at most 12 x 40 = 480 real
pairs, approved by the user outside the live-scoring budget; live_budget.json is not touched.
Parts: embedding the question (BGE-large), the three searches, reranking (gte_mb, A0+A3),
the rest (merge, reading the texts, building the hits). Loading the models and building
the memory are not in the time. The warm-up uses invented text.
Output: results/context_rerank/unit_speed.json (blocks a second run).
"""
from __future__ import annotations

import json
import os
import tempfile
import time

import numpy as np
import psutil

from .context_retime import Counter, keep_awake, power_mode, preflight, save, wrong_now
from .context_speed import LIMIT_S, RESULT as FIRST, warm_up

OUT, MAX_PAIRS = "results/context_rerank/unit_speed.json", 480
PREFIX = "Represent this sentence for searching relevant passages: "


def main(out=OUT):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    preflight(out)
    keep_awake()
    from .bonus_test import cached, ranked, world
    from .context_text import ContextText
    from .hybrid_benchmark import snn_kwargs
    from .memory_unit import MemoryUnit
    ds, _, top, _ = world()
    top, S, ctx = top[0], cached(ds), ContextText(ds.chunks)
    qs = [r["q"] for r in json.load(open(FIRST))["per_question"]]
    assert len(set(qs)) == 12 and all(ds.qs[q]["conv"] <= 2 for q in qs)
    tuned = json.load(open("tuning/locomo.json"))["pooled"]
    ids = list(map(int, ds.settings["pooled"][0].chunk_ids))
    rows = [dict(chunk_id=c, file_path=f"conv_{x['conv']}.txt", start_byte=10 * c, end_byte=10 * c + 5, section=x["dia_id"],
                 file_hash="h", text=x["text"], date=ctx.date[c], session=x["dia_id"].split(":")[0]) for c in ids for x in [ds.chunks[c]]]

    from sentence_transformers import SentenceTransformer
    import torch
    bge = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cpu")
    embed = lambda texts, is_query: bge.encode([PREFIX * is_query + t for t in texts], normalize_embeddings=True, show_progress_bar=False)
    sec = {}

    def timed(name, fn):
        def run(*a, **k):
            t = time.perf_counter()
            r = fn(*a, **k)
            sec[name] = sec.get(name, 0.0) + time.perf_counter() - t
            return r
        return run

    with tempfile.TemporaryDirectory() as folder:
        mu = MemoryUnit(folder, ds.X.shape[1], embed_fn=timed("embedding", embed), snn_params=snn_kwargs(tuned), n_each=ds.n_each, seed=1,
                        bm25_params={"k1": tuned["bm25_k1"], "b": tuned["bm25_b"]}, rrf_weights=tuned["rrf_weights"])
        assert not mu.learning
        mu.add_chunks(rows, ds.X[ids])
        scorer = mu.reranker._model()
        count = Counter(scorer.model)
        warm_up(scorer)
        for i in range(3):                               # searches and embedder, no pair is scored
            text = f"What did Robin repair in week {i}?"
            mu.retrieve_lists(text, embed([text], True)[0])
        mu.retrieve_lists = timed("searches", mu.retrieve_lists)
        mu.reranker.score = timed("reranking", mu.reranker.score)
        count.kind, res_rows, trouble = "real", [], []
        psutil.cpu_percent()
        for q in qs:
            assert count.n["real"] + 40 <= MAX_PAIRS
            sec.clear()
            t = time.perf_counter()
            r = mu.query(ds.qs[q]["question"])
            total = time.perf_counter() - t
            part = {k: sec[k] for k in ("embedding", "searches", "reranking")}
            c20 = list(r.scores)
            res_rows.append({"q": q, "conv": ds.qs[q]["conv"], "total": total, **part, "rest": total - sum(part.values()),
                             "same_top20_as_saved": sorted(c20) == sorted(top[q]),
                             "same_top10_as_saved": [h.chunk_id for h in r.hits] == ranked(top[q], {c: S["A0"][q, c] for c in top[q]}, {c: S["A3"][q, c] for c in top[q]})[:10],
                             "max_abs_diff_A0": max((abs(v - S["A0"][q, c]) for c, v in r.scores.items() if (q, c) in S["A0"]), default=None)})
            trouble += [f"after question {q}: {w}" for w in wrong_now()]
        load = psutil.cpu_percent()
        n = dict(count.n)
        mu.store.con.close()
    stat = lambda k: {"average": float(np.mean([r[k] for r in res_rows])), "median": float(np.median([r[k] for r in res_rows])), "slowest": max(r[k] for r in res_rows)}
    res = {"what": "one whole question through MemoryUnit on the laptop (CPU), default settings, learning off, pooled LoCoMo memory of 5,882 chunks",
           "not_included": "loading the models, building the memory", "seconds_per_question": {k: stat(k) for k in ("total", "embedding", "searches", "reranking", "rest")},
           "limit_s": LIMIT_S, "average_within_limit": stat("total")["average"] <= LIMIT_S, "questions_over_limit": [r["q"] for r in res_rows if r["total"] > LIMIT_S],
           "pairs_through_model": n, "budget": "up to 480 pairs approved by the user outside the live-scoring budget", "same_top10": sum(r["same_top10_as_saved"] for r in res_rows),
           "same_top20": sum(r["same_top20_as_saved"] for r in res_rows), "threads": torch.get_num_threads(), "power_mode": power_mode(), "cpu_load_percent_during": load,
           "trouble_during_run": trouble, "per_question": res_rows, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    save(res, out, new=True)
    print(json.dumps({k: v for k, v in res.items() if k != "per_question"}, indent=1))


if __name__ == "__main__":
    main()
