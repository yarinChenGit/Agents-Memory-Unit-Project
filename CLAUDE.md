**Start here:** read `docs/handbook/00_START_HERE.md` first, then the working rules in `docs/handbook/04_OPEN_ITEMS_AND_RULES.md`, before running or changing anything; where this file and the handbook disagree, the handbook is newer.

# Agent Long-Term Memory Project: memory unit for an LLM agent (hybrid SNN retrieval)

Research project: a brain-style associative memory as the retrieval memory of an LLM agent.
It stores chunks (conversation turns) and returns the few relevant chunk IDs for a question.
Current system: BM25 + dense + feature-neuron SNN (`hybrid_memory/`), merged by RRF, top 20 reranked by gte_mb (A0+A3).
The first phase was TPAM (Frady & Sommer 2019, arXiv:1901.07718); it is history, kept as a reference.
The code is the ground truth. The old briefs and the TPAM summary PDF were removed on purpose: do not restore them.

## Current state (December 2026; details and sources in the handbook)
- System, teacher and learning rules, full code map: `docs/handbook/01_SYSTEM.md`.
- Results, and which are superseded: `02_RESULTS.md`. Every "+ rerank" and learning number from the MiniLM era is superseded.
- Reranker and teacher: gte_mb replaced MiniLM-L6. Since 24 December `MemoryUnit` reranks the top 20 with gte_mb and
  A0+A3 by default (chunk alone + chunk with date and previous turn) and has the new teacher rule; learning is off by
  default. `reranker="minilm"` = the old system. The old benchmark scripts still use MiniLM.
- Stream learning: the SNN's own list improves, the final answer does not yet. What runs or waits: `docs/STATUS.md`.
- Decisions and dropped ideas: `03_HISTORY_AND_DECISIONS.md`. Terms and conversation numbering: `05_GLOSSARY.md`.
- Live scoring: 300 pairs in total across all runs, enforced by `hybrid_memory/live_budget.py` (count in
  `results/live_budget.json`). When it stops a run, ask the user; never reset the count or raise the limit yourself.

## Code map: TPAM phase and data preparation (root; `Embed_modeles/` = older snapshots v1/V2/V3)
- `tpam_memory.py`: `TPAMMemory` (sparse phasor keys K=20 of N, `_prep` centring, ridge index
  `R=(XnXnᵀ+λI)⁻¹Xn` cached by data fingerprint, factored `cue = S@(R@prep(q))`, dense softmax
  attractor `_project` over top-64, `settle`, `rank`, `spread` through link matrix L), `ShardedTPAM` (negative result).
- `locomo_benchmark.py`: loaders, baselines (cosine, cosine+neighbours, centred cosine, `ridge_limit_ranker`
  = unlimited-neuron ceiling, TF-IDF, `rrf` k=60), `tpam_ranker`, `Reranker` (disk cache), `evaluate`,
  `report`, `method_builder`, `main`, `tune` (per-conv AND pooled), `tune_pooled` (`ridges=` `links=`, judged after rerank).
- `compare.py`: paired bootstrap / sign-flip permutation / McNemar on `work/locomo_perq_*.csv` (newest by mtime).
- `Embed_modeles/embed_model.py`: embeds `work/texts.json` → `work/emb.f32` (BGE-large default, BGE query prefix).
- `Embed_modeles/V2/prepare_locomo.py`: `locomo10.json` → chunks/questions/texts. `Embed_modeles/v1/embed_bge.py`: old BGE-small.
- `snn_memory.py` (root): the original draft of the feature-neuron SNN, kept unchanged; the working version is
  `hybrid_memory/snn_memory.py`.
- NOT present (named in the old briefs): `capacity_experiment.py`, `demo_agent_memory.py`, `make_report.py`,
  `embed.mjs`, `llm_judge.py`.
- Rules from the user: Don't change existing files or results without my approval; first say which file and why.
  TPAM is not rerun (reference rows only, from existing results).

## TPAM retrieval path (history; the current path is in the handbook, 01 §2)
`tpam_ranker` builds `TPAMMemory(dense, ridge, seed)`, `add(X)`, optional `link_sequence(g, session labels)`.
`rank(q)`: `u = S(R·prep(q))` → `settle` (first step softmax over raw cue overlaps, then k-WTA loop) → winner
first if overlap ≥ 0.9 → rest by `cue_scores(spread(u)) = |Sᴴu|/K`. Note: the magnitude means TPAM ranks by
|ridge score| (anti-matches count), while `ridge_limit_ranker` ranks by the signed score.
Around it: `rrf(tpam, tfidf)` top 30 → cross-encoder `ms-marco-MiniLM-L-6-v2` → top 10.

## Data (`work/`)
- `chunks.json` 5,882 turns {conv 0–9, dia_id "D3:5", text "Speaker: text [shares a photo: …]"}.
- `questions.json` 1,536 {conv, question, evidence [dia_id], category 1–4}; cat 5 dropped. 1,535 scored
  (q 1447 has evidence "D30:05" = zero-padded, not found; q 441, 921 lose one evidence turn each).
- `texts.json` = chunk texts then questions. `emb.f32` float32 7,418×1,024 (= `emb_bge-large-en-v1.5.f32`).
- `rerank_cache_<model>.npz` keyed (question idx, global chunk idx); validated only by counts.
- conv indices are 0-based: "conversations 1–3" = conv 0,1,2 (383 tuning questions); held-out = conv ≥ 3.

## Commands (Windows, project root; Python 3.9)
```
python locomo_benchmark.py work quick new            # sanity check, conversation 1 only, writes nothing
python locomo_benchmark.py work new rerank ridge=3 link=0.3 coslink=0 ridge_pooled=100 link_pooled=0 coslink_pooled=0 seeds=5
python locomo_benchmark.py work tune                 # conv 1-3 only, no rerank
python compare.py work best | list | "A" "B"
```
Result filename tag omits coslink and reranker model: runs differing only in those overwrite each other.

## TPAM results (history, MiniLM reranker; BGE-large, 8,000 neurons, ridge 3, links 0.3, rerank top 30)
Per conv: TPAM+links+TF-IDF+rerank hit@1 .534 R@5 .687 R@10 .751 vs cosine+TF-IDF+rerank .530/.675/.744.
Pooled: .511/.640/.688 vs .522/.664/.726. Five seeds: only significant edge = per-conv R@5 +0.011 (links).
Pooled 64k neurons: ties on hit@1/R@5, cosine better on R@10. Index ceiling pooled R@10 .644 vs cosine .649:
single-embedding input + linear index = cannot beat the embedding. This is why the hybrid was built.

## Hybrid memory unit, base modules (`hybrid_memory/`, tests in `tests/`, deps in `requirements.txt`)
- `chunk_store` (SQLite pointer table, permanent chunk_id), `prepare_sources` (sources/, stores/, work_limit*/),
  `embedding_store`, `bm25` (own Okapi, k1 .9 b .4), `dense` (float64, = cosine_ranker), `snn_memory`
  (FeatureSNNMemory, fixes 1-7 in its docstring), `fusion` (RRF), `rerank` (ContextReranker = default of MemoryUnit; BenchReranker, MiniLM: LoCoMo cache reused,
  LIMIT max_length 512 own cache; saves every 2,048 pairs, retries if OneDrive locks the file), `reward`, `memory_unit`.
- Newer modules (`reranker_zoo`, `rr_*`, `plastic_snn`, `assoc_layer`, `learned_code`, `live_cache`, `live_budget`,
  `stream_*`): see the handbook, 01 §5.
- Base experiments: `tune_snn` (tuning questions only -> tuning/<ds>.json), `hybrid_benchmark` (results/<ds>_*;
  `dry`, `rerank=main`), `learning` (+ `tune`, `word_gain=` `eta=`), `hybrid_compare` (stats), `embed_resumable`.
- Datasets: `locomo`, `limit_small` (work_limit_small), `limit` (work_limit; needs the ~5 h BGE-large run).
- Splits: LoCoMo tune = conv 0-2, report = 3-9; LIMIT split.json (200 tune / 800 report; learn_A/B halves).
- Run heavy jobs ONE at a time. The laptop sleeps on idle unless `powercfg /change standby-timeout-ac 0`.
- Tests: `python -m pytest tests -q` (45, about 2.5 minutes, 5 GB). `tests/test_default_rerank.py` checks the default against the
  held-out run and LIMIT with saved scores; its real-model test runs only with `REAL_MODEL_CHECK=1` (100 pairs, ask first). `tests/test_plastic.py` uses the real LoCoMo memory (about a minute), and its
  leakage test goes through the live-scoring path.
- Full-LIMIT embeddings and 345k reranker pairs were done on Colab (export_pairs / colab_rerank.py; checked).
