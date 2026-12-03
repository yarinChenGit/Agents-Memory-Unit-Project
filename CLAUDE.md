# Agent Long-Term Memory Project: memory unit for an LLM agent (TPAM / SNN retrieval)

Research project: a brain-style associative memory as the retrieval memory of an LLM agent.
It stores chunks (conversation turns) and returns the few relevant chunk IDs for a question.
It is based on Frady & Sommer 2019 (TPAM, arXiv:1901.07718): we use the architecture, not a replication.
Background: `TPAM_SNN_project_summary.pdf` (root, not `docs/`). The code is the ground truth.
Briefs: `promet1.pdf` (prompt 1: understand), `PROMPT_2_build_the_hybrid_SNN_memory.md` (prompt 2: build; in progress).

## Code map (root = current code; `Embed_modeles/` = older snapshots v1/V2/V3)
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
- NOT present (listed in the PDFs): `capacity_experiment.py`, `demo_agent_memory.py`, `make_report.py`,
  `embed.mjs`, `llm_judge.py`.
- Rules from the user: do not change existing files; TPAM is not rerun (reference rows only, from existing results).

## Retrieval path (one question)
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

## Current results (BGE-large, 8,000 neurons, ridge 3, links 0.3, rerank top 30)
Per conv: TPAM+links+TF-IDF+rerank hit@1 .534 R@5 .687 R@10 .751 vs cosine+TF-IDF+rerank .530/.675/.744.
Pooled: .511/.640/.688 vs .522/.664/.726. Five seeds: only significant edge = per-conv R@5 +0.011 (links).
Pooled 64k neurons: ties on hit@1/R@5, cosine better on R@10. Index ceiling pooled R@10 .644 vs cosine .649:
single-embedding input + linear index = cannot beat the embedding. Next: feature-neuron SNN + BM25 + dense, RRF, R-STDP.

## Prompt 2: hybrid memory unit (`hybrid_memory/`, tests in `tests/`, deps in `requirements.txt`)
- `chunk_store` (SQLite pointer table, permanent chunk_id), `prepare_sources` (sources/, stores/, work_limit*/),
  `embedding_store`, `bm25` (own Okapi, k1 .9 b .4), `dense` (float64, = cosine_ranker), `snn_memory`
  (FeatureSNNMemory, fixes 1-7 in its docstring), `fusion` (RRF), `rerank` (BenchReranker: LoCoMo cache reused,
  LIMIT max_length 512 own cache; saves every 2,048 pairs, retries if OneDrive locks the file), `reward`, `memory_unit`.
- Experiments: `tune_snn` (tuning questions only -> tuning/<ds>.json), `hybrid_benchmark` (results/<ds>_*;
  `dry`, `rerank=main`), `learning` (+ `tune`, `word_gain=` `eta=`), `hybrid_compare` (stats), `embed_resumable`.
- Datasets: `locomo`, `limit_small` (work_limit_small), `limit` (work_limit; needs the ~5 h BGE-large run).
- Splits: LoCoMo tune = conv 0-2, report = 3-9; LIMIT split.json (200 tune / 800 report; learn_A/B halves).
- Run heavy jobs ONE at a time. The laptop sleeps on idle unless `powercfg /change standby-timeout-ac 0`.
- Tests: `python -m pytest tests -q` (14).
- Results (all runs done; report: docs/HYBRID_RESULTS.md, tables: docs/HYBRID_TABLES.md via make_tables):
  SNN gains on LIMIT come only from the entity group (= phrase/keyword matching; full LIMIT R@2 .995).
  Population-only never beats dense (full LIMIT tie near 0; limit-small and LoCoMo significantly worse).
  Full LIMIT: proposed > BM25+dense even after rerank (R@2 +.006 p .008); reranker hurts on LIMIT.
  LoCoMo: proposed ties BM25+dense after rerank (per-conv hit@1 -0.011, p .005).
  R-STDP: no transfer to unseen questions; reranker reward wrong +1: 67% LoCoMo, 40% LIMIT.
- Full-LIMIT embeddings and 345k reranker pairs were done on Colab (export_pairs / colab_rerank.py; checked).
