# Agent Long-Term Memory Project: hybrid SNN memory unit results

*2 December 2026. All runs complete: limit-small, full LIMIT and LoCoMo, with learning on all three.
Every number below comes from the files in `results/` and `tuning/`; the complete tables, including the
tuning-question rows, are generated into `docs/HYBRID_TABLES.md` by `python -m hybrid_memory.make_tables`.*

## 1. Summary

1. **On LIMIT, the SNN works only through its keyword-like group.** On full LIMIT (50,000 documents) the
   SNN reaches recall@2 0.995 and the `entity` group alone 0.996, above BM25 (0.925). But on LIMIT the
   entities are the capitalised attribute names, so this is exact phrase matching ("Joshua Trees" as one
   unit, where BM25 matches "joshua" and "trees" separately): a keyword method, not an escape from the
   embedding limit. limit-small: SNN 0.999, entity alone 0.999, BM25 0.991.
2. **The real capacity test fails.** The `population`-only SNN, which sees nothing but the dense embedding
   through a sparse non-linear code, does no better than plain dense retrieval on the same embedding: on
   full LIMIT recall@2 0.004 vs 0.005 (p = 0.76) and recall@100 0.032 vs 0.034 (p = 0.65), both near
   zero, with recall@10 slightly worse (p = 0.013); on limit-small it is
   significantly *worse* (recall@2 0.145 vs 0.166, −0.020, 95% CI [−0.035, −0.006], p = 0.007).
   Nothing the SNN computes from the embedding escapes the single-vector limit.
3. **The SNN repairs the standard hybrid on LIMIT, and the reranker undoes much of it.** Equal-weight
   BM25 + dense RRF falls to recall@2 0.419 on full LIMIT (0.477 on limit-small), because dense is so weak
   that it pulls BM25's correct answers down. Adding the SNN gives 0.966 (limit-small 0.993, +0.516,
   p < 0.001). The same could be had by down-weighting dense; the SNN's contribution here is its entity
   group. The cross-encoder reranker then *hurts* on LIMIT: the proposed system falls from 0.966 to 0.726
   after reranking, BM25 from 0.925 to 0.875; only recall@100 is kept (0.999), because the reranker sees
   exactly the top 100. After reranking the proposed system is still significantly ahead of the standard
   hybrid on full LIMIT (recall@2 +0.006, p = 0.008; recall@10 +0.015 and recall@100 +0.041, p < 0.001).
4. **On LoCoMo the proposed system does not improve the final answer.** After reranking it ties BM25 + dense
   on recall@5 and recall@10 and is slightly worse on hit@1 (per conversation 0.521 vs 0.532, p = 0.005;
   pooled 0.518 vs 0.527, p = 0.029). Before reranking it adds recall@10 per conversation (0.656 vs 0.636,
   p = 0.004), but the reranker removes that difference. On the tuning conversations it looked better
   (pooled recall@10 after reranking +0.020, p = 0.013); the gain did not carry over to the held-out ones.
5. **Learning (R-STDP) memorises but does not generalise.** With the oracle reward, the SNN's own recall@10
   on the feedback questions rises from 0.624 to 0.797 (LoCoMo); with the real reranker reward to 0.673.
   The final reranked result hardly moves (oracle +0.010, reranker −0.003), and unseen questions are
   unchanged. On full LIMIT the oracle reward improves the fused list on the feedback queries (recall@2
   0.957 → 0.987) and this carries over to rewordings of the same queries, but not to other queries.
   **The reranker's reward is often wrong: 67% of its +1 rewards land on non-evidence turns on LoCoMo, 40%
   on full LIMIT** (5% on limit-small), and with it the LIMIT fused list gets slightly worse. With the
   draft's untuned learning rate, learning *damaged* retrieval on limit-small (unseen questions recall@2
   1.000 → 0.802), even with the oracle reward. On every LIMIT tuning split the tuning chose learning off.

## 2. Setup

| | |
|---|---|
| Embeddings | BAAI/bge-large-en-v1.5 (1,024 d), BGE query prefix; LoCoMo reuses `work/emb.f32` |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2; LoCoMo max_length 256 (the existing cache), LIMIT 512 |
| Rerank depth | LoCoMo top 30 of each list, LIMIT top 100 |
| RRF | k = 60, ranks from 1; each retriever contributes its top 50 (LoCoMo) / 100 (LIMIT) |
| BM25 | own implementation, k1 0.9, b 0.4 (1.2 / 0.75 also tried; never better on tuning questions) |
| Seeds | 3 for everything random in the SNN (projection, k-means init); BM25 and dense are deterministic |
| Statistics | paired bootstrap (10,000 resamples, 95% interval), sign-flip permutation p, exact McNemar |
| Hardware | laptop, Intel i7-13620H, CPU only |

**Splits (no tuning on reported questions).** LoCoMo: conversations 1–3 (383 questions) for every choice,
conversations 4–10 (1,152 questions) reported. LIMIT and limit-small: 200 random queries (seed 0) for tuning,
the other 800 reported (`work_limit*/split.json`).

**limit-small caveat.** It has only 46 documents, so recall@10 and recall@100 are close to automatic;
**recall@2 is the real metric there.** And with a rerank depth of 100 every shortlist holds all 46 documents,
so after reranking every method gives the same order (0.981): the reranked limit-small rows compare nothing.

**Rerank depth on full LIMIT.** The reranker sees exactly the top 100, so recall@100 after reranking equals
recall@100 of the list it was given.

## 3. What was built (`hybrid_memory/`)

| Module | What it does |
|---|---|
| `chunk_store.py` | SQLite pointer table, columns exactly `chunk_id, file_path, start_byte, end_byte, section, file_hash, text` + `text_path, deleted, created_at`. IDs permanent, never reused (next id kept in a meta table). `read_source` reads the byte range from disk and warns if the file hash changed. |
| `prepare_sources.py` | LoCoMo transcripts `sources/locomo/conv_<i>.txt` (chunk_id = global index, so embeddings and the reranker cache are reused unchanged); LIMIT `sources/limit*/corpus.txt` + `work_limit*/` |
| `embedding_store.py`, `dense.py` | row i = embedding of chunk_id i; cosine in float64 (identical to `cosine_ranker` on all 1,536 LoCoMo questions; float32 flipped 25 near-ties) |
| `bm25.py` | Okapi BM25 on SciPy sparse matrices; matches a brute-force implementation to 1e-15 and rank_bm25 (with the same idf) to 4e-15 |
| `snn_memory.py` | the feature-neuron SNN (section 4) |
| `fusion.py`, `rerank.py`, `reward.py` | RRF (identical to `locomo_benchmark.rrf`), cached cross-encoder, reward rules |
| `memory_unit.py` | `MemoryUnit`: `ingest_file`, `add_chunks`, `query` → `MemoryResult` (hits with pointer, text, spike time, per-retriever ranks and the chunk's dense embedding, plus one context embedding), `feedback`, `save` / `load` |
| `tune_snn.py`, `hybrid_benchmark.py`, `learning.py`, `hybrid_compare.py`, `make_tables.py` | experiments |
| `embed_resumable.py` | resumable BGE embedding for full LIMIT (identical vectors to `embed_model.py`, max diff 1.5e-7) |

**Tests** (`python -m pytest tests -q`, 14 pass): byte-range round-trip on 302 LoCoMo chunks and on a UTF-8
document with multi-byte characters; contiguous chunks share boundaries; a changed file marks its old chunks
deleted and gives the new ones larger ids; ids are never reused; the SNN state holds no text (only the
feature vocabularies); Euler simulation order = analytic order = raw-current order on 300 questions under
three threshold settings; BM25 = brute force; RRF = `locomo_benchmark.rrf`; dense = `cosine_ranker`;
save/load gives identical results; deleted chunks never appear in results; R-STDP can teach a missed chunk.

## 4. The SNN, and what changed from the draft

Feature groups (entity, concept, population, word) → one leaky integrate-and-fire address neuron per chunk;
first-spike time `t = τ ln(I' / (I' − θ))`; the firing order is the ranking; R-STDP on word → address synapses.

| # | Change | Why |
|---|---|---|
| 1 | population code computed in batches | the draft built an n × 8,192 dense matrix (3.2 GB for 50,000 chunks) |
| 2 | address neuron index = chunk_id; deleted chunks masked | the specification; deleted chunks must never fire |
| 3 | deterministic ties (spike time, then chunk_id) | reproducibility |
| 4 | online concept adaptation off by default | it moves prototypes away from synapses fixed at storage time |
| 5 | divisive normalisation `I' = I / max I` + relative θ, the same in `retrieve()` and `simulate_lif()` | the draft's absolute θ = 1e-3 made almost every neuron fire in the first 1 ms step, so the Euler check tested nothing. Dividing by a positive number keeps the order (tested). |
| 6 | entity length normalisation kept, exposed as `ent_norm_power` | documented; tuned (0 chosen everywhere) |
| 7 | per-group normalisation option `group_norm` (each group divided by its own maximum) | without it the groups differ by a factor ~64, so "all groups" was entity matching only. Chosen per dataset on tuning questions: on for LoCoMo, off (the plain sum of the specification) for limit-small |
| 8 | synapses stored as NumPy arrays | Python lists would need ~4 GB on full LIMIT |

Ablation rows use θ = 1e-3 (the full firing order, so the list length does not depend on θ), and a group
whose tuned gain is 0 gets its default gain in the ablation (entity 1.0, concept 0.3); otherwise "population +
concept" would be identical to "population only". "SNN all groups" and the proposed system use the tuned θ.

**Tuned settings** (tuning questions only; criterion recall@10 (LoCoMo) / recall@2 (LIMIT) for the SNN, recall
of the fused list at the rerank depth for θ and the RRF weight):

| dataset / setting | n_pop | pop_k | group_norm | gains entity / concept / population | θ | SNN RRF weight |
|---|---|---|---|---|---|---|
| limit-small | 16,384 | 512 | off | 0.01 / 0 / 1 | 0.3 | 2.0 |
| LoCoMo per conversation | 16,384 | 1,024 | on | 0 / 0 / 1 | 0.3 | 1.0 |
| LoCoMo pooled | 32,768 | 1,024 | on | 0.25 / 0.15 / 1 | 0.01 | 0.5 |
| full LIMIT | 65,536 | 1,024 | off | 0.01 / 0 / 1 | 0.3 | 2.0 |

Notes: on full LIMIT every population-code setting scored recall@2 0.000–0.007 on the 200 tuning queries
(0–3 relevant documents found out of 400), so the n_pop / pop_k choice there is noise; BM25 k1 1.2, b 0.75
was picked (tied with 0.9 / 0.4 on recall, chosen by the MRR tie-breaker). With θ = 0.3 the tuned SNN fires
about 2 address neurons per query on LIMIT. On LoCoMo per conversation the tuning switched entity and concept off, so "SNN all groups" there *is*
the population code. `pop_k` = 1,024 is the largest value tried (the grid was 64 … 1,024 and n_pop 4,096 …
65,536); LoCoMo kept preferring larger `pop_k`, i.e. a denser code that is closer to the embedding itself.
We stopped at 1,024 (6% of 16,384 neurons active) because beyond that the code is no longer sparse.

## 5. Honesty check: what the SNN's LIMIT results mean

LIMIT's attributes are capitalised names ("Joshua Trees", "Quokkas"), so the `entity` group turns each query
into exact matching of the attribute name: it is keyword matching, the same thing BM25 does. Its recall@2 of
0.999 on limit-small is a result about keyword matching, **not about escaping the embedding limit**.

The test that speaks to Weller et al.'s argument is the **population-only** ablation (and population +
concept): it sees only the dense embedding, through a fixed sparse random projection and k-winners-take-all,
a non-linear code with many more neurons than embedding dimensions. If such a code escaped the rank-d
bound, population-only would beat dense on LIMIT. It does not: on full LIMIT it finds 0.4% of the relevant
pairs in the top 2 and 3.2% in the top 100, against 0.5% and 3.4% for dense; on limit-small 0.145 vs 0.166
(p = 0.007). Adding the concept prototypes makes it worse (full LIMIT recall@100 0.003). A sparse code
computed from one embedding still only carries what that embedding carries, and here it loses a little of
it. The SNN's LIMIT score comes entirely from the entity group, i.e. from reading the query text.

We do not claim to settle the theory. Archish S et al. (arXiv:2603.29519) argue that domain shift and the
mismatch between embedding similarity and the task's notion of relevance explain much of LIMIT; our result is
consistent with either reading: the information the queries need is lexical, and the dense embedding does not
keep it.

## 6. LIMIT

### limit-small (46 documents; 800 report queries; recall@2 is the real metric)

| method | recall@2 | recall@10 | recall@100 | recall@2 + rerank |
|---|---|---|---|---|
| BM25 | 0.991 | 1.000 | 1.000 | 0.981 |
| dense (BGE-large) | 0.166 | 0.487 | 1.000 | 0.981 |
| BM25 + dense (RRF), standard hybrid | 0.477 | 0.899 | 1.000 | 0.981 |
| **BM25 + dense + SNN (RRF), proposed** | **0.993** ± 0.000 | 0.999 | 1.000 | 0.981 |
| SNN all groups | 0.999 ± 0.000 | 0.999 | 1.000 | 0.996 |
| SNN entity only (keyword-like) | 0.999 ± 0.000 | 0.999 | 0.999 | 0.986 |
| SNN entity + word | 0.999 ± 0.000 | 0.999 | 0.999 | 0.986 |
| **SNN population only (capacity test)** | **0.145** ± 0.004 | 0.432 ± 0.003 | 1.000 | 0.981 |
| SNN population + concept | 0.100 ± 0.005 | 0.346 ± 0.007 | 0.911 ± 0.004 | 0.897 |

Paired tests (report queries): proposed vs standard hybrid recall@2 +0.516 [+0.494, +0.539], p < 0.001
(McNemar on "both relevant in the top 2": 639 vs 0); population-only vs dense −0.020 [−0.035, −0.006],
p = 0.007, recall@10 −0.055 [−0.074, −0.036], p < 0.001. After reranking every method ties (see section 2).

### full LIMIT (50,000 documents; 800 report queries)

| method | recall@2 | recall@10 | recall@100 | R@2 + rerank | R@10 + rerank | R@100 + rerank |
|---|---|---|---|---|---|---|
| BM25 | 0.925 | 0.947 | 0.963 | 0.875 | 0.946 | 0.963 |
| dense (BGE-large) | 0.005 | 0.016 | 0.034 | 0.032 | 0.034 | 0.034 |
| BM25 + dense (RRF), standard hybrid | 0.419 | 0.931 | 0.958 | 0.720 | 0.914 | 0.958 |
| **BM25 + dense + SNN (RRF), proposed** | **0.966** ± 0.001 | 0.988 | **0.999** | 0.726 | 0.929 | 0.999 |
| SNN all groups | 0.995 ± 0.000 | 0.995 | 0.996 | 0.964 | 0.987 | 0.996 |
| SNN entity only (keyword-like) | 0.996 | 0.996 | 0.996 | 0.911 | 0.963 | 0.996 |
| SNN entity + word | 0.996 | 0.996 | 0.996 | 0.911 | 0.963 | 0.996 |
| **SNN population only (capacity test)** | **0.004** ± 0.001 | 0.010 | 0.032 ± 0.002 | 0.030 | 0.032 | 0.032 |
| SNN population + concept | 0.000 | 0.001 | 0.003 | 0.003 | 0.003 | 0.003 |

Seed standard deviations ≤ 0.002. Rows reranked: all (607,629 query-document pairs; 262,144 scored on the
laptop, 345,485 on a Colab GPU with the same model, max_length 512 and fp32; on 500 pairs scored on both
machines the largest difference was 1.5e-5). For comparison, Weller et al. report BM25 far above every
single-vector model on LIMIT; our BM25 and dense numbers show the same picture.

Why the proposed system (0.966) is below the SNN alone (0.995): RRF gives BM25 and dense equal votes, and
dense is close to random here, so it still pulls some correct documents down even with the SNN's double
weight.

Paired tests (800 report queries; `results/limit_perq_tests.json`):

| A vs B | recall@2 | recall@10 | recall@100 |
|---|---|---|---|
| proposed + rerank vs BM25 + dense + rerank | +0.006 [+0.003, +0.011], p = 0.008 | +0.015 [+0.007, +0.023], p < 0.001 | +0.041 [+0.029, +0.055], p < 0.001 |
| proposed vs BM25 + dense (before rerank) | +0.547 [+0.531, +0.564], p < 0.001 | +0.057 [+0.041, +0.074], p < 0.001 | +0.041 [+0.029, +0.055], p < 0.001 |
| **population only vs dense** | −0.001 [−0.003, +0.002], p = 0.76 | −0.006 [−0.011, −0.002], p = 0.013 | −0.001 [−0.007, +0.004], p = 0.65 |
| population only + rerank vs dense + rerank | −0.002, p = 0.49 | −0.002, p = 0.60 | −0.001, p = 0.65 |

So on full LIMIT the proposed system is significantly better than the standard hybrid even after reranking,
and the reason is the entity group; the population code ties dense (or is slightly worse at recall@10).
The best LIMIT configuration we measured is not the full pipeline but the SNN alone without the reranker
(recall@2 0.995), because the cross-encoder misorders LIMIT's long attribute lists.

## 7. LoCoMo (1,152 held-out questions, conversations 4–10)

Per conversation (one memory per conversation):

| method | hit@1 | R@5 | R@10 | hit@1 + rerank | R@5 + rerank | R@10 + rerank |
|---|---|---|---|---|---|---|
| BM25 | 0.319 | 0.480 | 0.547 | 0.501 | 0.577 | 0.608 |
| dense | 0.365 | 0.568 | 0.661 | 0.512 | 0.654 | 0.714 |
| BM25 + dense (RRF) | 0.364 | 0.547 | 0.636 | **0.532** | 0.672 | **0.738** |
| **BM25 + dense + SNN (RRF), proposed** | 0.363 | 0.551 | **0.656** | 0.521 | 0.669 | 0.732 |
| SNN all groups (= population here) | 0.312 | 0.508 | 0.616 | 0.492 | 0.629 | 0.688 |
| SNN population + concept | 0.287 | 0.467 | 0.567 | 0.474 | 0.598 | 0.650 |
| SNN entity only | 0.072 | 0.103 | 0.122 | 0.156 | 0.156 | 0.163 |
| *reference, not rerun:* TPAM N=8000 + links + TF-IDF + rerank (5 seeds) | | | | 0.530 | 0.681 | 0.746 |
| *reference, not rerun:* cosine + TF-IDF + rerank | | | | 0.528 | 0.667 | 0.735 |

Pooled (one memory, 5,882 turns):

| method | hit@1 | R@5 | R@10 | hit@1 + rerank | R@5 + rerank | R@10 + rerank |
|---|---|---|---|---|---|---|
| BM25 | 0.310 | 0.459 | 0.524 | 0.487 | 0.558 | 0.587 |
| dense | 0.359 | 0.550 | 0.642 | 0.506 | 0.648 | 0.703 |
| BM25 + dense (RRF) | 0.358 | 0.533 | 0.640 | **0.527** | 0.667 | **0.731** |
| **BM25 + dense + SNN (RRF), proposed** | 0.360 | 0.543 | 0.645 | 0.518 | 0.665 | 0.727 |
| SNN all groups | 0.302 | 0.484 | 0.584 | 0.485 | 0.610 | 0.662 |
| SNN population only | 0.298 | 0.499 | 0.593 | 0.488 | 0.617 | 0.669 |
| SNN population + concept | 0.291 | 0.475 | 0.576 | 0.481 | 0.606 | 0.658 |
| SNN entity only | 0.072 | 0.099 | 0.118 | 0.148 | 0.148 | 0.154 |
| *reference, not rerun:* TPAM N=8000 + TF-IDF + rerank (5 seeds) | | | | 0.510 | 0.641 | 0.687 |
| *reference, not rerun:* cosine + TF-IDF + rerank | | | | 0.518 | 0.655 | 0.719 |

Seed standard deviations are ≤ 0.013 everywhere (see `HYBRID_TABLES.md`). The reference rows are the
held-out (conversations 4–10) numbers stored in
`work/locomo_results_new_rerank_1024d_ridge3_link0.3_pooled-ridge100-link0_seeds5.json`. Consistency check:
the old cosine row on these questions (0.365 / 0.568 / 0.661) is identical to the new dense row.

Paired tests, proposed vs BM25 + dense (report questions):

| setting | stage | metric | difference | 95% interval | p |
|---|---|---|---|---|---|
| per conversation | after rerank | hit@1 | −0.011 | [−0.019, −0.004] | 0.005 |
| per conversation | after rerank | recall@10 | −0.006 | [−0.016, +0.003] | 0.216 |
| pooled | after rerank | hit@1 | −0.009 | [−0.016, −0.001] | 0.029 |
| pooled | after rerank | recall@10 | −0.004 | [−0.015, +0.006] | 0.410 |
| per conversation | before rerank | recall@10 | +0.020 | [+0.006, +0.034] | 0.004 |
| pooled | before rerank | recall@10 | +0.005 | [−0.005, +0.016] | 0.328 |

Population-only vs dense: per conversation recall@10 −0.045 [−0.063, −0.028], pooled −0.049
[−0.065, −0.033], both p < 0.001; also after reranking (−0.027 and −0.034, p < 0.001).

On the **tuning** conversations the proposed system was ahead after reranking (per conversation recall@10
0.783 vs 0.770, n.s.; pooled 0.764 vs 0.744, p = 0.013). That advantage is absent on the held-out
conversations: a mild case of tuning overfit, which is why only held-out numbers are reported above.

## 8. Learning from use (R-STDP)

Protocol: feedback half A, test half B; measure, one pass of `query(..., learn=True)` over A (reranker
reward), measure again; the same from a fresh memory with the oracle (gold-label) reward as an upper bound.
LoCoMo uses the pooled memory, A = conversations 1–3, B = 4–10 (with one memory per conversation, feedback
could not reach B at all). LIMIT: A and B are random halves of the 800 report queries. The word gain and η
were chosen on the tuning questions only (`python -m hybrid_memory.learning <dataset> tune`).

**LoCoMo** (word gain 0.1; 3 seeds; recall@10, before → after):

| reward | half | SNN alone | system, fused | system + rerank |
|---|---|---|---|---|
| reranker | A (feedback) | 0.624 → 0.673 | 0.672 → 0.677 | 0.764 → 0.761 |
| reranker | B (unseen) | 0.584 → 0.585 | 0.645 → 0.645 | 0.727 → 0.727 |
| oracle (upper bound) | A | 0.624 → 0.797 | 0.672 → 0.711 | 0.764 → 0.774 |
| oracle (upper bound) | B | 0.584 → 0.585 | 0.645 → 0.646 | 0.727 → 0.727 |

**limit-small** (recall@2). On the tuning queries every active learning setting did some harm (the memory is
already at 0.995), so the tuning chose *learning off*. Run with the least harmful active setting from the
tuning (word gain 0.01, η 0.02): no change anywhere, including the reworded queries ("Which people like X?",
"Who is fond of X?"; SNN alone 0.998 → 0.998). Run with the draft's untuned defaults (word gain 1, η 0.5):

| reward | half | SNN alone | system, fused |
|---|---|---|---|
| reranker | A (feedback) | 0.998 → 0.905 | 0.993 → 0.899 |
| reranker | B (unseen) | 1.000 → 0.802 | 0.994 → 0.809 |
| oracle | B (unseen) | 1.000 → 0.801 | 0.994 → 0.799 |

Why: with the plain sum (limit-small), a single update (~0.25) is far larger than the fixed entity input
(~0.01), and a word such as "trees" learned for "Joshua Trees" pulls the same documents into "Birch Trees"
queries. Single-word plastic synapses over-generalise.

**Reward errors** (per seed, mean):

| dataset | +1 given | +1 on non-evidence | −1 given | −1 on evidence |
|---|---|---|---|---|
| LoCoMo | 728 | 491 (**67%**) | 716 | 3 (0.4%) |
| full LIMIT | 990 | 396 (**40%**) | 51 | 8 (15%) |
| limit-small | 762 | 38 (5.0%) | 3–9 | 0 |

On LIMIT the evidence labels are complete (exactly the 2 relevant people), so the 40% and 15% are real
reranker errors, consistent with the reranker lowering recall@2 from 0.966 to 0.726 in section 6.

On LoCoMo many "wrong" +1 rewards may go to turns that are relevant but not labelled as evidence (LoCoMo
labels only the evidence turns), so 67% is an upper bound on the true error; it is still the main risk the
specification named: the SNN learns what the reranker believes, mistakes included.

With per-group normalisation (LoCoMo), η had no effect at all: the word group is divided by its own maximum,
so only the relative weights of the learned synapses matter, not their size.

**Full LIMIT** (A, B = 400 report queries each; 3 seeds). On the tuning queries the system is already at the
ceiling (fused recall@100 1.000), so the tuning again chose *learning off*. Run with the least harmful
active setting (word gain 0.01, η 0.5; no change on either tuning half). Recall@2, before → after:

| reward | half | SNN alone | system, fused | system + rerank |
|---|---|---|---|---|
| reranker | A (feedback) | 0.993 → 0.992 | 0.957 → 0.948 | 0.713 → 0.713 |
| reranker | B (unseen) | 0.998 → 0.998 | 0.976 → 0.976 | 0.740 → 0.740 |
| reranker | A reworded ("Which people like X?") | 0.993 → 0.992 | 0.957 → 0.948 | – |
| oracle (upper bound) | A | 0.993 → 1.000 | 0.957 → 0.987 | 0.713 → 0.713 |
| oracle (upper bound) | B | 0.998 → 0.998 | 0.976 → 0.976 | 0.740 → 0.740 |
| oracle (upper bound) | A reworded ("Which people like X?") | 0.993 → 1.000 | 0.957 → 0.987 | – |
| oracle (upper bound) | A reworded ("Who is fond of X?") | 0.993 → 1.000 | 0.955 → 0.985 | – |

- With the oracle reward the fused list on the feedback queries improves (recall@2 0.957 → 0.987), and the
  improvement **transfers to rewordings of the same queries**, because the learned synapses sit on the
  attribute words that the rewording keeps. It does not transfer to other queries (B unchanged).
- With the reranker reward the fused list gets slightly *worse* (0.957 → 0.948): the reranker rewards
  wrong documents (below).
- The reranked result cannot change: the fused top 100 already contains every relevant document
  (recall@100 1.000), so the reranker reorders the same set and returns the same order.

## 9. What worked, what did not

Worked
- The pointer table and the memory-unit interface: permanent ids, byte ranges that round-trip, file hashes,
  deletion that silences chunks everywhere, dense embeddings returned with every hit, save / load.
- The spiking readout: the analytic first-spike times and an Euler simulation give the same order, and the
  order is the order of the input currents.
- As a hybrid component on LIMIT, the SNN fixes the failure of equal-weight BM25 + dense RRF, and the
  proposed system stays significantly ahead of the standard hybrid after reranking on full LIMIT.
- R-STDP can store corrections without re-encoding (oracle: SNN recall@10 on the feedback questions
  0.624 → 0.797 on LoCoMo; on full LIMIT the fused recall@2 0.957 → 0.987, also for reworded queries).

Did not work
- The population code never beats the dense embedding it is computed from: it ties on full LIMIT (both
  near zero) and is significantly worse on limit-small and LoCoMo. This was the real test of escaping the
  embedding limit.
- On LoCoMo the third retriever does not improve the final, reranked result (hit@1 slightly worse).
- The cross-encoder reranker hurts on LIMIT (proposed system recall@2 0.966 → 0.726).
- Learning does not transfer to unseen questions, its benefit does not survive the reranker, and with the
  untuned draft settings it damages retrieval. The reranker's reward is often wrong (67% of +1 on LoCoMo,
  40% on full LIMIT), and on every LIMIT tuning split the tuning switched learning off.

## 10. Limitations

- Only retrieval is measured; no LLM answers, no token savings.
- The SNN readout is analytic plus an Euler check; no neuromorphic hardware, no spiking simulator.
- limit-small is too small for recall@10 / recall@100 and, at depth 100, for any reranked comparison.
- On LoCoMo the questions are clustered by conversation; the tests treat them as independent, so the
  intervals are somewhat too narrow.
- Tuning grids are coarse; `pop_k` sits at the edge of its grid on LoCoMo (see section 4).
- Learning on LIMIT was run with a hand-picked active setting (the least harmful one on the tuning queries),
  because the tuning itself chose learning off; it shows what learning does, not a tuned improvement.
- Two kinds of work ran on a Colab GPU: the full-LIMIT embeddings (checked against the laptop: 13,312
  document rows match to 6.6e-7, query rows match a fresh encoding with the BGE prefix) and 345,485 of the
  607,629 full-LIMIT reranker scores (checked on 500 pairs scored on both machines: max difference 1.5e-5).
- Known limitation of the old TPAM: its readout ranks by the magnitude of the ridge score, so strong
  anti-matches count as matches, while `ridge_limit_ranker` (its "ceiling") ranks by the signed score
  (per conversation, ridge 3: recall@10 0.673 vs 0.687).

## 11. Reproducing every table (cmd, project folder)

```
python -m hybrid_memory.prepare_sources all
python Embed_modeles\embed_model.py work_limit_small
python -m hybrid_memory.embed_resumable work_limit            (5-10 h on this laptop, resumable; the
                                                               file used here was made on Colab with the
                                                               same settings and checked, see section 10)
python -m pytest tests -q
python -m hybrid_memory.stage2_check                          (BM25 / dense / RRF checks)
python -m hybrid_memory.tune_snn limit_small
python -m hybrid_memory.tune_snn locomo
python -m hybrid_memory.tune_snn limit
python -m hybrid_memory.hybrid_benchmark limit_small
python -m hybrid_memory.hybrid_benchmark locomo
python -m hybrid_memory.hybrid_benchmark limit dry            (counts the reranker pairs: 607,629)
python -m hybrid_memory.hybrid_benchmark limit                (about 3.5 h of reranking on this laptop)
   or, to rerank on a Colab GPU instead:
   python -m hybrid_memory.export_pairs limit export          (writes colab_rerank\; upload its 4 files)
   on Colab:  !pip -q install sentence-transformers==5.1.2   then   !python colab_rerank.py
   python -m hybrid_memory.export_pairs limit merge rerank_scores.npz
   python -m hybrid_memory.hybrid_benchmark limit             (all pairs cached: about 6 min)
python -m hybrid_memory.hybrid_compare results\limit_small_perq.csv main
python -m hybrid_memory.hybrid_compare results\locomo_perq.csv main
python -m hybrid_memory.hybrid_compare results\limit_perq.csv main
python -m hybrid_memory.learning limit_small tune
python -m hybrid_memory.learning limit_small word_gain=0.01 eta=0.02
python -m hybrid_memory.learning limit_small word_gain=1 eta=0.5       (the untuned draft defaults)
python -m hybrid_memory.learning locomo tune
python -m hybrid_memory.learning locomo
python -m hybrid_memory.learning limit count                  (counts new reranker pairs, scores nothing)
python -m hybrid_memory.learning limit tune
python -m hybrid_memory.learning limit                        (tuned: learning off)
python -m hybrid_memory.learning limit word_gain=0.01 eta=0.5 (the least harmful active setting)
python -m hybrid_memory.make_tables
```

Reranker scores are cached (`work/rerank_cache_*.npz`, `work_limit*/rerank_cache_*_len512.npz`), so a rerun
only scores pairs it has not seen. Keep the laptop on mains power with sleep disabled
(`powercfg /change standby-timeout-ac 0`) during long runs, and run them one at a time.
