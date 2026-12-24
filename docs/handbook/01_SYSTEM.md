# How the system works today

*Described from the code. Settings come from `tuning/*.json` (checked). Paths are relative to the project root; code is in `hybrid_memory/` unless noted.*

```
STORE   chunk -> pointer table (text, file, bytes) + embedding + BM25 + SNN wiring

ASK     question + its embedding
          |-- BM25  --\
          |-- dense ---> RRF -> fused list -> gte_mb (A0+A3) reranks the top 20 -> answer chunks
          |-- SNN   --/
LEARN   (off by default)
        fused top 30 or 100 + SNN top 10 -> teacher (+1 / -1) -> SNN synapses change
```

## 1. Storing a chunk

Storing is one-shot: each chunk is written once, with no training and no refitting.

1. **Pointer table** (`chunk_store.py`, SQLite `memory.sqlite`). Columns: `chunk_id, file_path, start_byte, end_byte, section, file_hash, text`, then `text_path, deleted, created_at`.
   - `chunk_id` is permanent and never reused, not even after deletion.
   - The byte range is end-exclusive and gives back exactly the stored text.
   - If a file's SHA-256 changes, its old chunks are marked deleted and silenced, and the new chunks get new IDs.
2. **Embedding** (`embedding_store.py`). Row i holds the BGE-large-en-v1.5 vector (1,024 numbers) of chunk i.
3. **BM25 index** (`bm25.py`). Our own Okapi BM25.
4. **SNN wiring** (`snn_memory.py`). The chunk gets one **address neuron**, with index = `chunk_id`. Synapses go from its feature neurons to that neuron.

**Date and previous turn (optional, since 24 December).** `add_chunks` accepts a `date` and a `session` per chunk. They go to a small separate table (`context`), made only when first needed, so older stores stay unchanged. The previous turn is the last live chunk stored before it with the same file and session. `ingest_file` sets neither.

The SNN stores **no chunk text**, only IDs, weights and feature vocabularies (`tests/test_hybrid_memory.py`, `test_snn_stores_no_text`).

What a chunk is: on LoCoMo one conversation turn; on LIMIT one document; for a file given to `MemoryUnit.ingest_file`, one paragraph by default.

### Feature neurons

| group | what it encodes | wiring at storage |
|---|---|---|
| **entity** | names, numbers, dates (capitalised or numeric runs) | phrase weight 1.0, its single words 0.5; idf-weighted at query time |
| **concept** | topics: spherical k-means on the embeddings, chunks/25 clusters, clipped to 16–512 | each chunk to its 3 nearest clusters |
| **population** | a sparse code of the embedding: centre it, multiply by a fixed random ±1 projection (fan-in 16), keep the `pop_k` strongest of `n_pop` neurons | weight = activation / `pop_k` |
| **word** | content words of questions | starts at **zero**; only learning changes it |

## 2. Answering a question

### BM25 and dense
- BM25: k1 0.9, b 0.4; full LIMIT uses 1.2 / 0.75 (`tuning/*.json`).
- Dense (`dense.py`): cosine in float64. The question gets BGE's query prefix before embedding.

### SNN
1. The question switches on its feature neurons.
2. Input current of chunk c: `I_c = sum over groups of gain_g * (group input)`. With `group_norm` on, each group is first divided by its own maximum.
3. Normalise: `I' = I / max(I)`, so the best chunk has 1.
4. First spike time: `t = tau * ln(I' / (I' - theta))` if `I' > theta`; otherwise the neuron stays silent. tau = 20 ms.
5. The **firing order is the ranking**. A global inhibitory neuron stops the readout after `top_k` spikes. Ties go to the smaller `chunk_id`.

θ never changes the order, only the length of the list (`docs/THETA_EXPERIMENTS.md`, "Summary over the three θ values").

### Fusion
`fusion.py`: `score(c) = sum of w / (60 + rank)` over the three lists. BM25 and dense have weight 1. Each search gives its top 50 on LoCoMo and top 100 on LIMIT.

### Reranking
gte_mb (`Alibaba-NLP/gte-reranker-modernbert-base`, revision f7481e6, fp32, max length 512) reads the question with each of the **fused top 20** and sets the final order. Laptop time per question: 1.13 s on LoCoMo, 3.45 s on LIMIT (`docs/RERANKER_CHOICE.md` §4; checked against pairs/s in `results/reranker_choice/laptop/gte_mb_torch.json`).

**With context (A0+A3), the default in `MemoryUnit`** (`rerank.py`, `ContextReranker`). gte_mb reads each of the 20 chunks twice:

| | what it reads |
|---|---|
| A0 | the chunk's text |
| A3 | `[date] [Before] previous turn, first 60 words \| the chunk's text` |

- Final score = mean of the two z-scores over the 20 chunks; ties go to the smaller `chunk_id`. Same as the held-out check (02 §13).
- A missing date or previous turn is left out. A chunk with neither has only A0 and is scored once. If no chunk has context (LIMIT, files), this is plain gte_mb.
- If a pair is longer than 512 tokens, the previous turn is shortened first, never the chunk because of its context.
- The hits always carry the original text and its pointer. A query returns at most 20 hits unless `rerank_depth` is raised.
- Time for reranking on LoCoMo: 4.00 s per question on a rested laptop, 5.35 s right after heavy work (02 §13). Not measured again through `MemoryUnit`.
- Other choices: `reranker="minilm"` (the old system: MiniLM, depth 100, the old reward rule), `None`, or an object of your own.
- The tuned search settings below are **not** built in; pass them in, as `tests/test_default_rerank.py` does.

### Tuned settings (`tuning/locomo.json`, `limit.json`, `limit_small.json`)

| setting | n_pop | pop_k | group_norm | gains entity / concept / population | θ | SNN RRF weight | BM25 k1 / b |
|---|---|---|---|---|---|---|---|
| LoCoMo per conversation | 16,384 | 1,024 | on | 0 / 0 / 1 | 0.3 | 1 | 0.9 / 0.4 |
| LoCoMo pooled | 32,768 | 1,024 | on | 0.25 / 0.15 / 1 | 0.01 | 0.5 | 0.9 / 0.4 |
| full LIMIT | 65,536 | 1,024 | off | 0.01 / 0 / 1 | 0.3 | 2 | 1.2 / 0.75 |
| limit_small | 16,384 | 512 | off | 0.01 / 0 / 1 | 0.3 | 2 | 0.9 / 0.4 |

- On LoCoMo per conversation, entity and concept are off, so "SNN all groups" is the population code alone.
- On LIMIT, group_norm is off and the raw entity input is far larger than the population input, so a gain of 0.01 is enough for entity matching to decide the order.

## 3. The teacher rule (current)

Code: `rr_teacher_final.py`, and the same rule for `MemoryUnit` in `reward.py` (`teacher_rewards`). `MemoryUnit` uses it only with `learning=True` or `query(learn=True)`; the judged set is the fused top `teacher_depth` (30 by default; use 100 for LIMIT) plus the SNN's top 10, always on the raw A0 scores. Values: `results/reranker_choice/teacher_final.json` (checked).

- **Judged set:** the fused top 30 (LoCoMo) or top 100 (LIMIT), plus the SNN's own top 10.
- gte_mb scores every judged chunk. `z` = the raw score, z-scored within that question's judged set.

| reward | condition | limit |
|---|---|---|
| **+1** | z > 2.88 **and** raw > 1.90 (the floor) | none |
| **−1** | in the SNN's top 10 and z < 1.25; never a chunk that got +1 | at most 3 per question, lowest z first |
| 0 | everything else | |

The answering model and the teacher are the same network, used differently: the answer needs the order of 20 chunks, the teacher a yes/no on the whole shortlist.

Other teachers appear only in experiments: `gte1` (cap 1), `oracle` (gold labels, an upper bound, never a real-system result) and `minilm` (the old rule in `reward.py`: +1 for the top 3 above logit 0; −1 for an SNN top-10 chunk outside the reranker's top 20 and below 0).

## 4. The learning rules

All learning happens **after** the answer. With nothing learned, `PlasticSNN` gives the base SNN's lists (`tests/test_plastic.py`, `test_untrained_plastic_equals_base`).

### (b) Word R-STDP, the base rule (`snn_memory.py`, `feedback`)

```
dW[word, chunk] = eta * reward * pre * post        weights clipped to [-2, +2]
pre  = 1 / (number of content words in the question)
post = exp(-t_spike / 20 ms)      earlier spike -> larger; 0.5 if a rewarded chunk did not fire
```

Only word → address synapses change. Defaults for learning on LoCoMo: η 0.5, word gain 0.1 (`tuning/locomo_learning.json`).

Weakness: with `group_norm` on, η has no effect, because the word group is divided by its own maximum (`docs/HYBRID_RESULTS.md` §8). Learning is per word and chunk, so it cannot reach a conversation that got no feedback.

### (c) Associations (`assoc_layer.py`)
A matrix M links question features (words, entities, concepts, the 64 strongest population neurons) to chunk features (words, entities, concepts).
- Update: `dM = eta * rho * pre * post`. `post` = features of the +1 chunks minus half of those of the −1 chunks, strongest 64. `rho` shrinks for features seen often.
- Limits: |M| ≤ 1, 256 entries per row, no self-links.
- Use: the current becomes `I_base + g_A * I_assoc`.

### (d) Population-code adapter (`learned_code.py`, `QueryCodeAdapter`)
A 1,024 × 1,024 matrix A shifts the **question's** embedding before the sparse code is computed. Stored chunk codes do not change. It updates only when there is a +1. Its size (Frobenius norm) is capped at `a_max`.

### (e), (e_w) and (f)
- **(e)** = (c) + (d).
- **(e_w)** = (e) with an adaptive SNN fusion weight between 0.25 and 2 (`adaptive_fusion.py`).
- **(f)** = the same adapter on the dense query, with no SNN learning. It is a control.

### Learning settings

| | pilot (`tuning/locomo_stream.json`) | confirmation (`results/stream/confirm_summary.json`, `conditions`) |
|---|---|---|
| (c) in (e) | η 0.05, g_A 0.1 | η 1.0, g_A 1.0 |
| (d) in (e) | η 0.05, a_max 1 | η 0.2, a_max 4 |
| (c) alone | η 0.05, g_A 0.1 | η 0.5, g_A 3 |
| SNN fusion weight | tuned 0.5 | ×2 in the "x2" conditions |

No learning setting has been adopted as a default, and learning is off in `MemoryUnit`, because it has not improved the answers (02 §5, §8). The benchmarks in 02 §1–3 use **no learning**.

## 5. Code map

### Storage and retrieval
| file | what it does |
|---|---|
| `chunk_store.py` | SQLite pointer table: add, get, read from source, mark deleted; date and previous turn (`context`) |
| `prepare_sources.py` | writes the LoCoMo and LIMIT source files and work folders |
| `embedding_store.py` | the embedding matrix, row = chunk_id |
| `bm25.py`, `dense.py` | the two standard searches |
| `snn_memory.py` | `FeatureSNNMemory`: features, wiring, spikes, `feedback`, `simulate_lif` check |
| `retrievers.py` | builds the three searches; draft defaults `SNN_DEFAULTS`; ablations |
| `fusion.py` | RRF |
| `rerank.py` | `ContextReranker`: gte_mb with A0+A3, the default of `MemoryUnit`. MiniLM with disk cache (`BenchReranker`) and at run time (`TextReranker`) |
| `reranker_zoo.py` | all nine candidate rerankers behind one interface, pinned revisions, per-model caches |
| `reward.py` | the gte_mb teacher rule for `MemoryUnit` (`teacher_rewards`), the old MiniLM rule, the oracle |
| `memory_unit.py` | `MemoryUnit`, the agent-facing class: `ingest_file`, `add_chunks`, `query`, `feedback`, `save`, `load`. Default: gte_mb with A0+A3 on the top 20, learning off |

### Reranker and teacher choice
| file | what it does |
|---|---|
| `rr_choice.py` | shortlists, depth table, answering and teacher tables |
| `rr_speed.py` | laptop speed and speed-up quality |
| `rr_teacher.py`, `rr_teacher_final.py`, `rr_teacher_errors.py` | teacher candidates; the final rule; error rates |
| `rr_export.py`, `colab_rr.py`, `colab_gte.py` | export pairs and score them on Colab |
| `rr_benchmark.py`, `rr_compare.py` | benchmark rerun with gte_mb; writes `docs/GTE_RESULTS.md` |

### Learning
| file | what it does |
|---|---|
| `plastic_snn.py` | `PlasticSNN`: wraps a copy of the SNN and adds (b), (c), (d) |
| `assoc_layer.py`, `learned_code.py`, `adaptive_fusion.py` | mechanisms (c); (d) and (f); (e_w) |
| `live_cache.py`, `live_budget.py` | cached reranker scores; scores missing pairs live. The total budget: 300 pairs across all runs |
| `stream_eval.py` | the stream runner: splits, orders, checkpoints |
| `stream_tune.py`, `stream_tune_within.py` | first tuning; within-conversation re-tune |
| `stream_check.py`, `stream_confirm.py`, `stream_report.py` | new-gold check; confirmation; writes `docs/STREAM_RESULTS.md` |
| `learning.py` | the older A/B learning experiment (MiniLM reward) |

### Benchmarks, tuning, tools
| file | what it does |
|---|---|
| `bench_data.py` | loads datasets, settings and splits; metrics |
| `tune_snn.py` | tunes the SNN, BM25 and fusion on tuning questions only |
| `hybrid_benchmark.py`, `hybrid_compare.py`, `make_tables.py` | first benchmark; statistics; `docs/HYBRID_TABLES.md` |
| `trace.py`, `embed_diag.py` | one question step by step; embedder diagnostics |
| `embed_resumable.py`, `export_pairs.py`, `colab_rerank.py` | long embedding job; MiniLM pairs on Colab |
| `stage2_check.py`, `stage3_check.py` | build-time checks |

### Outside the package
| path | what it is |
|---|---|
| `tpam_memory.py`, `locomo_benchmark.py`, `compare.py` | the TPAM phase; `locomo_benchmark.py` is still imported |
| `snn_memory.py` (root) | the first SNN draft, kept unchanged |
| `Embed_modeles/` | embedding script, LoCoMo preparation, old snapshots |
| `tests/` | `test_hybrid_memory.py` (13 test functions), `test_plastic.py` (5). Not run for this handbook |
| `tuning/`, `results/`, `logs/` | chosen settings; results; console output |
| `work/`, `work_limit/`, `work_limit_small/` | chunks, questions, embeddings, reranker caches (mostly not in git) |

## 6. How experiments are scored

- LoCoMo has two settings: **per conversation** (10 separate memories) and **pooled** (one memory, 5,882 turns).
- Splits: LoCoMo tunes on conversations 0–2 (383 questions) and reports on 3–9 (1,152). LIMIT tunes on 200 queries and reports on 800 (`work_limit*/split.json`).
- Random parts of the SNN use seeds 1–3; tables show the mean.
- Statistics: paired bootstrap 95% interval and sign-flip p. **✓ means the interval excludes 0 and p < .05** (`docs/GTE_RESULTS.md`, introduction).
