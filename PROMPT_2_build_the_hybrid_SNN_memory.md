# Prompt 2 of 2: build the hybrid SNN memory unit (BM25 + dense + SNN, fused and reranked)

You read the project in prompt 1 (if `CLAUDE.md` exists, reread it now). This prompt is the build task. Read all of it before writing any code, then make a plan, show it to me, and build it step by step. Accuracy matters more than speed: every number we report will be shown to my advisors.

---

## 1. The problem, in detail

### 1.1 What the paper proves

Read this paper before you start: **Weller, Boratko, Naim & Lee. On the Theoretical Limitations of Embedding-Based Retrieval. ICLR 2026.** https://arxiv.org/abs/2508.21038 (HTML: https://arxiv.org/html/2508.21038v2; data and code: https://github.com/google-deepmind/limit).

The argument, in short:

- A single-vector retriever (dense retrieval, "vector search", cosine search) gives each query a vector `u` and each document a vector `v`, and ranks documents by `uᵀv`. Stack all queries in `U` and all documents in `V`: the score matrix is `UᵀV`, whose rank is at most the embedding dimension `d`.
- For retrieval to be correct, the score matrix only needs the right *order* in each row: relevant documents above irrelevant ones. The paper connects the smallest `d` that can produce a given query-relevance matrix to its **sign-rank**. Some relevance patterns need a large `d`. In particular, **the number of distinct top-k subsets that a d-dimensional embedding can return is limited**, so for any fixed `d`, once there are enough documents, some combinations of documents cannot be returned together by any query.
- They test the best case ("free embedding" optimisation: the vectors are optimised directly on the test set, no language model at all) and find, for every `d`, a critical number of documents beyond which even directly optimised vectors cannot represent all top-2 combinations.
- They then build **LIMIT**: 50,000 documents of the form "Geneva Durben likes Quokkas, River Otters, …", 1,000 queries of the form "Who likes Joshua Trees?", exactly 2 relevant documents per query, built so that many different pairs of documents must be returned. State-of-the-art embedding models score very low on it, while BM25 (plain keyword matching) does well. The task is trivial for a human.

A counterpoint you should also read and keep in mind: **Archish S et al. On Strengths and Limitations of Single-Vector Embeddings. arXiv 2603.29519** (https://arxiv.org/abs/2603.29519). They argue dimensionality alone does not explain the failures on LIMIT; domain shift and misalignment between embedding similarity and the task's notion of relevance are major contributors. Our report must not overclaim: we test whether our design helps, we do not settle the theory.

### 1.2 Why it is our problem

Our TPAM memory (prompt 1) takes **only the dense embedding** as input. Its index is a linear map of that embedding (ridge pseudo-inverse), followed by an attractor that can only clean up toward keys the index already points at. So everything the memory can know about a chunk passes through one d-dimensional vector, and the memory inherits the single-vector ceiling. We measured exactly that: in the pooled LoCoMo memory, with unlimited neurons, the TPAM index reaches recall@10 0.644 against 0.649 for cosine, and the 64,000-neuron network is already at about 98% of that. More neurons cannot help.

There are three more practical problems with the current design:

1. The memory has no clean link from a retrieved key back to the source: it returns an index into a Python list. A real agent needs to know which file, which part of it, and whether the file has changed since.
2. Learning requires rebuilding: adding knowledge or correcting a wrong ranking means re-encoding and refitting the index. There is no online learning from use.
3. It only uses the embedding, so it misses exact names, numbers and dates unless a separate keyword method is bolted on.

## 2. The solution

A **memory unit built around a spiking associative network that stores no text**:

- Every chunk gets a **permanent integer ID** (`chunk_id`). The network stores only IDs. A **pointer table** maps each ID to its file path, byte range, section, file hash and text.
- The network has **sparse, high-dimensional feature neurons** (entities, concepts, a population code of the dense embedding, words) with synapses onto **one address neuron per chunk**. A question activates feature neurons; the address neurons integrate their input and fire; **the firing order is the ranking** (earliest spike = most relevant). Because the features are sparse and high-dimensional and the readout is non-linear (threshold, first spike), the score matrix is no longer limited to rank `d`.
- The SNN is one of **three retrievers**: **BM25** (sparse keyword), **dense** (cosine on BGE-large) and the **SNN**. Their ranked lists are merged by **reciprocal rank fusion**.
- A **cross-encoder reranker** reads the question with each candidate of the fused shortlist and produces the final order.
- The reranker's verdicts are fed back to the SNN as a **reward**, and **reward-modulated STDP** changes the synapses, so the memory learns from use **without re-encoding or refitting anything**.

```
                          ┌──────────── BM25 (sparse) ────────────┐
question text ────────────┤                                        │
   + dense embedding      ├──────────── dense cosine ──────────────┼──> RRF ──> top-N shortlist ──> cross-encoder reranker ──> top-k
                          └── SNN: feature neurons → address ──────┘                                    │
                                 neurons, first-spike order                                              │
                                        ▲                                                                │
                                        └──────── reward (reranker verdicts) → R-STDP ───────────────────┘
top-k chunk_ids ──> pointer table ──> {file_path, bytes, section, file_hash, text} + dense embedding per chunk
```

## 3. Components, specified

Put the new code in a new package folder `hybrid_memory/` next to the existing files. **Do not change the behaviour of the existing files** (`locomo_benchmark.py` default output must stay identical); import from them where useful (`load`, `score`, `rrf`, `Reranker`).

### 3.1 The pointer table (`chunk_store.py`)

SQLite database (`memory.sqlite`), table `chunks`. The columns must be exactly these, in this order (you may add extra columns after them):

```
chunk_id | file_path                 | start_byte | end_byte | section     | file_hash | text
48213    | contracts/acme_2024.pdf   | 18 340     | 20 115   | §4 Payment  | 9f3a…     | "Payment is due within…"
48214    | contracts/acme_2024.pdf   | 20 115     | 21 902   | §5 Penalty  | 9f3a…     | "Late payment incurs…"
```

Rules:

- `chunk_id`: INTEGER PRIMARY KEY, assigned in increasing order, **permanent and never reused**, not even after deletion. It is the only thing the SNN, BM25 index and embedding store know about a chunk.
- `file_path`: path relative to a configured source root, with forward slashes.
- `start_byte`, `end_byte`: byte offsets, **end exclusive** (as in the example: 48213 ends at 20115 and 48214 starts at 20115). They must round-trip: reading bytes `[start_byte, end_byte)` of the text the offsets refer to and decoding UTF-8 must give exactly `text`. Write a test for this.
- Binary formats (PDF, DOCX): offsets refer to the extracted UTF-8 text, saved as a sidecar file. Keep `file_path` = the original file (as in the example) and add an extra column `text_path` for the sidecar. For plain-text sources `text_path` = `file_path`.
- `section`: a human-readable location: heading or clause for documents, `session_3 / D3:5` for LoCoMo, the document `_id` for LIMIT.
- `file_hash`: SHA-256 (hex) of the source file. On re-ingest, if the hash changed, the file's old chunks are marked deleted (extra column `deleted INTEGER DEFAULT 0`, plus `created_at`), new chunks get new IDs, and the SNN silences the old address neurons. If the hash is unchanged, nothing is re-ingested.
- API: `add_chunk(...) -> chunk_id`, `get(chunk_ids) -> rows`, `read_source(chunk_id) -> text read from disk via the byte range` (verifies the hash and warns if the file changed), `mark_deleted(file_path)`, `iter_live()`.

How to fill it for the benchmarks (`prepare_sources.py`):

- **LoCoMo:** write each conversation as a UTF-8 transcript file `sources/locomo/conv_<i>.txt`, one turn per line (`D3:5\tCaroline: …`). Each turn is one chunk; its byte range covers the turn text only, the same string as in `work/chunks.json`. `section` = `session_3 / D3:5`. **Make `chunk_id` equal the global chunk index in `work/chunks.json`** (0 … 5,881), so the existing reranker cache (`rerank_cache_*.npz`, keyed by (question index, global chunk index)) and `work/emb.f32` can be reused unchanged.
- **LIMIT:** download `data/limit` and `data/limit-small` from https://github.com/google-deepmind/limit (BEIR format: `corpus.jsonl`, `queries.jsonl`, `qrels.jsonl`). Write `sources/limit/corpus.txt` with one document per line and point each chunk at its line. `section` = the document `_id` (a person's name). Also write a LoCoMo-style work folder (`work_limit/chunks.json` with `conv = 0` and `dia_id` = document `_id`; `questions.json` with `evidence` = the 2 relevant `_id`s; `texts.json` = documents then queries) so `embed_model.py` works unchanged: `python embed_model.py work_limit`. Do the same for limit-small (`work_limit_small`).

### 3.2 The dense embedding store (`embedding_store.py`)

A float32 matrix (memory-mapped `.f32` plus a small JSON header) whose row `i` is the BGE-large embedding of `chunk_id i` (deleted chunks keep their row). L2-normalised copies are used for cosine. This is how the memory unit **returns dense embeddings**: every hit carries the stored vector of its chunk. Load existing vectors from `work/emb.f32` / `work_limit/emb.f32` (chunks first, then questions; dimension = file size / 4 / number of texts, as `load()` already does).

### 3.3 BM25 (`bm25.py`)

Okapi BM25 written by you with NumPy/SciPy sparse matrices (no heavy dependencies), so it is transparent and fast on 50,000 documents.

- Tokenise: lowercase, split on non-alphanumerics, keep apostrophes inside words, no stemming by default (option for a light suffix stemmer), English stop-word list (option to keep them).
- Score: `idf(t) = ln(1 + (N − df + 0.5)/(df + 0.5))`, `score(q,d) = Σ_t idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))`, defaults `k1 = 0.9, b = 0.4` (Pyserini/Anserini defaults); also report `k1 = 1.2, b = 0.75`.
- Incremental `add` (recompute idf lazily), `search(text, top_n) -> [(chunk_id, score)]`.
- Sanity check: on LIMIT, BM25 must come out far above the dense models, as the paper reports. If it does not, there is a bug.

### 3.4 Dense retriever (`dense.py`)

Cosine on normalised BGE-large vectors. Same results as `cosine_ranker` in `locomo_benchmark.py` (check this on LoCoMo).

### 3.5 The SNN memory (`snn_memory.py`)

There is a draft `snn_memory.py` (class `FeatureSNNMemory`) in the project folder. It runs and was smoke-tested on LIMIT, but nothing more. Read it, test it, fix it, and move it into the package; rewrite parts if you find a better design, but keep the structure below and explain any change.

**Neurons**

- **Feature neurons** (presynaptic), in groups. Each group is sparse and high-dimensional:
  - `entity`: one neuron per distinct entity string (runs of capitalised words, numbers, dates; e.g. "Joshua Trees", "Caroline", "2023"). Multi-word phrases have weight 1.0, their single words 0.5. Query rates are idf-weighted.
  - `concept`: prototypes learned by spherical k-means on the chunk embeddings (C ≈ M/25, clipped to 16…512). Each chunk connects to its 3 nearest concepts with weight = cosine similarity. Optional slow online update of the winning prototype.
  - `population`: a population code of the dense embedding. Centre the embedding (subtract the stored mean), project it with a fixed sparse random matrix (n_pop = 8,192 neurons, fan-in 16, ±1 weights), keep only the 64 most active neurons (k-WTA), scale to [0, 1]. A chunk's population neurons connect to its address neuron with weight = activation / 64. The question's own population code drives the address neurons, so this group measures overlap of sparse codes, a non-linear function of the embedding.
  - `word`: one neuron per content word seen in questions. These synapses start at zero and are the **plastic** ones that R-STDP changes.
- **Address neurons** (postsynaptic): exactly one per chunk, indexed by `chunk_id`. Leaky integrate-and-fire, reset-free first spike.

**Dynamics and readout**

- Input current to address neuron c: `I_c = Σ_groups gain_g · Σ_f W_g[f, c] · r_f`, where `r_f` are the feature neurons' rates for this question.
- With constant input from t = 0 and V(0) = 0, the LIF membrane is `V(t) = I_c (1 − e^{−t/τ})`, so the **first-spike time** is `t_c = τ · ln(I_c / (I_c − θ))` for `I_c > θ`, and never for `I_c ≤ θ`. Larger input → earlier spike, so ranking by spike time = ranking by input, but neurons below threshold stay silent (true sparsity).
- A **global inhibitory neuron** counts output spikes and shuts the readout down after `top_k` spikes (winner-take-k).
- `retrieve()` uses the analytic spike times (fast). `simulate_lif()` integrates the same network with Euler steps (dt = 1 ms) and must give the same order except for ties within one time step. Write a test that checks this on a few hundred questions.

**Learning: reward-modulated STDP**

- Eligibility: pre-synaptic rate `pre_f` (1/n over the question's content words) and post-synaptic trace `post_c = exp(−t_c / τ_stdp)` for address neurons that fired (earlier spike → larger trace).
- Update: `ΔW[f, c] = η · r_c · pre_f · post_c`, clipped to `[−w_max, w_max]`.
- **Teacher spike:** if the reranker rewards a chunk that the SNN did not fire, give it a post trace of `teacher` (default 0.5), so the memory can learn to retrieve something it missed.
- **Reward from the reranker** (`reward.py`), per question, from the reranker scores of the fused shortlist:
  - `r = +1` for chunks the reranker puts in its top 3 **and** whose score is above a positive threshold (cross-encoder logit > 0 by default);
  - `r = −1` for chunks the SNN fired in its own top 10 that the reranker puts outside its top 20 and below the threshold;
  - `r = 0` otherwise. Expose the thresholds.
- Safeguards: small η, weight cap, and **the reward never comes from the gold labels** in the real system. A gold-label reward is allowed only as an **oracle upper bound** in the experiments, clearly labelled.
- Only the `word → address` synapses are plastic in version 1. Feature synapses that come from the chunk itself (entity, concept, population) are fixed at storage time.

**Silencing deleted chunks:** a deleted `chunk_id` keeps its address neuron but gets a large negative bias (or is masked) so it never fires.

### 3.6 Fusion (`fusion.py`)

Reciprocal rank fusion: `score(c) = Σ_r w_r / (k + rank_r(c))`, ranks starting at 1, `k = 60`, equal weights by default, each retriever contributing its top `n_each` (100 on LIMIT, 50 on LoCoMo). Must match `rrf` in `locomo_benchmark.py` when given the same lists.

### 3.7 Reranker (`rerank.py`)

Reuse `Reranker` from `locomo_benchmark.py` (cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, disk cache). On LoCoMo the cache keys already match because `chunk_id` = global chunk index. For LIMIT use a separate cache file and `max_length = 512` (documents are about 75 words, queries short). Rerank the top 30 fused candidates on LoCoMo (as before) and the top 100 on LIMIT. Note: if the reranker sees exactly the top 100, recall@100 after reranking equals recall@100 of the fused list; say so in the report.

### 3.8 The memory unit API (`memory_unit.py`)

```python
@dataclass
class MemoryHit:
    chunk_id: int
    rank: int
    score: float                 # reranker score (or fused score if no reranker)
    spike_time: float | None     # SNN first-spike time, None if the SNN did not fire
    sources: dict                # {"bm25": rank, "dense": rank, "snn": rank}
    file_path: str
    start_byte: int
    end_byte: int
    section: str
    file_hash: str
    text: str
    embedding: np.ndarray        # the chunk's dense embedding (float32, d = 1024)

@dataclass
class MemoryResult:
    hits: list[MemoryHit]
    context_embedding: np.ndarray   # L2-normalised weighted mean of the hits' embeddings
                                    # (softmax of reranker scores), one dense vector for the whole answer

class MemoryUnit:
    def ingest_file(self, path, chunker=...) -> list[int]          # chunk, store pointers, embed, add to BM25/dense/SNN
    def add_chunks(self, rows, embeddings) -> list[int]            # used by the benchmarks (precomputed embeddings)
    def query(self, text, embedding, top_k=10, retrievers=("bm25","dense","snn"), rerank=True, learn=False) -> MemoryResult
    def feedback(self, text, embedding, result) -> int              # reranker verdicts -> reward -> R-STDP; returns synapses changed
    def save(self, folder); @classmethod def load(cls, folder)
```

So the unit **takes embeddings in** (chunks at storage, the question at query time) and **returns dense embeddings out** (one per hit plus one context vector), together with the pointers and text.

## 4. Experiments (`hybrid_benchmark.py`)

Use precomputed BGE-large embeddings (`python embed_model.py work_limit` first; on a CPU-only laptop 50,000 documents will take a while, so time 500 documents first and tell me the estimate before the full run; for development use limit-small and BGE-small if needed).

**Methods** (each with and without reranker):

1. BM25 only
2. Dense only
3. SNN only, all groups
4. SNN ablations: `population` only; `population + concept`; `entity` only; `entity + word`
5. BM25 + dense (RRF), the standard hybrid baseline
6. BM25 + dense + SNN (RRF), **the proposed system**
7. On LoCoMo also: the existing best TPAM pipeline and cosine pipelines, as reference rows (reuse the existing code)
8. Learning: system 6 with R-STDP, before and after feedback (protocol below)

**Metrics**: LIMIT: recall@2, recall@10, recall@100 (as in the paper), on limit-small and full LIMIT. LoCoMo: hit@1, recall@5, recall@10, per conversation and pooled, with the conversation 1–3 / 4–10 split.

**Honesty check you must report:** on LIMIT the attributes are capitalised names ("Joshua Trees", "Quokkas"), so the `entity` group is in effect exact keyword matching. In a smoke test, entity-only reached recall@2 = 1.0 on the first 200 full-LIMIT queries. That is a result about keyword matching, not about escaping the embedding limit. **The real capacity test is the `population`-only ablation** (and `population + concept`), which sees nothing but the dense embedding through a sparse non-linear code. Report both, and say clearly which is which.

**Learning protocol** (no leakage):

- Split questions into a feedback half A and a test half B (LoCoMo: by conversation, tuning conversations 1–3 for feedback where possible; LIMIT: random 50/50 by query, fixed seed).
- Measure on A and B before learning. Run `query(..., learn=True)` once over A (reranker reward only). Measure on A and B again.
- A shows memorisation of corrected answers; B shows generalisation. Also: oracle reward (gold labels) as an upper bound; a paraphrase test on LIMIT (feedback on "Who likes X?", test on rewordings like "Which people like X?" and "Who is fond of X?") to see whether learning transfers to rewording.
- Report how often the reward was wrong (reranker's +1 on a non-evidence chunk, −1 on an evidence chunk). This is the main risk: the SNN can learn the reranker's mistakes.

**Tuning**: tune gains, `theta`, `n_pop`, `pop_k`, BM25 `k1/b` and RRF weights only on LoCoMo conversations 1–3 and on a fixed 200-query tuning split of LIMIT; report on the rest. Never tune on the reported test set.

**Statistics**: 3 to 5 seeds for anything random (random projection, k-means init); paired bootstrap and McNemar, like `compare.py` (write per-question CSVs in the same format so `compare.py` can be reused or extended).

## 5. Tests (`tests/`, pytest)

- Pointer round-trip: for random chunks, the bytes `[start, end)` of the source decode to exactly `text`; contiguous chunks share boundaries; hash change marks old chunks deleted and new IDs are larger than all old ones; IDs are never reused.
- The SNN stores no text: no string fields inside the SNN state except feature vocabularies.
- `simulate_lif` order equals analytic order (except ties within dt).
- BM25 matches a brute-force implementation on a small corpus.
- RRF matches `locomo_benchmark.rrf`.
- Dense matches `cosine_ranker`.
- `MemoryUnit.save/load` round-trip gives identical query results.
- Deleted chunks never appear in results.

## 6. How to work

1. First show me a plan: files, classes, order of work, and the time estimate of each long step. **Measure before estimating** (time a small pilot and extrapolate); an earlier estimate in this project was off by a factor of about ten.
2. Build in this order: chunk store and sources → embedding store, BM25, dense → SNN (fix and test the draft) → fusion and reranker → `MemoryUnit` → tests → limit-small end to end → LoCoMo end to end → full LIMIT → learning experiment.
3. After each stage run its tests and a small end-to-end check, and tell me the numbers.
4. I am on Windows. Give me every command exactly as I should type it in cmd, from the project folder. Long runs must print progress and an ETA, save partial results, and resume after interruption (as `Reranker.ensure` does).
5. Do not change the behaviour of existing files. If you must change one, tell me first.
6. When done, write `docs/HYBRID_RESULTS.md`: setup, every table above, the honesty check, the learning results with the reward error rate, what worked, what did not, and the exact commands that reproduce each table.
