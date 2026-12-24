# Agent Long-Term Memory Project

A brain-inspired long-term memory unit for LLM agents. The memory stores *chunks* (conversation turns,
paragraphs, documents) and, for a question, returns the few relevant chunk ids with a pointer to where each
chunk came from, so the agent does not have to reread its whole history. The core of the memory is a
spiking neural network (SNN): the order in which neurons fire is the ranking.

It is a research project: every claim is measured on two public retrieval benchmarks, LoCoMo (long
conversations) and LIMIT (a dataset built to defeat single-vector embedding retrieval), with tuning and
reporting on separate questions and paired significance tests.

## The two systems

### 1. TPAM memory (first system, root folder)

Based on the architecture of Frady & Sommer 2019, *Robust computation with rhythmic spike patterns*
(TPAM, arXiv:1901.07718), not a replication. Chunks are stored as sparse phasor patterns; a question is
mapped through a ridge-regression index and settled by an attractor network (`tpam_memory.py`), then fused
with TF-IDF and reranked by a cross-encoder (`locomo_benchmark.py`).

Result (LoCoMo): it ties cosine similarity on the same embedding. The ridge index is linear in one embedding,
so it cannot carry more than that embedding does (index ceiling pooled recall@10 0.644 vs cosine 0.649).

### 2. Hybrid SNN memory unit (second system, `hybrid_memory/`)

Three retrievers make ranked lists that are merged by reciprocal rank fusion (RRF), then a cross-encoder
reorders the shortlist:

- **BM25**: word matching (own Okapi implementation);
- **dense**: cosine similarity of BGE-large embeddings;
- **feature-neuron SNN**: entity, concept, population-code and word neurons feed one leaky
  integrate-and-fire *address neuron* per chunk; first-spike time = rank. Its word synapses can learn
  from use with reward-modulated STDP (R-STDP).

Chunks live in a SQLite pointer table with permanent ids, byte ranges and file hashes (`chunk_store.py`);
`memory_unit.py` gives the agent-facing interface (`ingest_file`, `query`, `feedback`, `save`/`load`).

**Default reranking** (since 24 December 2026): the reranker gte_mb (`Alibaba-NLP/gte-reranker-modernbert-base`)
reads each of the merged top 20 chunks alone and, if known, with its date and previous turn. The final score is the mean
of the two standardised scores. The hits always carry the original chunk text and its pointer.

```python
from hybrid_memory.memory_unit import MemoryUnit

mu = MemoryUnit("my_memory", embed_fn=embed)      # embed(texts, is_query) -> float32 array, e.g. BGE-large
mu.add_chunks([dict(file_path="chat.txt", start_byte=0, end_byte=20, section="1", file_hash="...",
                    text="Ann: I moved to Oslo", date="1 May 2026", session="1")], embeddings)
for hit in mu.query("Where does Ann live?").hits:
    print(hit.text, hit.file_path, hit.start_byte, hit.end_byte)
```

- `date` and `session` are optional. A missing part is left out; with neither, the chunk is read alone.
- `reranker="minilm"` gives the first version of the system, so old results can be reproduced; `None` = no reranking.
- `learning=True` lets the SNN learn from the reranker's verdicts. It is off by default, because it has not improved
  the answers.
- The model is downloaded at first use. Reranking takes about 4 to 5 s per question on a laptop CPU.
- The tuned search settings (`tuning/`) are not built in; `tests/test_default_rerank.py` shows how to pass them.

Main findings (current numbers and sources: [docs/handbook/02_RESULTS.md](docs/handbook/02_RESULTS.md)):

- On full LIMIT the SNN repairs the standard hybrid: BM25 + dense + SNN recall@2 0.966 vs BM25 + dense
  0.419 before reranking; with the current reranker 0.961 vs 0.919 (p < .001). The gain comes from the SNN's entity neurons
  (phrase matching); its embedding-only population code ties dense (0.004 vs 0.005).
- On LoCoMo the proposed system ties the standard hybrid on the first hit after reranking. With one memory per
  conversation its recall@5 and recall@10 are higher (+0.018 and +0.023, both significant).
- Reranking with context (below) raises the first hit on 1,152 held-out LoCoMo questions from 0.561 to 0.604 per
  conversation and from 0.554 to 0.597 pooled (both p < .001). This gain is the reranker's, not the SNN's.
- R-STDP memorises corrections but does not generalise to unseen questions.

## Repository layout

| Path | Contents |
|---|---|
| `tpam_memory.py`, `locomo_benchmark.py`, `compare.py` | TPAM system, LoCoMo benchmark and its statistics |
| `snn_memory.py` (root) | original draft of the feature-neuron SNN (kept unchanged) |
| `Embed_modeles/` | embedding script (`embed_model.py`), LoCoMo preparation (`V2/prepare_locomo.py`), older TPAM snapshots |
| `hybrid_memory/` | the hybrid memory unit and its experiments |
| `tests/` | `python -m pytest tests -q` |
| `tuning/` | tuned settings per dataset (chosen on tuning questions only) |
| `results/` | result summaries, per-question CSVs and paired tests of the hybrid system |
| `work*/` | only `split.json` and the TPAM result summaries are in git; everything else there is recreated (below) |
| `logs/` | console output of the tuning, benchmark and learning runs |
| `docs/` | reports (links below) |

## Setup

Python 3.9 (developed on 3.9.13, Windows, CPU only).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q
```

## Data, embeddings and reranker caches

Datasets, embeddings (`*.f32`), reranker caches (`rerank_cache_*.npz`) and the SQLite stores are not in
the repository (size and dataset licences). Recreate them as follows, from the project folder.

**1. Download the datasets**

- LoCoMo: `locomo10.json` from <https://github.com/snap-research/locomo> (folder `data/`); put it in the
  project folder.
- LIMIT: from <https://github.com/google-deepmind/limit> (folder `data/`), copy `limit/` and `limit-small/`
  (each with `corpus.jsonl`, `queries.jsonl`, `qrels.jsonl`) to `data/limit/` and `data/limit-small/`.

**2. Prepare chunks, questions, pointer tables and splits**

```
python -I Embed_modeles\V2\prepare_locomo.py locomo10.json work
python -m hybrid_memory.prepare_sources all
```

**3. Embeddings** (BAAI/bge-large-en-v1.5, 1,024 d, BGE query prefix)

```
python Embed_modeles\embed_model.py work                    (LoCoMo, -> work\emb.f32)
python Embed_modeles\embed_model.py work_limit_small
python -m hybrid_memory.embed_resumable work_limit           (50,000 documents: 5-10 h on a laptop CPU, resumable)
```

Full LIMIT can also be embedded on a Colab GPU with the same model and settings; the file used for the
reported results was made that way and checked against the laptop (rows match to 6.6e-7).

**4. Reranker caches of the first version** (cross-encoder/ms-marco-MiniLM-L-6-v2, used by the commands in step 5)

The caches are filled automatically the first time a benchmark reranks; a rerun only scores pairs it has
not seen. LoCoMo and limit-small take minutes on a CPU. Full LIMIT needs 607,629 pairs (about 3.5 h on a
laptop CPU), or a Colab GPU:

```
python -m hybrid_memory.hybrid_benchmark limit dry           (counts the pairs)
python -m hybrid_memory.export_pairs limit export            (writes colab_rerank\; upload its 4 files to Colab)
   on Colab:  !pip -q install sentence-transformers==5.1.2   then   !python colab_rerank.py
   download rerank_scores.npz
python -m hybrid_memory.export_pairs limit merge rerank_scores.npz
python -m hybrid_memory.hybrid_benchmark limit               (all pairs cached: about 6 min)
```

Keep the laptop awake during long runs (`powercfg /change standby-timeout-ac 0`, or `keep_awake.ps1`) and
run heavy jobs one at a time.

**5. Run**

```
python locomo_benchmark.py work new rerank ridge=3 link=0.3 coslink=0 ridge_pooled=100 link_pooled=0 coslink_pooled=0 seeds=5
python -m hybrid_memory.tune_snn <locomo|limit_small|limit>
python -m hybrid_memory.hybrid_benchmark <locomo|limit_small|limit>
python -m hybrid_memory.hybrid_compare results\<dataset>_perq.csv main
python -m hybrid_memory.learning <dataset> [tune]
python -m hybrid_memory.make_tables
```

The full list, in order, is in section 11 of [docs/HYBRID_RESULTS.md](docs/HYBRID_RESULTS.md).

## Documentation

- [docs/handbook/00_START_HERE.md](docs/handbook/00_START_HERE.md): the handbook: current system, results, decisions, rules
- [docs/HYBRID_RESULTS.md](docs/HYBRID_RESULTS.md): first results report of the hybrid SNN memory unit (old reranker)
- [docs/HYBRID_TABLES.md](docs/HYBRID_TABLES.md): all result tables (generated by `make_tables`)
- [docs/SYSTEM_WALKTHROUGH.md](docs/SYSTEM_WALKTHROUGH.md): how the system works, step by step, with traces
- [docs/traces/](docs/traces/): full printouts of the traces quoted in the walkthrough

## Experiments

One commit per experiment.

| # | Experiment | Commit |
|---|---|---|
| 1 | Hybrid SNN memory, tuned threshold θ = 0.3 (LIMIT and LoCoMo per conversation; LoCoMo pooled tuned to θ = 0.01) | *Experiment 1: hybrid SNN memory, tuned threshold θ = 0.3* |
