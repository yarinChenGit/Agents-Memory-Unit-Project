# Agent Long-Term Memory Project: the hybrid SNN memory unit, a walkthrough

*For whoever presents this system and has to answer questions about it. Plain language first, details after.
Every number says where it comes from. "trace" means `python -m hybrid_memory.trace …` (section 4);
"tuning log" means the console output of `python -m hybrid_memory.tune_snn …` (saved as `logs/tuning_<dataset>.log`);
the result tables are in `docs/HYBRID_RESULTS.md` and `docs/HYBRID_TABLES.md`. The full printouts of every
trace quoted here are saved in `docs/traces/`.*

---

## 1. The big picture

### In one paragraph

An LLM agent should not reread its whole history for every question. The memory unit stores every piece of
the history (a *chunk*: a conversation turn, a paragraph, a document) and, when a question arrives, hands back
only the few chunks that matter, each with a pointer to where it came from and its dense embedding. Inside, three
retrievers each make a ranked list: **BM25** (word matching), **dense** (cosine similarity of BGE-large
embeddings) and an **SNN** (a spiking network of feature neurons and one "address" neuron per chunk, where the
order in which address neurons fire is the ranking). The three lists are merged by **reciprocal rank fusion**,
a **cross-encoder** rereads the question with each shortlisted chunk and sorts them, and the top 10 are returned.
Optionally, the reranker's verdicts are fed back to the SNN as a reward and change some of its synapses
(**R-STDP**), so the memory can learn from use without re-encoding anything.

### Storing a chunk

```
 file ──chunker──► chunk text + byte range
                        │
                        ├─► pointer table (SQLite): chunk_id, file_path, start_byte, end_byte, section, file_hash, text
                        ├─► embedding store: row chunk_id = BGE-large vector (1,024 numbers)
                        ├─► BM25 index: word counts of the chunk
                        └─► SNN: a new address neuron for chunk_id, wired to the feature neurons the chunk activates
                              (its entity strings, its 3 nearest concept prototypes, its population code)
```

### Answering a question

```
 question text + its BGE-large embedding
     │
     ├── BM25 ──────────────► top 100 (LoCoMo: 50) chunk_ids ─┐
     ├── dense cosine ──────► top 100 (50) ───────────────────┤
     └── SNN: feature neurons → address neurons → spikes ─────┤ (only the neurons that fire, in firing order)
                                                              ▼
                                   RRF: score(c) = Σ w / (60 + rank)  → shortlist: top 100 (LoCoMo: 30)
                                                              ▼
                                   cross-encoder scores every (question, chunk) pair → sorted → top 10
                                                              ▼
              hits: chunk_id, rank, score, spike time, rank in each retriever, file_path, bytes, section,
                    file_hash, text, the chunk's dense embedding  +  one context embedding for the whole answer
                                                              │
                         (learn=True) reward from the reranker → R-STDP on word → address synapses
```

---

## 2. Every file and important function (`hybrid_memory/`)

Line numbers are those of the current files.

### Storage

| Where | What it does | In → out | How |
|---|---|---|---|
| `chunk_store.py:57` `ChunkStore` | the pointer table | – | SQLite table `chunks`, columns in the exact order of the specification, plus `text_path`, `deleted`, `created_at` (schema at line 31) |
| `chunk_store.py:87` `add_chunk` | store one chunk | pointer fields → `chunk_id` | the next id is kept in table `meta` (`next_id`, line 76), never derived from `MAX(chunk_id)`, so ids are never reused even after deletions; an explicit id must be ≥ next_id |
| `chunk_store.py:112` `mark_deleted` | a file changed or was removed | file_path → deleted ids | sets `deleted = 1`; the rows stay |
| `chunk_store.py:149` `read_source` | the text from disk | chunk_id → text | reads bytes `[start, end)` of `text_path`, decodes UTF-8, warns if the file's SHA-256 no longer matches |
| `chunk_store.py:170` `paragraph_chunks`, `:196` `contiguous_chunks` | chunkers | text → (start, end, section, text) | blank-line paragraphs (+ Markdown headings as `section`); the contiguous one tiles the file with no gaps |
| `chunk_store.py:212` `extract_text` | PDF / DOCX | path → text | optional `pypdf` / `python-docx`; the text is saved as a sidecar `<file>.txt`, whose path goes in `text_path` |
| `prepare_sources.py:44` `prepare_locomo` | benchmark sources | `work/chunks.json` → `sources/locomo/conv_<i>.txt`, `stores/locomo/memory.sqlite` | one turn per line `D3:5<TAB>text`; chunk_id = global index in `work/chunks.json` |
| `prepare_sources.py:76` `prepare_limit` | LIMIT sources | `data/<limit>/` → `sources/…/corpus.txt`, store, `work_limit*/` | one document per line; writes `split.json` (200 tuning queries, seed 0; halves A/B of the other 800, seed 1) |
| `embedding_store.py:16` `EmbeddingStore` | dense vectors | – | float32 matrix, row = chunk_id; `from_work` (line 37) loads `work*/emb.f32` |

### Retrievers

| Where | What it does | In → out | How |
|---|---|---|---|
| `bm25.py:38` `tokenize` | words | text → tokens | lowercase, `[a-z0-9]+('[a-z0-9]+)*` (apostrophes only inside words), scikit-learn's 318 English stop words, optional light stemmer (line 30) |
| `bm25.py:82` `BM25._build` | weights | – | `idf = ln(1 + (N − df + 0.5)/(df + 0.5))` (line 89); per-document length norm `k1(1 − b + b·|d|/avgdl)` (line 92); weight matrix terms × docs (line 94), recomputed lazily after `add` |
| `bm25.py:116` `search` | ranking | question text → [(chunk_id, score)] | sparse dot product; zero scores are not returned; ties by chunk_id |
| `dense.py:13` `DenseRetriever` | cosine | embedding → [(chunk_id, cosine)] | float64 (in float32, 25 of 1,536 LoCoMo questions had near-ties flip against `cosine_ranker`) |
| `snn_memory.py:113` `FeatureSNNMemory` | the SNN | see section 3 | – |
| `retrievers.py:22,29,35` `bm25_for`, `dense_for`, `snn_for` | build one retriever for a benchmark memory | – | used by tuning, benchmark, learning and trace, so all four build the same thing |

### Fusion, reranking, reward, the unit

| Where | What it does | In → out | How |
|---|---|---|---|
| `fusion.py:12` `rrf` | merge lists | lists → [(chunk_id, score)] | `w / (60 + rank)` summed over lists (line 23), ranks from 1; ties keep first appearance (same as `locomo_benchmark.rrf`) |
| `rerank.py:21` `BenchReranker` | cross-encoder with disk cache | (question index, chunk_id) pairs → scores | subclass of `locomo_benchmark.Reranker`; LoCoMo max_length 256 (the existing cache), LIMIT 512 with its own cache file; saves every 2,048 new pairs (line 59) and retries if OneDrive locks the file (line 50) |
| `rerank.py:82` `TextReranker` | the same for live use | (question text, [(chunk_id, text)]) → scores | in-memory cache |
| `reward.py:18` `reranker_rewards` | reward | reranker scores + SNN firing order → {chunk: ±1} | +1: reranker top 3 with logit > 0 (line 25); −1: in the SNN's top 10 but outside the reranker's top 20 and below 0 (line 31) |
| `reward.py:36` `oracle_rewards` | upper bound only | gold + SNN order → rewards | +1 gold, −1 the SNN's non-gold top 10 |
| `memory_unit.py:54` `MemoryUnit` | the unit | – | owns the store, embeddings, BM25, dense, SNN, reranker |
| `memory_unit.py:88` `ingest_file` | store a file | path → new chunk_ids | unchanged hash: nothing; changed: old chunks deleted and silenced (line 117), new ones added |
| `memory_unit.py:142` `query` | answer a question | text (+ embedding) → `MemoryResult` | lists → RRF (line 149) → reranker over the shortlist plus the SNN's top 10 (line 153) → hits with pointers and embeddings; context embedding = softmax(reranker score)-weighted mean of the hits' embeddings, L2-normalised |
| `memory_unit.py:180` `feedback` | learn | text + result → synapses changed | `reranker_rewards` → `FeatureSNNMemory.feedback` |
| `memory_unit.py:188,207` `save`, `load` | persistence | folder | embeddings `.f32` + JSON header, BM25 and SNN state (pickle), config JSON, the SQLite file |

### Experiments

| File | What it does |
|---|---|
| `bench_data.py` | loads a benchmark into "settings" (memories) with gold chunk_ids and the tune / report split (LoCoMo: conversations 1–3 tune; LIMIT: `split.json`) |
| `tune_snn.py:73` `run` | the three tuning steps (section 6) |
| `hybrid_benchmark.py:53` `run_setting`, `:133` `main` | every method on every question; ablation rows use θ = 1e-3 and switch tuned-off groups back on (lines 79–80) |
| `hybrid_compare.py` | paired bootstrap, sign-flip permutation, McNemar (reuses `compare.py`) |
| `learning.py:96` `System`, `:185` `tune`, `:226` `main` | the learning experiment; `count` mode estimates reranker pairs without scoring |
| `learning.py:51` `fresh_copy` | a learning copy of a built SNN that shares the fixed synapse matrices |
| `trace.py` | the trace in section 4 |
| `export_pairs.py`, `colab_rerank.py` | score reranker pairs on a Colab GPU and merge them back (checked against the laptop) |
| `embed_resumable.py` | resumable BGE embedding (identical to `Embed_modeles/embed_model.py` up to 1.5e-7) |
| `make_tables.py` | `docs/HYBRID_TABLES.md` from the result files |
| `stage2_check.py`, `stage3_check.py` | the development checks (BM25 vs brute force; first SNN numbers) |

---

## 3. The SNN, piece by piece

All code is in `snn_memory.py`. The network has two layers: **feature neurons** (inputs, in four groups) and
**address neurons** (outputs, exactly one per chunk, index = chunk_id). It stores **no text**: the only strings
in its state are the two feature vocabularies (entity strings and words); a test checks this.

### 3.1 Entity group (lines 85, 229–241, 286–292)

**Plain:** one neuron per name-like string seen in any chunk. A chunk connects to the neurons of the strings it
contains; a question switches on the neurons of the strings it contains.

**Details.** `entities(text)` (line 85) collects runs of capitalised or numeric tokens, drops leading stop words
("Who", "The"), and returns the whole run with weight 1.0 and, for multi-word runs, each word with 0.5. Storing
(line 229): synapse entity → chunk with that weight; `entity_df` counts how many chunks contain each string.
Querying (line 286): rate = query weight × idf, then the rates are divided by their sum, with
`idf = ln(1 + (N − df + 0.5)/(df + 0.5))` (line 261, the BM25 formula). An optional length scale
`1 / n_entities^ent_norm_power` (line 264) was tuned to 0 everywhere, i.e. off.

**Worked example (trace, LIMIT question 3, "Who likes Holland Lops?", N = 50,000):**

| neuron | string | query weight | df | idf | weight × idf | rate (÷ 22.72) |
|---|---|---|---|---|---|---|
| 54 | "holland lops" | 1.0 | 2 | 9.904 | 9.904 | 0.5205 |
| 55 | "holland" | 0.5 | 8 | 8.680 | 4.340 | 0.2281 |
| 56 | "lops" | 0.5 | 3 | 9.567 | 4.784 | 0.2514 |

The two people who like Holland Lops contain all three strings with the same weights, so they get the most input.
People *named* Holland (Holland Cap, Holland Pettet, …) only get "holland".

### 3.2 Concept group (lines 175–199)

**Plain:** a few hundred "topic" neurons; each chunk connects to the 3 topics it is closest to.

**Details.** Spherical k-means (8 iterations) on the centred, normalised chunk embeddings, with C = M/25 clipped to
16…512 prototypes (line 176): 25 for a 629-turn LoCoMo conversation, 235 for pooled LoCoMo, 512 for LIMIT. Synapse
weight = cosine similarity to the prototype (negative values clipped to 0). The question activates its 3 nearest
prototypes with rate = similarity (trace, LIMIT q 3: #180 0.301, #443 0.208, #2 0.181). Online adaptation of
the prototypes exists (line 194) but is off (decision 4 in section 5).

### 3.3 Population group (lines 134–137, 161–173, 220–224, 294–295)

**Plain:** a fixed random "expansion" of the 1,024-number embedding into tens of thousands of neurons, of which
only the most active few hundred are kept. Two texts with similar embeddings switch on overlapping sets.

**Details.** A sparse random matrix with `n_pop` rows; each row reads `pop_fan_in = 16` random embedding
dimensions with random signs ±1 (line 134). The embedding is centred on the stored mean and normalised (line 155),
projected, and only the `pop_k` largest outputs are kept (k-winners-take-all, line 169), clipped at 0 and divided
by the largest (line 171), so values are in [0, 1]. Chunk synapse weight = value / `pop_k` (line 224). The
question's code is used as rates, divided by their sum (line 295).

**Tiny example (illustrative numbers).** Embedding (centred, normalised) x = (0.6, −0.2, 0.5, −0.6); 6
population neurons with fan-in 2: n1 = x1 − x3 = 0.1, n2 = x2 + x4 = −0.8, n3 = x1 + x3 = 1.1, n4 = −x2 + x4
= −0.4, n5 = x3 − x4 = 1.1, n6 = x1 − x2 = 0.8. With `pop_k` = 2 the winners are n3 and n5 (1.1 each), values
1.0 and 1.0; every other neuron is silent. A second text whose winners are n3 and n6 shares one of two neurons:
its overlap is what the address neuron measures.

The score this group gives a chunk is the overlap of two sparse codes, a non-linear function of the embedding.
That is the property that was supposed to let it escape the rank-d limit (section 7.1 explains why it did not).

### 3.4 Word group (lines 298–300, 380–413)

**Plain:** one neuron per content word that has appeared in a question that received feedback. These synapses
start at zero; they are the only ones that learning changes.

Content words (line 79): lower-case tokens that are not in the draft's stop list (which includes "who", "likes",
"like") and longer than one character. Rate = 1/n over the question's known content words.

### 3.5 The address neuron: input current, normalisation, threshold, first spike

**Input current** (line 303):

  I_c = Σ_groups gain_g · N_g( Σ_f W_g[f, c] · r_f )

where N_g is the per-group normalisation: with `group_norm = True` each group's contribution is divided by its
own maximum over all live chunks (line 317), so every group's best chunk gets exactly 1 × gain; with
`group_norm = False`, N_g is the identity (the plain sum of the specification). Deleted chunks get 0 (line 323).

**Global normalisation** (line 326): I′_c = I_c / max_c I_c. The best chunk gets I′ = 1. Dividing every current
by the same positive number cannot change their order (a test checks it on 300 questions).

**Leaky integrate-and-fire with constant input from t = 0 and V(0) = 0:** τ dV/dt = −V + I′, so
V(t) = I′ (1 − e^(−t/τ)). It reaches the threshold θ when e^(−t/τ) = 1 − θ/I′, i.e.

  **t_c = τ · ln( I′_c / (I′_c − θ) )** for I′_c > θ, and never if I′_c ≤ θ (line 338).

**Why first-spike time ranks the chunks.** t is a strictly decreasing function of I′ (more input → reaches θ
sooner), so firing order = order of the input currents, and neurons whose input is below θ × (the best input)
never fire at all: true sparsity.

**Worked example (τ = 20 ms, θ = 0.3).** I′ = 1: t = 20 · ln(1 / 0.7) = 7.13 ms. I′ = 0.629:
t = 20 · ln(0.629 / 0.329) = 12.96 ms. I′ = 0.226: silent (below 0.3). These are exactly the numbers in the
LoCoMo trace (chunks 1999, 1705 and the gold chunk 1542; section 4.2).

**Global inhibition** (line 341): an inhibitory neuron counts output spikes and stops the readout after
`top_k` spikes (the benchmark uses 100 on LIMIT, 50 on LoCoMo). In the per-conversation trace of LoCoMo
question 489, 87 neurons are above θ, 50 fire, and 37 are stopped by the inhibition.

**The Euler check** (`simulate_lif`, line 355) integrates the same equation with dt = 1 ms, the same I′ and θ,
and must give the same order (ties in a step ordered by V). It does, on 300 questions under three settings.
(The draft used an absolute θ = 1e-3, under which almost every neuron fired in the first 1 ms step, so the
check could not test anything; decision 5.)

### 3.6 R-STDP: how learning changes the weights (lines 380–413)

For one question, after the reranker has judged the shortlist:

  ΔW[f, c] = η · r_c · pre_f · post_c, clipped to [−w_max, w_max] (w_max = 2)

* pre_f = 1/n for each of the question's n content words (a new word gets a new neuron, line 393);
* post_c = e^(−t_c / τ_stdp) if chunk c fired at t_c (τ_stdp = 20 ms): earlier spike → more credit;
* **teacher spike**: a chunk with r = +1 that did not fire gets post = `teacher` = 0.5, so the memory can learn
  something it missed;
* r_c from `reward.py` (section 2) or, as an upper bound, from the gold labels.

**Worked example (real, LIMIT learning, trace `limit learn word_gain=0.01 eta=0.5`).** "Who likes Levels?" has
one content word, "levels"; the right person, chunk 2, fired at 7.13 ms and the reranker put it in its top 3
with a positive score: ΔW = 0.5 × (+1) × 1 × e^(−7.13/20) = 0.5 × 0.700 = **+0.3500**, which is the weight
printed for 'levels' → chunk 2. "Who likes A cappella music?": the right person did *not* fire, because the
question has no entity at all ("A" is a stop word and "cappella music" is lower case), so the teacher trace applies: 0.5 × 1 × ½ × 0.5 = +0.125 on each of "cappella" and
"music"; after learning the SNN ranks that person #1 (it was not in its list before).

With `group_norm = True` (LoCoMo) the word group is divided by its own maximum, so the size of η does not
matter, only the relative weights (seen in tuning: η = 0.5, 0.1, 0.02 gave identical results).

---

## 4. Two questions, end to end

Reproduce: `python -m hybrid_memory.trace limit 3` (88 s and 325 s in two runs, almost all of it building the
50,000-chunk SNN) and
`python -m hybrid_memory.trace locomo 489` (1 s); `setting=pooled` for the pooled LoCoMo memory (7 s). Seed 1,
the tuned settings of `tuning/<dataset>.json`, reranker scores from the benchmark's cache.

### 4.1 LIMIT, report query 3: "Who likes Holland Lops?"  (gold: chunks 0 Olinda Posso and 4 Julia Matsil)

Settings: plain sum (group_norm off), gains entity 0.01 / concept 0 / population 1, θ = 0.3, n_pop 65,536,
pop_k 1,024; RRF weights BM25 1, dense 1, SNN 2.

**Feature neurons:** the three entity neurons of section 3.1 (rates 0.5205 / 0.2281 / 0.2514); 1,024 of 65,536
population neurons (largest rate 0.0017); concepts #180, #443, #2 (gain 0, no effect); no word neurons yet.

**Address neurons** (input by group, after gains):

| chunk | gold | entity | population | I total | I′ | spike | status |
|---|---|---|---|---|---|---|---|
| 4 | ✓ | 0.0076 | 1.46e-05 | 0.00762 | 1.0000 | 7.13 ms | fired #1 |
| 0 | ✓ | 0.0076 | 7.51e-06 | 0.00761 | 0.9991 | 7.14 ms | fired #2 |
| 23628 Raegan Lops | | 0.00126 | 3.23e-05 | 0.00129 | 0.1693 | – | silent |
| 2294 Holland Shagoury | | 0.00114 | 4.23e-05 | 0.00118 | 0.1553 | – | silent |
| 2479, 38990, 7773, 44473, 48924 (other people named Holland) | | ≈ 0.0011 | | ≈ 0.0012 | 0.1550 … 0.1520 | – | silent |

49,999 neurons get some input, **only 2 exceed θ**, both fire, the inhibition stops nobody. The population code
adds ~1e-5 against the entity group's 0.0076: in this setting the SNN is an entity matcher. (Note that the two
right people get *less* population input than Raegan Lops or Holland Shagoury: the embedding does not point
to them.)

**Lists, fusion and reranker:**

| chunk | gold | BM25 | dense | SNN | RRF = bm25 + dense + snn | RRF # | reranker | final |
|---|---|---|---|---|---|---|---|---|
| 23628 Raegan **Lops** | | 3 | 43 | – | 0.01587 + 0.00971 + 0 = 0.02558 | 7 | **3.410** | **1** |
| 4 Julia Matsil | ✓ | 2 | – | 1 | 0.01613 + 0 + 0.03279 = **0.04892** | **1** | 3.146 | 2 |
| 38990 **Holland** Cap | | 4 | 1 | – | 0.03202 | 3 | 2.440 | 3 |
| 2479 **Holland** Campochiaro | | 5 | 9 | – | 0.02988 | 6 | 2.238 | 4 |
| 0 Olinda Posso | ✓ | 1 | – | 2 | 0.01639 + 0 + 0.03226 = 0.04865 | 2 | 2.173 | 5 |

(SNN share: 2 / (60 + 1) = 0.03279.) **Why the answer lost after reranking:** BM25 and the SNN both had the two
right people on top, and RRF put them #1 and #2. Dense did not have either in its top 100 (its #1 is "Holland
Cap", and three of its top 4 are people named Holland). The cross-encoder then scored "Raegan **Lops**" and "**Holland** Cap" higher than the right
answers: it matches the query words against the *person's name*, not against the list of things they like. Final
recall@2 = 0.5 (one right person in the top 2), recall@10 = 1.0.

### 4.2 LoCoMo, held-out question 489: "What inspired Joanna's new screenplay on 25 February, 2022?"  (gold: chunk 1542 "Joanna: Thanks, Nate! It was inspired by personal experiences and my own journey of self-discovery.")

Memory: conversation 4 (629 turns). Settings: group_norm on, gains entity 0 / concept 0 / population 1 (the
tuning switched entity and concept off per conversation), θ = 0.3, n_pop 16,384, pop_k 1,024; RRF weights 1/1/1.

**Feature neurons:** none of the question's entity strings exists in the memory ("joanna's" with the possessive
does not match "joanna"; "february" and "2022" never occur in turns, the dates are in the session headers);
1,024 of 16,384 population neurons; concepts #17 0.464, #0 0.376, #3 0.276 (gain 0).

**Address neurons:** all 629 get input, 87 are above θ, 50 fire, 37 are stopped by the inhibition.

| chunk | population (= I) | I′ | spike | status |
|---|---|---|---|---|
| 1999 "I am writing another movie script!…" | 1 | 1.0000 | 7.13 ms | fired #1 |
| 1705 "Thinking back to the tough times…" | 0.629 | 0.6289 | 12.96 ms | fired #2 |
| 1475 "Woo! I finally finished my first full s…" | 0.623 | 0.6230 | 13.14 ms | fired #3 |
| … | | | | |
| **1542 gold** | 0.226 | 0.2264 | – | **silent (< θ)** |

The population code finds turns that *sound like* the question (screenplay, writing), not the one that answers it.

**Lists, fusion and reranker:** gold 1542 is BM25 #7, not in dense's top 50, not fired by the SNN. Its RRF score
is 1/(60+7) = 0.01493, rank #45, below the shortlist's last score 0.02262 (#30): **the reranker never sees it.**
The final #1 is chunk 1972 (reranker 0.294, not gold).

**Why it lost, exactly:** without the SNN (plain BM25 + dense RRF) the gold turn is #25, inside the shortlist,
and its reranker score is **1.005**, higher than anything in the system's shortlist: the standard hybrid answers
this question at hit@1. Adding a third list in which the gold is absent gives every turn the SNN fired an extra
vote, which pushes the gold from #25 to #45. This is the mechanism behind the small but significant hit@1 loss on
LoCoMo (section 7.4): a third retriever that mostly repeats dense's opinion crowds out what only BM25 found.

**The pooled memory** (`setting=pooled`, entity gain 0.25): the entity group finds only "25" (in 2 unrelated
turns, rate 1.0). 5,881 of 5,882 neurons are above θ = 0.01, 50 fire, 5,831 are stopped by the inhibition (the
gold one among them, at 0.70 ms). The gold is BM25 #31, RRF #62: also not shortlisted (without the SNN: #53, also
outside).

### 4.3 Learning traces

`python -m hybrid_memory.trace locomo learn` and `… limit learn word_gain=0.01 eta=0.5` (`reward=oracle` for the
upper bound) run one feedback pass over half A (seed 1) and print the largest synapses and the moved rankings.
Results in section 8.

---

## 5. Every decision, and where it departs from prompt 2 or the draft

| # | Decision | Why | What it changed |
|---|---|---|---|
| 1 | population code in batches (line 164) | the draft built an n × 8,192 dense matrix: 3.2 GB for 50,000 chunks | nothing in the results; makes full LIMIT possible |
| 2 | address neuron index = chunk_id; deleted chunks masked (`live`, line 140) | the specification; the draft indexed by position and had no deletion | deleted chunks never fire (tested) |
| 3 | ties broken by chunk_id (line 352) | reproducibility | none measurable |
| 4 | concept adaptation off by default | adapting moves prototypes away from synapses already fixed for older chunks | – |
| 5 | divisive normalisation I/max + relative θ, shared by `retrieve` and `simulate_lif` | the draft's absolute θ = 1e-3 let almost everything fire in the first 1 ms step | θ now means "fraction of the best input"; the Euler check is meaningful; order unchanged (tested) |
| 6 | entity length normalisation kept as `ent_norm_power` | documented and tunable | tuned to 0 everywhere (off) |
| 7 | **per-group normalisation `group_norm`** (beyond the six approved fixes) | in the plain sum the population group was ~1/64 of the entity group, so "all groups" was entity matching only (first LoCoMo check: all groups recall@10 0.074 vs population alone 0.463) | chosen per dataset on tuning questions: on for LoCoMo, off for LIMIT |
| 8 | synapses stored as NumPy arrays | Python lists would need ~4 GB on full LIMIT | – |
| 9 | ablation rows at θ = 1e-3, tuned-off groups switched back on | otherwise the ablations measure the threshold, and "population + concept" = "population only" when concept gain is 0 | the ablations measure each group's ranking |
| 10 | per-group gains, θ, BM25 k1/b, RRF weight tuned in three steps on tuning questions only | prompt 2: tune only on LoCoMo 1–3 and a 200-query LIMIT split | section 6 |
| 11 | MRR tie-breaker in tuning | many settings tie at recall 1.000 on LIMIT | picks a defined winner (sometimes an odd one: entity gain 0.01) |
| 12 | `pop_k` capped at 1,024 | larger codes stop being sparse | LoCoMo still prefers the edge value |
| 13 | reranker: LoCoMo max_length 256 (to reuse the cache), LIMIT 512 | prompt 2 | – |
| 14 | the reranker also scores the SNN's own top 10 | otherwise a −1 reward cannot be given to a chunk the fused shortlist dropped | a few extra pairs per question |
| 15 | learning on LoCoMo uses the pooled memory | per conversation, feedback on conversations 1–3 cannot reach 4–10 | – |
| 16 | word gain and η tuned for learning (`learning.py:185`) | the draft's defaults (word gain 1, η 0.5) damaged retrieval on limit-small (unseen 1.000 → 0.802) | LIMIT tuning chose learning off; the runs shown use the least harmful active setting, labelled as such |
| 17 | dense in float64 | float32 flipped 25 near-ties against `cosine_ranker` | identical lists on all 1,536 questions |
| 18 | own `embed_resumable`, Colab for the full-LIMIT embeddings and 345,485 reranker pairs | the laptop slept and throttled (1.1–1.9 texts/s instead of 2.8) | checked: embeddings to 6.6e-7, reranker scores to 1.5e-5 |

---

## 6. Tuning: what each knob does, what was tried, what won

All on tuning questions only (LoCoMo conversations 1–3, 383 questions; LIMIT the 200-query split). Numbers from
the tuning logs (`logs/tuning_<dataset>.log`) and `tuning/<dataset>.json`.

**Step A, population code alone (n_pop × pop_k, 25 combinations, `tune_snn.py:86`).** n_pop is how many
population neurons exist; pop_k how many are active per text. Criterion recall@10 (LoCoMo) or recall@2 (LIMIT).

| | pop_k 64 | 256 | 1,024 | winner |
|---|---|---|---|---|
| LoCoMo per conversation, n_pop 16,384 | 0.485 | 0.639 | **0.664** | 16,384 / 1,024 |
| LoCoMo pooled, n_pop 32,768 | 0.443 | 0.596 | **0.624** | 32,768 / 1,024 |
| limit-small, n_pop 16,384 | 0.070 | 0.133 | 0.150 (512: **0.168**) | 16,384 / 512 |
| full LIMIT, every combination | 0.000–0.007 | | | noise (65,536 / 1,024) |

What it tells us: **more active neurons is always better** (at every n_pop, recall rises with pop_k), i.e. the
less sparse and more embedding-like the code, the better it retrieves. The sparse code's selling point, sparsity,
is what costs it. n_pop matters much less. For comparison, dense on the same LoCoMo tuning questions:
recall@10 0.708 per conversation, 0.672 pooled (HYBRID_TABLES.md, tuning rows).

**Step B, mixing the groups (`tune_snn.py:99–107`):** group_norm on/off × ent_norm_power 0 / 0.25 / 0.5 ×
entity gain × concept gain, criterion as in step A, θ = 1e-3.
* LoCoMo per conversation: the best is **entity 0, concept 0** (0.664) under every variant: adding names or
  topics only hurts.
* LoCoMo pooled: entity 0.25, concept 0.15, group_norm on: 0.642 vs population alone 0.624, a small gain.
* With group_norm off, any concept gain ≥ 0.01 collapses LoCoMo to ~0.2–0.3 (e.g. 0.268): concept inputs are
  orders of magnitude larger than population inputs, so they drown them. This is why group_norm exists.
* LIMIT: every setting with entity gain > 0 reaches recall@2 ≈ 1.0 (limit-small 1.000, full LIMIT 1.000 with
  group_norm off; 0.983 on): the entity group alone solves LIMIT. The MRR tie-breaker picked entity 0.01.

**Step C, BM25 and fusion (`tune_snn.py:135–159`):** k1/b ∈ {(0.9, 0.4), (1.2, 0.75)}, θ ∈ {0.01, 0.05, 0.1,
0.2, 0.3}, SNN RRF weight ∈ {0.5, 1, 2}; criterion: recall of the fused list at the reranker depth.
* BM25 settings barely matter (LoCoMo 0.658 vs 0.645 BM25 recall@30; LIMIT tied).
* On LoCoMo **θ does nothing** (0.864 for every θ per conversation): more than 50 neurons are above θ even at
  0.3, so the inhibition (50 spikes), not the threshold, decides the list length.
* On LIMIT θ matters a lot (limit-small 0.858–0.895 at θ 0.01 vs 0.995 at θ 0.3): a high θ keeps only the 2 entity
  matches, so the SNN's list is short and precise and is not diluted by population noise.
* The fused list gains: LoCoMo per conversation 0.831 → 0.864, pooled 0.808 → 0.845, full LIMIT 0.968 → 1.000.

**Learning knobs (`learning.py:202`):** word gain {0, 0.01, 0.03, 0.1, 0.3, 1} × η {0.5, 0.1, 0.02}. LoCoMo
chose 0.1 (B′ 0.835 → 0.841); limit-small and full LIMIT chose 0 (no headroom; every active setting harmed).

---

## 7. Results and surprises, with the best explanation

Numbers: report questions only, mean of 3 SNN seeds (`docs/HYBRID_RESULTS.md`).

### 7.1 The population code fails on LIMIT

Full LIMIT recall@2 / @100: population 0.004 / 0.032, dense 0.005 / 0.034 (p = 0.76 / 0.65).
**Explanation.** The population code is a fixed function of one vector: random projection and k-WTA approximate
the angle between embeddings (it is close to a locality-sensitive hash), so two codes overlap roughly as much as
the embeddings are similar. The score is non-linear in the embedding, so the rank-d argument no longer applies
literally, but *information* cannot be created: if BGE-large's single vector for "Who likes Holland Lops?" does
not keep which of ~50 liked items matter, no function of that vector can recover it. Step A shows the same thing
from the other side: the more the code resembles the embedding (larger pop_k), the better, and it never passes
dense. This fits Archish S et al.'s reading (the problem is what the embedding keeps, not only its dimension).

### 7.2 The entity group "solves" LIMIT

Entity only: recall@2 0.996, above BM25 0.925. It matches "holland lops" as one unit (trace: rate 0.52 on the
phrase neuron, in 2 chunks), whereas BM25 adds up "holland" and "lops" separately and so also likes people named
Holland. It is phrase matching: a keyword method with phrase awareness, not neural retrieval.

### 7.3 Name neurons fail on LoCoMo

Entity only on LoCoMo: recall@10 0.122 per conversation. The trace shows why: the names in questions are the
speakers, who appear in almost every turn of their conversation (high df, low idf); possessives ("Joanna's") do
not match the stored "Joanna"; the dates in questions ("25 February, 2022") are not in the turns at all; and
sentence-initial capitals ("Hey", "Thanks") create junk entities. LoCoMo questions are about *events*, which
are not capitalised.

### 7.4 On LoCoMo the third retriever costs hit@1

After reranking: per conversation hit@1 0.521 vs 0.532 (p = 0.005), recall@10 tied. Trace 4.2 shows the
mechanism: the SNN's list overlaps dense's (both come from the embedding), so adding it gives extra votes to
embedding-like turns and pushes turns that only BM25 found out of the 30-turn shortlist.

### 7.5 The reranker hurts on LIMIT

Proposed system recall@2 0.966 → 0.726 after reranking; BM25 0.925 → 0.875. Trace 4.1: the cross-encoder
(trained on MS MARCO web passages) matches the query terms against the person's *name* ("Raegan Lops",
"Holland Cap" scored above the right people). LIMIT documents are lists of ~50 items after a name, a format the
model never saw. Reward errors agree: 40% of its +1 rewards on full LIMIT go to wrong people.

### 7.6 The tuning-question gain disappears on held-out questions

Pooled LoCoMo after reranking: tuning conversations recall@10 0.764 vs 0.744 (p = 0.013), held-out 0.727 vs
0.731 (tie). **Explanation:** the settings were the best of many combinations on the same 383 questions (25 + 120
+ 17 combinations in the three steps), so part of their advantage is the selection itself (the winner's curse),
and the SNN's real contribution is small. Held-out conversations measure only the real part.

### 7.7 What did work

The SNN repairs equal-weight BM25 + dense on LIMIT (fused recall@2 0.419 → 0.966, and still +0.006 after the
reranker, p = 0.008); the pointer table, deletion, save/load and the dense-embedding output all work and are
tested; the spiking readout is exact (Euler = analytic = current order).

---

## 8. Learning: what it learned

From the learning traces (seed 1, half A) and `results/*_learning*.json` (3 seeds).

**LoCoMo, reranker reward (word gain 0.1):** 730 rewards of +1 (491 = **67% on non-evidence turns**), 691 of −1
(2 on evidence); 5,682 synapses (2,801 positive, 2,881 negative). The largest are on **speaker names**:
'gina' → chunk 696 −0.897, 'melanie' → chunk 166 +0.895, 'jon' → chunk 451 +0.784, 'camping' → chunk 202
+0.731. 168 of 383 questions moved: fused list 39 up, 19 down; e.g. "When did Maria adopt Shadow?" fused
#27 → #13; "How often does John work out with his family?" fused #29 → dropped out.

**LoCoMo, oracle reward:** 519 × +1, 3,523 × −1; 15,119 synapses, 13,416 of them negative. The largest is
'maria' → chunk 919 **−1.288**, and chunk 919 is the *evidence* of an A question: the same word "maria"
rewarded it for one question and punished it for many others. 231 questions moved (116 up, 12 down), e.g.
"When did Gina team up with a local artist…" SNN not listed → #2, fused → #7. Across 3 seeds the SNN's own
recall@10 on A rises 0.624 → 0.797, the reranked result only 0.764 → 0.774, unseen questions unchanged.

**Full LIMIT, reranker reward (word gain 0.01, η 0.5):** 990 × +1 (396 = **40% wrong**), 52 × −1 (8 = 15% on
the right people); 1,552 synapses (1,477 positive); typical weight +0.3500 (section 3.6). 11 of 400 questions
moved (4 up, 7 down): "Who likes A cappella music?" SNN not listed → #1, fused #68 → #2; but "Who likes Willow
Trees?" fused #1 → #4 (a wrongly rewarded person now competes). **Oracle:** 20 moved, all up; with the oracle the
improvement also holds for reworded queries ("Which people like X?", "Who is fond of X?"), because the synapses
sit on the attribute words, which the rewording keeps.

**How often the reward was wrong:** +1 on non-evidence 67% (LoCoMo; partly unlabelled but relevant turns),
40% (full LIMIT; labels complete, so real errors), 5% (limit-small); −1 on evidence 0.4%, 15%, 0%.

**Why learning does not generalise:** a synapse links one *word* to one *chunk*. Words that recur across
questions (speaker names, "trees") carry the lesson of one question into others, where it is wrong; words that
are specific to one question never recur in another, so nothing transfers. The reranked result barely moves
because the reranker reorders the same shortlist whatever the SNN learned.

---

## 9. Limitations and open questions

* Only retrieval is measured: no LLM answers, no token savings.
* The SNN is simulated analytically (+ Euler check); no spiking simulator or neuromorphic hardware.
* limit-small (46 documents) cannot separate methods at recall@10/100 or after reranking.
* LoCoMo questions are clustered by conversation; the tests treat them as independent.
* Coarse tuning grids; `pop_k` at the edge of its grid on LoCoMo.
* Open: would a population code built from *several* embeddings (per sentence, per entity) or from token
  embeddings do better than one from a single vector? That is where new information could enter.
* Open: is the entity group's LIMIT advantage over BM25 anything more than phrase matching? A BM25 with phrase
  (bigram) terms is the fair baseline and has not been run.
* Open: would phrase- or entity-level plastic synapses (instead of single words) and excluding speaker names
  make learning transfer?
* Open: a reranker that handles list-like documents (or none at all on LIMIT-like data).

---

## 10. How to experiment

**Where the knobs are.** Every setting the benchmark uses is read from `tuning/<dataset>.json` (one block per
setting: `n_pop`, `pop_k`, `group_norm`, `ent_norm_power`, `gains`, `bm25_k1`, `bm25_b`, `theta`,
`rrf_weights`). Learning reads `tuning/<dataset>_learning.json` or `word_gain=` / `eta=` on the command line.
**Before experimenting, copy `results/` and `tuning/`** (the benchmark overwrites `results/<dataset>_*`).

Times measured in this project (3 SNN seeds unless stated; `seeds=1` is roughly a third of the SNN part):

| Goal | Command (cmd, project folder) | Time |
|---|---|---|
| see one question with your change | edit `tuning/<ds>.json`, then `python -m hybrid_memory.trace <ds> <q>` | LoCoMo 1 s (per conversation) / 7 s (pooled), LIMIT 88–325 s |
| rerun a benchmark without the reranker | `python -m hybrid_memory.hybrid_benchmark <ds> norerank` | retrieval part: limit-small 20 s, LoCoMo 114 s, LIMIT 309 s |
| with the reranker (cached pairs are free) | `python -m hybrid_memory.hybrid_benchmark <ds> dry`, then without `dry` | new pairs: 36–52 pairs/s on the laptop (LIMIT, max_length 512), or Colab (`export_pairs`) |
| significance | `python -m hybrid_memory.hybrid_compare results\<ds>_perq.csv main` | about 1 min |
| retune from scratch | `python -m hybrid_memory.tune_snn <ds>` | limit-small under 1 min; LoCoMo: step A 0.3–2.5 s per setting per conversation, 1.5–9 s pooled (a few minutes in all); LIMIT 31 min |
| learning | `python -m hybrid_memory.learning <ds> word_gain=0.1 eta=0.5` | limit-small 24 s, LoCoMo 170 s, LIMIT about 11 min (each: 3 seeds × 2 rewards) |
| learning examples | `python -m hybrid_memory.trace <ds> learn [reward=oracle] [word_gain=…]` | not timed separately (one pass, one seed: a fraction of the line above) |
| tests | `python -m pytest tests -q` | about 10 s |

**Experiments that would teach the most (in order):**

1. **Down-weight dense in the standard hybrid on LIMIT** (`rrf_weights` → dense 0.1, SNN 0). If BM25 + dense
   then matches the proposed system, the SNN's LIMIT gain is "don't let dense vote", nothing more.
2. **Phrase BM25 vs the entity group** (needs a few lines of code: add bigram tokens to `bm25.tokenize`). Tells
   whether the entity group adds anything beyond phrase matching.
3. **pop_k 2,048 / 4,096 on LoCoMo** (edit `pop_k`). If recall keeps rising toward dense's, it confirms that the
   population code is at best an approximation of the embedding.
4. **Remove speaker names from the learnable words** (needs a stop list in `snn_memory.content_words`) and rerun
   LoCoMo learning: tests whether name synapses are what blocks transfer.
5. **A different reranker on LIMIT** (e.g. a BGE reranker; change `DEFAULT_RERANKER` usage via
   `BenchReranker(model_name=…)`, new cache): tests whether the reranker's harm is MiniLM-specific.
6. **Learning with the oracle on a fresh memory, more passes** (`learning … ` run twice over A): how far
   memorisation can go before interference dominates.
