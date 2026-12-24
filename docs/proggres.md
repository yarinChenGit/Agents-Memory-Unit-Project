# Progress report: a hybrid spiking memory unit for LLM agents

*December 2026. Every number is taken from the project's documents: `docs/SYSTEM_WALKTHROUGH.md`,
`docs/BENCHMARKS_EXPLAINED.md`, `docs/HYBRID_RESULTS.md`, `docs/HYBRID_TABLES.md` and
`docs/THETA_EXPERIMENTS.md` (the next-steps section also uses `docs/EMBEDDER_EXPLAINED.md`). The source is
given in brackets after each table. All results are on held-out "report" questions unless stated.*

---

## 1. Summary

**What I built.** A memory unit for an LLM agent: it stores pieces of text ("chunks") and, for a question,
returns the few chunks that contain the answer, with a pointer to where each one came from. Inside, three
retrievers rank the chunks: BM25 (word matching), dense retrieval (BGE-large embeddings) and a spiking neural
network (SNN) of feature neurons and one "address" neuron per chunk, where the firing order is the ranking.
Their lists are merged (reciprocal rank fusion, RRF) and a cross-encoder reranks the shortlist. The reranker's
verdicts can be fed back to the SNN as a reward (R-STDP learning).

**What I ran.** Every method, with and without the reranker, on four benchmarks: LoCoMo (long conversations,
per conversation and pooled), full LIMIT (50,000 documents) and limit-small (46 documents). The SNN runs used
3 seeds, and I used paired significance tests and a strict tuning/report split. I also ran two threshold
experiments (θ = 0.2 and 0.4) and a learning experiment.

**Main findings.**

1. **On LIMIT, the SNN fixes the standard hybrid, but through keyword-like neurons.** BM25 + dense + SNN
   reaches recall@2 0.966 against 0.419 for BM25 + dense. The gain comes entirely from the SNN's *entity*
   neurons, which do exact phrase matching. The part of the SNN that sees only the embedding (the population
   code) ties dense retrieval (0.004 vs 0.005): **it does not escape the embedding limit.**
2. **On LoCoMo, the SNN adds nothing after reranking.** The reranker lifts every method by 15–18 points at
   hit@1. After it, my system is slightly *worse* than plain BM25 + dense at hit@1 (0.521 vs 0.532, p = 0.005).
3. **The reranker has opposite effects:** it is the biggest single gain on LoCoMo, and it hurts on LIMIT
   (0.966 → 0.726), because it is fooled by people's names.
4. **Learning memorises but does not generalise,** and the reranker's reward is often wrong (67% of its
   positive rewards on LoCoMo, 40% on full LIMIT go to non-evidence chunks).

**Next.** Put context into the LoCoMo chunks (session date, previous turn) and re-embed them; test whether
simply turning dense down on LIMIT matches the SNN; and try a population code built from several
embeddings.

---

## 2. The system

### What it is for

An agent should not reread its whole history for every question. The memory unit stores every chunk (a
conversation turn, a paragraph, a document) and returns only the few that matter. It returns pointers and
embeddings, so the agent can cite sources and reuse the vectors.

### The pipeline

```
 question text + its BGE-large embedding
     │
     ├── BM25 ──────────────► top 100 (LoCoMo: 50) chunk_ids ─┐
     ├── dense cosine ──────► top 100 (50) ───────────────────┤
     └── SNN: feature neurons → address neurons → spikes ─────┤ (only the neurons that fire, in firing order)
                                                              ▼
                       RRF: score(c) = Σ w / (60 + rank)  → shortlist: top 100 (LoCoMo: 30)
                                                              ▼
                       cross-encoder scores every (question, chunk) pair → sorted → top 10 to the LLM
                                                              │
                     (learn=True) reward from the reranker → R-STDP on word → address synapses
```
[Source: SYSTEM_WALKTHROUGH.md §1]

### How the SNN works

The SNN has two layers.

**Feature neurons**, in four groups:
- **entity**: one neuron per name-like string (capitalised or numeric runs), weighted by a BM25-style idf;
- **concept**: a few hundred topic prototypes (k-means on the embeddings); each chunk connects to its 3 nearest;
- **population**: a fixed sparse random expansion of the 1,024-number embedding into 16,384–65,536 neurons,
  of which only the most active `pop_k` (512–1,024) are kept;
- **word**: content words from questions that received feedback; these start at zero and are the only
  synapses that learning changes.

**Address neurons**: exactly one per chunk, indexed by its `chunk_id`. The SNN stores **no text**. A
`chunk_id` points into a pointer table (SQLite) that holds the file path, byte range, section, file hash and
text.

**Retrieval.**
1. A question switches on feature neurons, and each address neuron sums its **input current** I.
2. A global normalisation divides every current by the largest one, so the best chunk has I′ = 1.
3. A leaky integrate-and-fire neuron with constant input reaches the **relative threshold θ** at
   t = τ · ln(I′ / (I′ − θ)). Neurons with I′ ≤ θ never fire.
4. The **first-spike time is the ranking**: more input means an earlier spike, so the firing order is the order
   of the currents.
5. **Global inhibition** stops the readout after `top_k` spikes (50 on LoCoMo, 100 on LIMIT).

An Euler simulation of the same equations gives the same order on 300 questions.

**Learning (R-STDP).** After the reranker has judged the shortlist, the word → chunk weights change by
ΔW = η · reward · pre · post. Here post is larger for an earlier spike, and a "teacher" value lets a missed
chunk be learned. The reward is +1 for the reranker's confident top 3 and −1 for SNN picks that the reranker
rejects.

### What the memory returns

For each hit, the memory returns:
- chunk_id, rank, score and spike time;
- the chunk's rank in each retriever;
- the pointer: file, bytes, section and hash;
- the text and the chunk's dense embedding.

It also returns one **context embedding** for the whole answer: the reranker-weighted mean of the hits'
embeddings.

### Main design decisions

- **Relative θ with divisive normalisation.** The draft used an absolute θ = 10⁻³, under which almost every
  neuron fired in the first millisecond. Now θ means "a fraction of the best input".
- **Per-group normalisation.** Each feature group is divided by its own maximum. Without it, the groups differed
  by a factor of about 64, so "all groups" meant only entity matching. It is switched on for LoCoMo and off for
  LIMIT, as chosen in tuning.
- **Tuning only on tuning questions.** These are LoCoMo conversations 1–3 (383 questions) and 200 random LIMIT
  queries. I report only on the rest: 1,152 LoCoMo questions and 800 LIMIT queries.
- **Permanent chunk_ids and deletion.** Ids are never reused, and deleted chunks never fire. All of this is
  covered by 14 tests.

---

## 3. The benchmarks

**LoCoMo, per conversation.** LoCoMo has ten long two-person
conversations, generated by LLM agents and edited by people, with 369–689 turns each. Each question must find
the turn that answers it within its own conversation. I use only the evidence labels (retrieval) and four
categories: multi-hop, temporal, open-domain and single-hop. I skip the adversarial category, because it has no
answer turn.
- *Why it is a good test:* it is the realistic case for an agent's memory, with paraphrases, small talk and
  answers spread over sessions.
- *Limits:*
  - Dates sit only in the session headers, never in a turn, so "When did…" questions cannot be matched by
    content.
  - The evidence labels are incomplete: relevant turns that are not labelled count as wrong.
  - One question has an unreadable evidence id.
  - Questions cluster by conversation, so my confidence intervals are slightly too narrow.

**LoCoMo, pooled.** The same questions, but all 5,882 turns are in one memory. This is my own variant: a real
agent's memory holds everything it has seen.
- *Limit:* it adds little difficulty for dense retrieval. Its first result comes from the wrong conversation
  for only 33 of 1,152 questions.

**Full LIMIT.** Every document reads "Name likes A, B, C, … (45
items)", and each query is "Who likes X?" with exactly two right people. Only 46 of the 50,000 documents are
ever right, and the 1,000 queries use 1,000 different pairs of them.
- *Why it is a good test:* it was built to show the limit of single-vector embeddings, which is exactly the
  limit I hoped a spiking code might escape.
- *Limits:*
  - The right documents always contain the exact item, so keyword matching nearly solves it (BM25 recall@2
    0.925).
  - People's names often contain item words ("Holland Lops" vs Holland Cap or Raegan Lops). This "name trap"
    catches dense retrieval and the reranker.

**limit-small.** The same task with only the 46 documents that are ever right, so there is no haystack.
- *Limits:*
  - With 46 documents, recall@10 is easy (random 0.217) and recall@100 is automatic, so **only recall@2 is
    meaningful**.
  - The reranker's shortlist (100) is larger than the whole memory, so it always reorders all 46 documents.
    Every reranked row therefore shows the same 0.981: **those rows measure the reranker, not my system.**

| benchmark | size | what it tests | difficulty for dense | difficulty for keywords |
|---|---|---|---|---|
| LoCoMo, per conversation | 10 memories of 369–689 turns; 1,152 report questions | find the answering turn in a long chat | hard (hit@1 0.365) | hard (0.319) |
| LoCoMo, pooled | 1 memory of 5,882 turns | the same, among all conversations | hard (0.359) | hard (0.310) |
| full LIMIT | 50,000 documents; 800 report queries; 2 right each | return the exact right pair | very hard (recall@2 0.005) | easy (0.925) |
| limit-small | 46 documents; 800 report queries | the same, without distractors | hard (0.166) | easy (0.991) |

[Source: BENCHMARKS_EXPLAINED.md, "Comparison of all benchmarks" and §1–4]

---

## 4. The main experiments

**What I ran.** I ran every method, each with and without the cross-encoder reranker
(`ms-marco-MiniLM-L-6-v2`):
- BM25;
- dense (BGE-large cosine);
- BM25 + dense with RRF (the standard hybrid);
- the SNN with all groups, and its ablations: entity only, entity + word, population only, population + concept;
- the proposed system: BM25 + dense + SNN with RRF.

The reranker sees the top 30 on LoCoMo and the top 100 on LIMIT. The SNN runs used 3 seeds, and BM25 and dense
are deterministic. Comparisons are paired, question by question: a bootstrap (10,000 resamples, 95% interval),
a sign-flip permutation test and McNemar. All settings were chosen on tuning questions only.

### Full LIMIT (800 report queries)

| method | recall@2 | recall@100 | recall@2 + rerank |
|---|---|---|---|
| BM25 | 0.925 | 0.963 | 0.875 |
| dense | 0.005 | 0.034 | 0.032 |
| BM25 + dense (standard hybrid) | 0.419 | 0.958 | 0.720 |
| **BM25 + dense + SNN (proposed)** | **0.966** | 0.999 | **0.726** |
| SNN all groups | 0.995 | 0.996 | 0.964 |
| SNN entity only | 0.996 | 0.996 | 0.911 |
| SNN population only | 0.004 | 0.032 | 0.030 |

[Source: HYBRID_TABLES.md lines 142–149; tests lines 170–178]

The SNN rescues the standard hybrid: 0.966 vs 0.419 without the reranker (+0.547, p < 0.001). The proposed
system stays ahead after the reranker, though only by a little (0.726 vs 0.720, +0.006, p = 0.008). The gain
comes from the entity neurons, which treat "Holland Lops" as one phrase. The population-only SNN, the real test
of escaping the embedding limit, ties dense (recall@2 0.004 vs 0.005, p = 0.76): **a negative result.** The
reranker hurts here because of the name trap: on "Who likes Holland Lops?" it ranks Raegan *Lops* first. The
best LIMIT configuration I measured is the SNN alone without the reranker (0.995).

### LoCoMo (1,152 report questions)

| method | hit@1 | R@10 | hit@1 + rerank | R@10 + rerank |
|---|---|---|---|---|
| BM25 | 0.319 | 0.547 | 0.501 | 0.608 |
| dense | 0.365 | 0.661 | 0.512 | 0.714 |
| BM25 + dense | 0.364 | 0.636 | **0.532** | **0.738** |
| **BM25 + dense + SNN (proposed)** | 0.363 | 0.656 | 0.521 | 0.732 |
| SNN all groups (= population) | 0.312 | 0.616 | 0.492 | 0.688 |
| pooled: BM25 + dense | 0.358 | 0.640 | 0.527 | 0.731 |
| pooled: proposed | 0.360 | 0.645 | 0.518 | 0.727 |

[Source: HYBRID_TABLES.md lines 266–270 (per conversation), 305–306 (pooled); tests lines 339–347]

The reranker lifts every method by 15–18 points at hit@1, more than any retriever choice. After reranking, the
SNN adds nothing. My system is slightly worse at hit@1 (per conversation −0.011, p = 0.005; pooled −0.009,
p = 0.029) and ties at R@10. Before reranking it adds recall@10 per conversation (+0.020, p = 0.004), but the
reranker removes that difference. The reason is that the SNN's list mostly repeats dense's, since both come
from the embedding. Its extra votes push out turns that only BM25 found. On the tuning conversations the system
looked better (pooled R@10 +0.020, p = 0.013), but that advantage did not survive on held-out conversations.

### limit-small (800 report queries)

| method | recall@2 | recall@2 + rerank |
|---|---|---|
| BM25 | 0.991 | 0.981 |
| dense | 0.166 | 0.981 |
| BM25 + dense | 0.477 | 0.981 |
| **proposed** | **0.993** | 0.981 |
| SNN population only | 0.145 | 0.981 |

[Source: HYBRID_TABLES.md lines 18–23; tests lines 49, 52]

Only recall@2 without the reranker is meaningful here. The proposed system beats the standard hybrid by +0.516
(p < 0.001). The population-only SNN is significantly *worse* than dense (−0.020, p = 0.007). All reranked
values are 0.981, because the reranker reorders all 46 documents.

### With vs without the reranker

The reranker is a cross-encoder trained on web passages, and it has opposite effects on the two benchmarks:
- **On LoCoMo** it is the biggest single gain in the project, about +16 points of hit@1, and it erases the
  differences between retrievers.
- **On LIMIT** it pulls both fused systems down to about 0.72 (proposed 0.966 → 0.726, standard hybrid 0.720
  after reranking) and also lowers BM25 (0.925 → 0.875). It reads list-like documents badly and matches query
  words against the person's name.

The reranker suits conversational text. On list-like documents it does harm.

### Learning (R-STDP)

| | before → after (feedback questions) | unseen questions |
|---|---|---|
| LoCoMo, SNN alone, oracle reward, recall@10 | 0.624 → 0.797 | 0.584 → 0.585 |
| LoCoMo, SNN alone, reranker reward | 0.624 → 0.673 | 0.584 → 0.585 |
| LoCoMo, system + rerank, oracle reward | 0.764 → 0.774 | 0.727 → 0.727 |
| full LIMIT, fused, oracle reward, recall@2 | 0.957 → 0.987 | 0.976 → 0.976 |
| full LIMIT, fused, reranker reward | 0.957 → 0.948 | 0.976 → 0.976 |
| limit-small, SNN alone, untuned draft settings | 0.998 → 0.905 | **1.000 → 0.802** |

| reward errors | +1 given to non-evidence chunks |
|---|---|
| LoCoMo | 67% |
| full LIMIT | 40% |
| limit-small | 5% |

[Source: HYBRID_RESULTS.md §8, lines 265–295 and 311–319]

**Learning memorises; it does not generalise.**
- The questions that gave feedback improve. On LIMIT this also holds for rewordings of the same queries, but
  unseen questions do not change, and the reranked result hardly moves.
- The reranker's reward is often wrong. On LoCoMo, 67% is an upper bound, because some unlabelled turns are
  relevant. On LIMIT the labels are complete, so 40% is a real error rate.
- With the draft's untuned learning rate, learning damaged retrieval.
- The tuning switched learning off on every LIMIT split.

The cause is that a synapse links one *word* to one chunk. Words that recur, such as speaker names or "trees",
carry one question's lesson into others where it is wrong.

---

## 5. The threshold experiments

**What θ is.** θ is the relative firing threshold: an address neuron fires only if its input is more than
θ × the best chunk's input. I compared θ = 0.2 and θ = 0.4 with the tuned value (0.3; 0.01 for pooled LoCoMo).
Everything else stayed fixed: the same seeds, settings and reranker. **This was exploration only; I did not
re-tune θ from these runs,** because that would mean tuning on report questions.

**The main message.**
- **θ 0.2: more answers, less accurate.** More address neurons fire, so the SNN's list gets longer and
  includes weak partial matches.
- **θ 0.4: fewer answers, more accurate.** Fewer fire, so the list keeps mostly strong matches.
- **θ 0.3: in between,** with more answers than 0.4 and more accurate than 0.2.

**What this means precisely:**
- **θ never changes the order.** The SNN's top answers are identical at all three values; only the end of its
  list changes. The SNN's own scores do not change anywhere, except for one query on limit-small at θ 0.4.
- **The accuracy difference shows up in the merged (RRF) results,** because every listed chunk gets a vote:
  - θ 0.2 lowers full-LIMIT recall@2 by 0.007 (p = 0.002) and limit-small by 0.014 (p < 0.001);
  - θ 0.4 raises LoCoMo per-conversation recall@5 by 0.003 (p = 0.009). This was the only significant result
    out of 48 θ 0.4 tests, so it is only a hint.
- **After the reranker, all three values give the same results for the proposed system.** The one exception is
  the SNN-alone + reranker row on limit-small at θ 0.2 (−0.004, p = 0.014).
- **On LoCoMo the global inhibition usually decides the list length** (at the tuned θ, for 95.8% of
  per-conversation and 100% of pooled questions), so θ matters less there.

**List length** (SNN chunks listed per question, mean; the maximum is set by the inhibition):

| dataset | θ 0.2 | tuned θ | θ 0.4 | max |
|---|---|---|---|---|
| limit-small | 2.2 | 2.1 | 2.1 | 100 |
| full LIMIT | 4.3 | 3.7 | 3.7 | 100 |
| LoCoMo per conversation | 50.0 | 49.4 | 44.2 | 50 |
| LoCoMo pooled | 50.0 | 50.0 | 47.8 | 50 |

[Source: THETA_EXPERIMENTS.md lines 302–306, 339–343, 375–379, 409–413]

**Main results, BM25 + dense + SNN (proposed):**

| dataset, metric | θ 0.2 | tuned θ | θ 0.4 | after reranker (all θ) |
|---|---|---|---|---|
| limit-small, recall@2 | 0.979 | 0.993 | 0.996 | 0.981 |
| full LIMIT, recall@2 | 0.959 | 0.966 | 0.967 | 0.726 |
| LoCoMo per conv., recall@5 | 0.551 | 0.551 | 0.554 | 0.669 / 0.669 / 0.668 |
| LoCoMo pooled, recall@10 | 0.645 | 0.645 | 0.647 | 0.727 |

[Source: THETA_EXPERIMENTS.md lines 290–298, 327–335, 363–371, 397–405; tests lines 313, 350, 386, 420]

**Example: "Who likes The Feeling of a Smooth Stone?"** (full LIMIT, query 148). The two right people have
I′ ≈ 1.0. Next comes a plateau of partial matches at I′ ≈ 0.23: documents with "The Feeling of a Fluffy
Blanket", "The Stone Age" or a person named Stone.
- At θ 0.3 and 0.4, only the 2 right people fire. RRF puts them first and second, so recall@2 = 1.
- At θ 0.2, 101 partial matches also cross the threshold, and the list is cut at 100 by the inhibition. Three
  of them, which BM25 or dense also listed, get enough RRF votes to pass both right people, so recall@2 = 0.

After the reranker, both θ values give the two right people on top.

[Source: THETA_EXPERIMENTS.md lines 223–233, 466–475]

---

## 6. What I learned, and next steps

**Lessons**

1. **The SNN's strength is phrase matching, not escaping the embedding limit.** Its LIMIT success comes from
   the entity neurons. The population code, a non-linear code computed from one embedding, never beats the
   embedding it comes from: it ties dense on full LIMIT and is worse on limit-small and LoCoMo. A function of
   one vector cannot recover information the vector does not hold.
2. **The reranker helps conversation and hurts list-like documents.** It brings +16 points of hit@1 on LoCoMo
   and −0.24 recall@2 for the proposed system on LIMIT. Whether to rerank depends on the data.
3. **In fusion, fewer and stronger SNN votes work better than many weak ones.** Weak partial matches hurt LIMIT
   at θ 0.2. On LoCoMo, removing them at θ 0.4 helped slightly, and an SNN list that repeats dense crowds out
   BM25's finds.
4. **Gains on tuning questions can disappear on held-out ones.** Pooled LoCoMo R@10 was +0.020 on tuning
   questions and a tie on report questions. A strict split was essential.
5. **Reward from the reranker is too noisy to learn from,** and word-level synapses over-generalise.

**Next steps**

1. **Contextual re-embedding of LoCoMo turns.** Embed "[session date] Speaker (replying to: previous turn):
   text" instead of the bare turn. This targets dates (18.4% of dense failures) and context from the
   neighbouring turn (10.8%). It needs about 35 minutes on the laptop and the original `locomo10.json` for
   the session dates. A cheap version, mixing each turn's vector with its neighbours', already raised dense
   R@10 from 0.661 to 0.690 (one run, no significance test), but it lowered hit@1 from 0.365 to 0.342.
   [Source: EMBEDDER_EXPLAINED.md §B6]
2. **Turn dense down on LIMIT** in the standard hybrid (for example, dense RRF weight 0.1). If BM25 + dense then
   matches the proposed system, the SNN's LIMIT gain is just "don't let dense vote". [Source:
   SYSTEM_WALKTHROUGH.md §10]
3. **A population code built from several embeddings** (per sentence, per entity), so that new
   information can enter the code. A random code from one vector cannot add any. [Source: SYSTEM_WALKTHROUGH.md
   §9]
