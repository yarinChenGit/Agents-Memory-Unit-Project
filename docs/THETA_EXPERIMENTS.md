# Threshold experiments: θ = 0.2 and θ = 0.4

**These runs explore θ. They do not tune it.** The tuned θ values (tuning/*.json, chosen on tuning
questions only) stay as they are, and these runs are not used to pick a new θ. All numbers below are
on the **report questions** (never used for tuning) unless a row says otherwise.

## What θ is, in plain words

Each stored chunk has one *address neuron*. A question switches on feature neurons, and every address
neuron adds up its input current. The global inhibitory neuron divides every current by the largest
one, so the best chunk always has a normalised current I′ = 1. **θ is the relative threshold**: an
address neuron fires only if its I′ > θ, which means its input is more than θ × that of the best chunk.
Neurons fire in order of their current. The global inhibition also stops the readout after `top_k`
spikes (50 on LoCoMo, 100 on LIMIT; the RRF list depth).

The firing *order* never depends on θ. θ only decides **how long the SNN's list is**:

* if fewer than `top_k` neurons are above θ, **θ decides** the length: the list ends at the last
  neuron above θ;
* otherwise **the inhibition decides** the length: the list is cut at `top_k`, and θ has no effect.

So a lower θ (0.2) can only make the SNN's list longer, and a higher θ (0.4) can only make it shorter.
The chunks at the top stay the same. The SNN alone changes only at a cut-off k beyond the list's end.
The fused system (BM25 + dense + SNN, RRF) can change more, because a chunk that the SNN does or does not
list gains or loses an RRF vote.

## Setup

* **Only θ changes.** All other settings come from tuning/<dataset>.json unchanged (population size and k,
  gains, group normalisation, BM25 k1/b, RRF weights), with the same SNN seeds 1, 2, 3 and the same reranker
  and depths. Mean ± std over the three seeds.
* **Each setting is compared with its own tuned θ**: 0.3 on limit-small, full LIMIT and LoCoMo per
  conversation; **0.01 on LoCoMo pooled**.
* Only the θ-dependent rows are rerun: *SNN all groups* (the SNN as used in the system) and
  *BM25 + dense + SNN (RRF)*, each with and without the cross-encoder reranker. BM25, dense and
  BM25 + dense do not use θ. The SNN ablations run at θ = 10⁻³. These rows are quoted from
  results/<dataset>_results.json.
* **Check.** For each question, the input current is computed once and both lists (tuned θ and new θ)
  are read from it. The tuned-θ lists were compared with the main benchmark's per-question top 10:
  limit-small 6,000, full LIMIT 6,000 and LoCoMo 18,420 lists were compared, and **0 differ**.
* **Reranker.** A dry count of new pairs gave 0 for limit-small, 14 for LoCoMo and 409 for full LIMIT
  (under a minute in total). Everything ran on the laptop, so no Colab export was needed. New scores are
  stored in results/theta_0.2/rerank_extra_*.npz; the main caches in work*/ were read and never written.
* **Significance**: the same statistics as hybrid_compare.py / compare.py. For each question the metric
  is averaged over the 3 seeds, then a paired bootstrap (10,000 resamples, 95% interval) and a sign-flip
  permutation p are computed. Exact McNemar uses seed 1, on hit@1 for LoCoMo and on "recall@2 = 1" for
  LIMIT. On LoCoMo, questions are clustered by conversation, so the intervals are slightly too narrow.
* **Firing statistics**, per question and seed: *above θ* = address neurons with I′ > θ (they would all
  fire without the inhibition); *listed* = neurons that fire before the inhibition stops the readout (the
  list length); *set by the inhibition* = share of questions where more than `top_k` neurons were above θ,
  so the inhibition, not θ, decided the list length.

Reproduce (cmd, project folder):

```
python results/theta_0.2/theta_experiment.py limit_small theta=0.2 norerank   (then: dry, then without flags)
python results/theta_0.2/theta_experiment.py locomo theta=0.2
python results/theta_0.2/theta_experiment.py limit theta=0.2
python results/theta_0.2/theta_compare.py 0.2
python results/theta_0.2/theta_experiment.py limit_small theta=0.2 trace=92
python results/theta_0.2/theta_experiment.py limit theta=0.2 trace=148
python results/theta_0.2/theta_experiment.py locomo theta=0.2 trace=638   (add setting=pooled for the pooled memory)
```

---

## θ = 0.2 (lower threshold: the SNN's lists can only get longer)

### Results

#### limit-small (46 documents, 800 report queries; tuned θ = 0.3)

| method | θ | recall@2 | recall@10 | recall@100 |
|---|---|---|---|---|
| SNN all groups | 0.2 | 0.999 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups | **0.3 (tuned)** | 0.999 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.979 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) | **0.3 (tuned)** | 0.993 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups + rerank | 0.2 | 0.991 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups + rerank | **0.3 (tuned)** | 0.996 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.981 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | **0.3 (tuned)** | 0.981 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.477 | 0.899 | 1.000 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.981 | 1.000 | 1.000 |

| θ | address neurons above θ, mean (median) | listed, mean | list length set by the inhibition, not θ |
|---|---|---|---|
| 0.2 | 2.2 (2) | 2.2 of max 100 | 0.0% |
| **0.3 (tuned)** | 2.1 (2) | 2.1 of max 100 | 0.0% |

Significance, θ 0.2 vs tuned θ 0.3 (A − B, 95% interval, p):

| method | recall@2 | recall@10 | recall@100 | McNemar (recall@2 = 1) |
|---|---|---|---|---|
| SNN all groups | +0.000 [+0.000, +0.000] p 1.000 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.2: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) | **−0.014 [−0.021, −0.009] p <0.001** | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.2: 0, only tuned: 22, p <0.001 |
| SNN all groups + rerank | **−0.004 [−0.007, −0.001] p 0.014** | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.2: 0, only tuned: 7, p 0.016 |
| BM25 + dense + SNN (RRF) + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.2: 0, only tuned: 0, p 1.000 |

#### full LIMIT (50,000 documents, 800 report queries; tuned θ = 0.3)

| method | θ | recall@2 | recall@10 | recall@100 |
|---|---|---|---|---|
| SNN all groups | 0.2 | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.996 ± 0.000 |
| SNN all groups | **0.3 (tuned)** | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.996 ± 0.000 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.959 ± 0.001 | 0.988 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense + SNN (RRF) | **0.3 (tuned)** | 0.966 ± 0.001 | 0.988 ± 0.000 | 0.999 ± 0.000 |
| SNN all groups + rerank | 0.2 | 0.963 ± 0.000 | 0.987 ± 0.000 | 0.996 ± 0.000 |
| SNN all groups + rerank | **0.3 (tuned)** | 0.964 ± 0.000 | 0.987 ± 0.000 | 0.996 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.726 ± 0.000 | 0.929 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | **0.3 (tuned)** | 0.726 ± 0.000 | 0.929 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.419 | 0.931 | 0.958 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.720 | 0.914 | 0.958 |

| θ | address neurons above θ, mean (median) | listed, mean | list length set by the inhibition, not θ |
|---|---|---|---|
| 0.2 | 133.7 (2) | 4.3 of max 100 | 2.2% |
| **0.3 (tuned)** | 73.2 (2) | 3.7 of max 100 | 1.6% |

(The mean "above θ" is pulled up by a few questions with thousands of partial matches. The median
question has only its 2 gold chunks above θ at both values.)

Significance, θ 0.2 vs tuned θ 0.3:

| method | recall@2 | recall@10 | recall@100 | McNemar (recall@2 = 1) |
|---|---|---|---|---|
| SNN all groups | +0.000 [+0.000, +0.000] p 1.000 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.2: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) | **−0.007 [−0.013, −0.003] p 0.002** | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.2: 0, only tuned: 10, p 0.002 |
| SNN all groups + rerank | −0.001 [−0.003, +0.000] p 0.499 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.2: 0, only tuned: 2, p 0.500 |
| BM25 + dense + SNN (RRF) + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.2: 0, only tuned: 0, p 1.000 |

#### LoCoMo (1,152 report questions, conversations 4–10)

**Per conversation** (tuned θ = 0.3)

| method | θ | hit@1 | recall@5 | recall@10 |
|---|---|---|---|---|
| SNN all groups | 0.2 | 0.312 ± 0.001 | 0.508 ± 0.004 | 0.616 ± 0.008 |
| SNN all groups | **0.3 (tuned)** | 0.312 ± 0.001 | 0.508 ± 0.004 | 0.616 ± 0.008 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.363 ± 0.004 | 0.551 ± 0.002 | 0.656 ± 0.001 |
| BM25 + dense + SNN (RRF) | **0.3 (tuned)** | 0.363 ± 0.004 | 0.551 ± 0.002 | 0.656 ± 0.001 |
| SNN all groups + rerank | 0.2 | 0.492 ± 0.004 | 0.629 ± 0.003 | 0.688 ± 0.002 |
| SNN all groups + rerank | **0.3 (tuned)** | 0.492 ± 0.004 | 0.629 ± 0.003 | 0.688 ± 0.002 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.521 ± 0.001 | 0.669 ± 0.003 | 0.732 ± 0.003 |
| BM25 + dense + SNN (RRF) + rerank | **0.3 (tuned)** | 0.521 ± 0.001 | 0.669 ± 0.003 | 0.732 ± 0.003 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.364 | 0.547 | 0.636 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.532 | 0.672 | 0.738 |

| θ | address neurons above θ, mean (median) | listed, mean | list length set by the inhibition, not θ |
|---|---|---|---|
| 0.2 | 335.6 (338) | 50.0 of max 50 | 100.0% |
| **0.3 (tuned)** | 179.2 (172) | 49.4 of max 50 | 95.8% |

**Pooled** (all 5,882 turns; tuned θ = 0.01)

| method | θ | hit@1 | recall@5 | recall@10 |
|---|---|---|---|---|
| SNN all groups | **0.01 (tuned)** | 0.302 ± 0.002 | 0.484 ± 0.009 | 0.584 ± 0.006 |
| SNN all groups | 0.2 | 0.302 ± 0.002 | 0.484 ± 0.009 | 0.584 ± 0.006 |
| BM25 + dense + SNN (RRF) | **0.01 (tuned)** | 0.360 ± 0.003 | 0.543 ± 0.001 | 0.645 ± 0.001 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.360 ± 0.003 | 0.543 ± 0.001 | 0.645 ± 0.001 |
| SNN all groups + rerank | **0.01 (tuned)** | 0.485 ± 0.004 | 0.610 ± 0.004 | 0.662 ± 0.006 |
| SNN all groups + rerank | 0.2 | 0.485 ± 0.004 | 0.610 ± 0.004 | 0.662 ± 0.006 |
| BM25 + dense + SNN (RRF) + rerank | **0.01 (tuned)** | 0.518 ± 0.001 | 0.665 ± 0.002 | 0.727 ± 0.004 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.518 ± 0.001 | 0.665 ± 0.002 | 0.727 ± 0.004 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.358 | 0.533 | 0.640 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.527 | 0.667 | 0.731 |

| θ | address neurons above θ, mean (median) | listed, mean | list length set by the inhibition, not θ |
|---|---|---|---|
| **0.01 (tuned)** | 5,871.6 (5,878) | 50.0 of max 50 | 100.0% |
| 0.2 | 811.8 (622) | 50.0 of max 50 | 100.0% |

Significance on LoCoMo, θ 0.2 vs tuned θ, all four methods and both settings: **no difference.** Every
interval is [+0.000, +0.000] (per conversation, BM25 + dense + SNN recall@10 [−0.001, +0.001]), with
p = 1.000. McNemar on hit@1: 0 vs 0 questions in every case. Full rows: results/theta_0.2/theta_tests.json.

### What changed and why

1. **LIMIT (both sizes): θ 0.2 makes the fused system slightly worse at recall@2, and nothing else
   changes.** On LIMIT, almost every query hits exactly its 2 gold documents with I′ ≈ 1 (full phrase
   match). The next chunks are *partial matches* that share one word or the first part of the phrase:
   on full LIMIT these sit on a plateau at I′ ≈ 0.23. At θ 0.3 that plateau is silent, so the SNN lists
   only the 2 gold chunks. At θ 0.2 it fires, and the SNN lists up to 100 partial matches after the gold
   chunks. The SNN alone is unchanged, because the gold chunks are still at ranks 1–2. In RRF, however,
   the SNN has weight 2, so a partial match at SNN rank 3 gets a large vote (2/63). If BM25 or dense also
   rank it somewhere, it can pass a gold chunk that only BM25 and the SNN found. On the report questions
   this lost recall@2 = 1 on 22 queries (limit-small) and 10 queries (full LIMIT) and gained it on none.
   The reranker removes the damage for the fused system (identical after rerank). On limit-small, the
   SNN + rerank row loses 7 queries, because the reranker now also sees the partial matches and sometimes
   prefers one.
2. **LoCoMo per conversation: almost no effect.** At the tuned θ 0.3, 95.8% of questions already have
   more than 50 neurons above θ, so the inhibition, not θ, decides the list. θ 0.2 raises this to 100%.
   The 4.2% of questions whose list was shorter than 50 now get a full list. The new chunks enter at SNN
   ranks 30–50, where an RRF vote is small (1/80–1/110), so they rarely move a top-10 chunk. Without the reranker, only 3 report
   questions changed any metric, in any seed, and only recall@10 (gold turns entering or leaving the top 10;
   net effect 0.000). None changed after reranking.
3. **LoCoMo pooled: exactly no effect.** The tuned θ 0.01 lets practically every turn fire (5,872 of
   5,882), and θ 0.2 still leaves 812 on average (at least 50 for every question). In both cases the
   inhibition cuts the list at 50, and the order does not depend on θ, so the lists are identical.

In short: θ 0.2 only matters when fewer than `top_k` neurons are above θ. On LoCoMo that almost never
happens, because the inhibition already sets the list length. On LIMIT it matters, but only in the
wrong direction: the extra neurons that fire are partial matches, and RRF gives them a vote they should
not have. Since the reranker or the inhibition makes most of the effect disappear, these runs do not
show that θ 0.2 helps anywhere. (They are exploration; θ stays at its tuned values.)

### Traces (same question at the tuned θ and at θ 0.2; seed 1)

Full traces: results/theta_0.2/trace_*.txt. The θ 0.4 section adds the same questions at θ 0.4.

**limit-small, question 92: "Who likes Baking Powder?"** (gold: chunks 2 and 6)

```
current order (I'):  #1 chunk 2 (gold) 1.000   #2 chunk 6 (gold) 0.999   #3 chunk 9 0.277   #5 0.130
θ 0.3 (tuned): 2 above θ -> SNN list [2] [6]          RRF top 3: [2] [6] 9     recall@2 = 1
θ 0.2        : 3 above θ -> SNN list [2] [6] 9        RRF top 3: 9 [2] [6]     recall@2 = 0.5
BM25: [2] [6] 9 ...   dense: 9 32 26 ...      (after the reranker both are 9 [2] [6])
```
Chunk 9 (I′ 0.277) fires only at θ 0.2. It was already 3rd in BM25 and 1st in dense. The SNN vote at
rank 3 (2/63, the SNN's RRF weight is 2) gives it a total RRF score above chunk 2's, so it moves to rank 1.

**full LIMIT, question 148: "Who likes The Feeling of a Smooth Stone?"** (gold: chunks 3 and 20)

```
current order (I'):  #1 chunk 3 (gold) 1.000   #2 chunk 20 (gold) 0.999   #3 0.234 ... #100 0.230   #200 0.186
θ 0.3 (tuned):   2 above θ -> list length 2   (set by θ)            RRF top 5: [3] [20] 8616 18002 5540
θ 0.2        : 103 above θ -> list length 100 (set by the inhibition) RRF top 5: 18002 8616 5540 [3] [20]
```
The 101 extra neurons are chunks with "The Feeling of a Fluffy Blanket" and "The Stone Age" (or a person
named Stone): each shares part of the phrase, so they form a plateau at I′ ≈ 0.23. At θ 0.2 they all fire,
and three of them that BM25 or dense also list in their top 100 pass both gold chunks in RRF (recall@2 1 → 0). After the
reranker both θ values give [20] [3] at the top.

**LoCoMo, question 638 (conversation 5): "When did Tim start playing the violin?"** (gold: turn 2568,
"Tim: I've been playing for about four months now …")

```
per conversation (680 turns, top_k 50)
θ 0.3 (tuned):  29 above θ -> list length 29 (set by θ); gold turn (I' 0.277, current rank 42) silent
                RRF: gold at rank 12            + rerank: gold at rank 7
θ 0.2        : 187 above θ -> list length 50 (set by the inhibition); gold fires at SNN rank 42
                RRF: gold at rank 6             + rerank: gold at rank 7
pooled (5,882 turns, tuned θ 0.01): 5,882 vs 448 above θ, list length 50 in both; gold at SNN rank 9;
                RRF rank 4 and rerank rank 7 at both θ (identical lists)
```
This is one of the rare LoCoMo questions where θ decided the list length at the tuned value. At θ 0.2
the gold turn fires (at SNN rank 42), and that extra small vote, added to its dense rank 6, lifts it
from RRF rank 12 to rank 6, inside the top 10. The reranker already put it at rank 7 at both θ values,
so the final answer does not change.

### θ 0.2 in one paragraph

Lowering θ from the tuned value to 0.2 lets more address neurons fire, but the extra ones are weak,
partial matches. On LoCoMo the global inhibition already cuts the list at 50 for 96% (per conversation)
and 100% (pooled) of questions, so nothing measurable changes (all tests p = 1.0). On LIMIT, the SNN
alone is unchanged, but the fused system loses recall@2 (limit-small −0.014, p < 0.001; full LIMIT
−0.007, p 0.002). The partial matches get an RRF vote and push gold documents down. After the reranker
the fused system is unchanged on both LIMIT datasets.

---

## θ = 0.4 (higher threshold: the SNN's lists can only get shorter)

Same setup, same scripts, same seeds and the same checks. The tuned-θ lists again reproduced the main
benchmark exactly (30,420 lists, 0 differ). The dry count of new reranker pairs gave 0 for limit-small,
10 for LoCoMo and 0 for full LIMIT, so everything ran on the laptop. Outputs are in results/theta_0.4/.

```
python results/theta_0.2/theta_experiment.py limit_small theta=0.4 norerank   (then: dry, then without flags)
python results/theta_0.2/theta_experiment.py locomo theta=0.4
python results/theta_0.2/theta_experiment.py limit theta=0.4
python results/theta_0.2/theta_compare.py 0.4
python results/theta_0.2/theta_experiment.py limit_small theta=0.4 trace=92 also=0.2
python results/theta_0.2/theta_experiment.py limit theta=0.4 trace=148 also=0.2
python results/theta_0.2/theta_experiment.py locomo theta=0.4 trace=638 also=0.2   (add setting=pooled)
```

The tables show all three θ values. The significance tests compare θ 0.4 with the tuned θ.

### Results

#### limit-small (46 documents, 800 report queries; tuned θ = 0.3)

| method | θ | recall@2 | recall@10 | recall@100 |
|---|---|---|---|---|
| SNN all groups | 0.2 | 0.999 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups | **0.3 (tuned)** | 0.999 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups | 0.4 | 0.999 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.979 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) | **0.3 (tuned)** | 0.993 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) | 0.4 | 0.996 ± 0.000 | 0.999 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups + rerank | 0.2 | 0.991 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups + rerank | **0.3 (tuned)** | 0.996 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SNN all groups + rerank | 0.4 | 0.996 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.981 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | **0.3 (tuned)** | 0.981 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | 0.4 | 0.981 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.477 | 0.899 | 1.000 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.981 | 1.000 | 1.000 |

| θ | address neurons above θ, mean (median) | listed, mean | list length set by the inhibition, not θ |
|---|---|---|---|
| 0.2 | 2.2 (2) | 2.2 of max 100 | 0.0% |
| **0.3 (tuned)** | 2.1 (2) | 2.1 of max 100 | 0.0% |
| 0.4 | 2.1 (2) | 2.1 of max 100 | 0.0% |

Significance, θ 0.4 vs tuned θ 0.3 (A − B, 95% interval, p):

| method | recall@2 | recall@10 | recall@100 | McNemar (recall@2 = 1) |
|---|---|---|---|---|
| SNN all groups | +0.000 [+0.000, +0.000] p 1.000 | +0.000 p 1.000 | −0.000 [−0.001, +0.000] p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) | +0.003 [+0.001, +0.005] p 0.126 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.4: 4, only tuned: 0, p 0.125 |
| SNN all groups + rerank | +0.001 [−0.001, +0.003] p 0.507 | −0.000 p 1.000 | −0.000 p 1.000 | only θ 0.4: 2, only tuned: 1, p 1.000 |
| BM25 + dense + SNN (RRF) + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |

For the fused system, the bootstrap interval excludes 0, but only 4 queries changed (all gains), and the
permutation and McNemar tests give p ≈ 0.13. I count this as **not significant**.

#### full LIMIT (50,000 documents, 800 report queries; tuned θ = 0.3)

| method | θ | recall@2 | recall@10 | recall@100 |
|---|---|---|---|---|
| SNN all groups | 0.2 | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.996 ± 0.000 |
| SNN all groups | **0.3 (tuned)** | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.996 ± 0.000 |
| SNN all groups | 0.4 | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.996 ± 0.000 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.959 ± 0.001 | 0.988 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense + SNN (RRF) | **0.3 (tuned)** | 0.966 ± 0.001 | 0.988 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense + SNN (RRF) | 0.4 | 0.967 ± 0.001 | 0.988 ± 0.000 | 0.999 ± 0.000 |
| SNN all groups + rerank | 0.2 | 0.963 ± 0.000 | 0.987 ± 0.000 | 0.996 ± 0.000 |
| SNN all groups + rerank | **0.3 (tuned)** | 0.964 ± 0.000 | 0.987 ± 0.000 | 0.996 ± 0.000 |
| SNN all groups + rerank | 0.4 | 0.965 ± 0.000 | 0.987 ± 0.000 | 0.996 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.726 ± 0.000 | 0.929 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | **0.3 (tuned)** | 0.726 ± 0.000 | 0.929 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense + SNN (RRF) + rerank | 0.4 | 0.726 ± 0.000 | 0.929 ± 0.000 | 0.999 ± 0.000 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.419 | 0.931 | 0.958 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.720 | 0.914 | 0.958 |

| θ | address neurons above θ, mean (median) | listed, mean | list length set by the inhibition, not θ |
|---|---|---|---|
| 0.2 | 133.7 (2) | 4.3 of max 100 | 2.2% |
| **0.3 (tuned)** | 73.2 (2) | 3.7 of max 100 | 1.6% |
| 0.4 | 57.2 (2) | 3.7 of max 100 | 1.6% |

Significance, θ 0.4 vs tuned θ 0.3:

| method | recall@2 | recall@10 | recall@100 | McNemar (recall@2 = 1) |
|---|---|---|---|---|
| SNN all groups | +0.000 [+0.000, +0.000] p 1.000 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) | +0.001 [+0.000, +0.002] p 1.000 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.4: 1, only tuned: 0, p 1.000 |
| SNN all groups + rerank | +0.001 [+0.000, +0.004] p 1.000 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.4: 1, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |

#### LoCoMo (1,152 report questions, conversations 4–10)

**Per conversation** (tuned θ = 0.3)

| method | θ | hit@1 | recall@5 | recall@10 |
|---|---|---|---|---|
| SNN all groups | 0.2 | 0.312 ± 0.001 | 0.508 ± 0.004 | 0.616 ± 0.008 |
| SNN all groups | **0.3 (tuned)** | 0.312 ± 0.001 | 0.508 ± 0.004 | 0.616 ± 0.008 |
| SNN all groups | 0.4 | 0.312 ± 0.001 | 0.508 ± 0.004 | 0.616 ± 0.008 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.363 ± 0.004 | 0.551 ± 0.002 | 0.656 ± 0.001 |
| BM25 + dense + SNN (RRF) | **0.3 (tuned)** | 0.363 ± 0.004 | 0.551 ± 0.002 | 0.656 ± 0.001 |
| BM25 + dense + SNN (RRF) | 0.4 | 0.363 ± 0.004 | 0.554 ± 0.003 | 0.659 ± 0.002 |
| SNN all groups + rerank | 0.2 | 0.492 ± 0.004 | 0.629 ± 0.003 | 0.688 ± 0.002 |
| SNN all groups + rerank | **0.3 (tuned)** | 0.492 ± 0.004 | 0.629 ± 0.003 | 0.688 ± 0.002 |
| SNN all groups + rerank | 0.4 | 0.492 ± 0.004 | 0.630 ± 0.003 | 0.688 ± 0.004 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.521 ± 0.001 | 0.669 ± 0.003 | 0.732 ± 0.003 |
| BM25 + dense + SNN (RRF) + rerank | **0.3 (tuned)** | 0.521 ± 0.001 | 0.669 ± 0.003 | 0.732 ± 0.003 |
| BM25 + dense + SNN (RRF) + rerank | 0.4 | 0.521 ± 0.001 | 0.668 ± 0.003 | 0.732 ± 0.004 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.364 | 0.547 | 0.636 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.532 | 0.672 | 0.738 |

| θ | address neurons above θ, mean (median) | listed, mean | list length set by the inhibition, not θ |
|---|---|---|---|
| 0.2 | 335.6 (338) | 50.0 of max 50 | 100.0% |
| **0.3 (tuned)** | 179.2 (172) | 49.4 of max 50 | 95.8% |
| 0.4 | 89.1 (80) | 44.2 of max 50 | 71.1% |

Significance, θ 0.4 vs tuned θ 0.3:

| method | hit@1 | recall@5 | recall@10 | McNemar (hit@1) |
|---|---|---|---|---|
| SNN all groups | +0.000 [+0.000, +0.000] p 1.000 | +0.000 p 1.000 | −0.000 [−0.000, +0.000] p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) | +0.000 [+0.000, +0.000] p 1.000 | **+0.003 [+0.001, +0.006] p 0.009** | +0.003 [+0.000, +0.006] p 0.054 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| SNN all groups + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.001 [−0.000, +0.003] p 0.128 | +0.000 [−0.001, +0.002] p 0.565 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) + rerank | +0.000 [+0.000, +0.000] p 1.000 | −0.001 [−0.003, +0.000] p 0.510 | −0.000 [−0.001, +0.000] p 0.490 | only θ 0.4: 0, only tuned: 0, p 1.000 |

**Pooled** (all 5,882 turns; tuned θ = 0.01)

| method | θ | hit@1 | recall@5 | recall@10 |
|---|---|---|---|---|
| SNN all groups | **0.01 (tuned)** | 0.302 ± 0.002 | 0.484 ± 0.009 | 0.584 ± 0.006 |
| SNN all groups | 0.2 | 0.302 ± 0.002 | 0.484 ± 0.009 | 0.584 ± 0.006 |
| SNN all groups | 0.4 | 0.302 ± 0.002 | 0.484 ± 0.009 | 0.584 ± 0.006 |
| BM25 + dense + SNN (RRF) | **0.01 (tuned)** | 0.360 ± 0.003 | 0.543 ± 0.001 | 0.645 ± 0.001 |
| BM25 + dense + SNN (RRF) | 0.2 | 0.360 ± 0.003 | 0.543 ± 0.001 | 0.645 ± 0.001 |
| BM25 + dense + SNN (RRF) | 0.4 | 0.360 ± 0.003 | 0.543 ± 0.001 | 0.647 ± 0.001 |
| SNN all groups + rerank | **0.01 (tuned)** | 0.485 ± 0.004 | 0.610 ± 0.004 | 0.662 ± 0.006 |
| SNN all groups + rerank | 0.2 | 0.485 ± 0.004 | 0.610 ± 0.004 | 0.662 ± 0.006 |
| SNN all groups + rerank | 0.4 | 0.485 ± 0.004 | 0.611 ± 0.004 | 0.662 ± 0.005 |
| BM25 + dense + SNN (RRF) + rerank | **0.01 (tuned)** | 0.518 ± 0.001 | 0.665 ± 0.002 | 0.727 ± 0.004 |
| BM25 + dense + SNN (RRF) + rerank | 0.2 | 0.518 ± 0.001 | 0.665 ± 0.002 | 0.727 ± 0.004 |
| BM25 + dense + SNN (RRF) + rerank | 0.4 | 0.518 ± 0.001 | 0.665 ± 0.002 | 0.727 ± 0.004 |
| BM25 + dense (RRF) (reference, no SNN) | – | 0.358 | 0.533 | 0.640 |
| BM25 + dense (RRF) + rerank (reference, no SNN) | – | 0.527 | 0.667 | 0.731 |

| θ | address neurons above θ, mean (median) | listed, mean | list length set by the inhibition, not θ |
|---|---|---|---|
| **0.01 (tuned)** | 5,871.6 (5,878) | 50.0 of max 50 | 100.0% |
| 0.2 | 811.8 (622) | 50.0 of max 50 | 100.0% |
| 0.4 | 210.8 (202) | 47.8 of max 50 | 90.2% |

Significance, θ 0.4 vs tuned θ 0.01:

| method | hit@1 | recall@5 | recall@10 | McNemar (hit@1) |
|---|---|---|---|---|
| SNN all groups | +0.000 [+0.000, +0.000] p 1.000 | +0.000 p 1.000 | +0.000 p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.001] p 1.000 | +0.001 [+0.000, +0.003] p 0.498 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| SNN all groups + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.001 [+0.000, +0.001] p 0.249 | +0.001 [−0.001, +0.003] p 0.560 | only θ 0.4: 0, only tuned: 0, p 1.000 |
| BM25 + dense + SNN (RRF) + rerank | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.000] p 1.000 | +0.000 [+0.000, +0.001] p 1.000 | only θ 0.4: 0, only tuned: 0, p 1.000 |

Full rows (tuning questions too, and changed-question counts): results/theta_0.4/theta_tests.json.

### What changed and why

1. **LIMIT (both sizes): practically nothing.** The gold documents have I′ ≈ 1. The tuned θ 0.3 already
   silences the partial-match plateau (I′ ≈ 0.23 on full LIMIT), so raising θ to 0.4 removes almost
   nothing more. The SNN still lists 2.1 (limit-small) and 3.7 (full LIMIT) chunks per query, the same
   as at θ 0.3. The "above θ" mean drops from 73 to 57 on full LIMIT, but those questions are cut by the
   inhibition at 100 in both cases (1.6%). Only a handful of queries change: 4 gains in the fused
   recall@2 on limit-small (p 0.13) and 1 on full LIMIT (p 1.0). On limit-small one query loses a gold
   document from the SNN-alone list (its current lies between 0.3 and 0.4 of the best). After the
   reranker the fused system is identical.
2. **LoCoMo per conversation: the first measurable effect, small, and only before the reranker.** At θ 0.4
   the inhibition decides the list length for only 71.1% of questions (was 95.8%). For the other 29% the
   SNN list ends early: 44.2 chunks on average instead of 49.4. The chunks that drop out are the weakest
   ones, at the end of the SNN list. The SNN alone hardly moves, because its top 10 is the same. In RRF,
   however, those chunks no longer get a small SNN vote, and that vote was sometimes enough to push a
   gold turn that only BM25 and dense found out of the top 5 or top 10. Without them, the fused
   system's recall@5 rises by +0.003 (p 0.009) and recall@10 by +0.003 (p 0.054); hit@1 does not change.
   12 (recall@5) and 18 (recall@10) report questions change across the three seeds. Two cautions: LoCoMo
   questions are clustered by conversation, so the interval is somewhat too narrow; and this is the only
   p < 0.05 among the 48 θ 0.4 comparisons on report questions, so it should be read as a hint. After the
   reranker it is gone (recall@5 −0.001, p 0.51).
3. **LoCoMo pooled: almost nothing.** Pooled θ 0.4 still leaves 211 neurons above θ on average, and the
   inhibition decides for 90.2% of questions (was 100% at the tuned θ 0.01). The 10% of shortened lists
   change a few questions (recall@10 +0.001, p 0.50), and nothing changes after the reranker.

### Traces (same questions as for θ 0.2; seed 1; all three θ values)

Full traces: results/theta_0.4/trace_*.txt.

**limit-small, question 92: "Who likes Baking Powder?"**

```
current order (I'):  #1 chunk 2 (gold) 1.000   #2 chunk 6 (gold) 0.999   #3 chunk 9 0.277
θ 0.2        : 3 above θ -> SNN [2] [6] 9    RRF top 3: 9 [2] [6]     recall@2 = 0.5
θ 0.3 (tuned): 2 above θ -> SNN [2] [6]      RRF top 3: [2] [6] 9     recall@2 = 1
θ 0.4        : 2 above θ -> SNN [2] [6]      RRF top 3: [2] [6] 9     recall@2 = 1
```
θ 0.4 behaves exactly like the tuned θ here. The gap between the gold chunks (≈1.0) and the next chunk
(0.277) is so large that any θ between 0.28 and 0.99 gives the same list.

**full LIMIT, question 148: "Who likes The Feeling of a Smooth Stone?"**

```
current order (I'):  gold 1.000, 0.999, then a plateau of partial matches at 0.234 … 0.230
θ 0.2        : 103 above θ -> list 100 (inhibition)   RRF top 5: 18002 8616 5540 [3] [20]
θ 0.3 (tuned):   2 above θ -> list 2   (θ)            RRF top 5: [3] [20] 8616 18002 5540
θ 0.4        :   2 above θ -> list 2   (θ)            RRF top 5: [3] [20] 8616 18002 5540
```
At θ 0.4 the result is the same as at the tuned θ. The plateau at 0.23 is already silent at 0.3, so
raising θ further changes nothing.

**LoCoMo, question 638 (conversation 5): "When did Tim start playing the violin?"** (gold turn 2568,
I′ 0.277, current rank 42)

```
per conversation (top_k 50)
θ 0.2        : 187 above θ -> list 50 (inhibition); gold fires (SNN rank 42)   RRF: gold rank 6
θ 0.3 (tuned):  29 above θ -> list 29 (θ);  gold silent                        RRF: gold rank 12
θ 0.4        :   5 above θ -> list 5  (θ);  gold silent                        RRF: gold rank 7
                + rerank: gold at rank 7 for all three θ
pooled (tuned θ 0.01): 5,882 / 448 / 57 above θ at 0.01 / 0.2 / 0.4 -> list 50 (inhibition) in all three;
                gold at SNN rank 9, RRF rank 4, rerank rank 7 at every θ (identical lists)
```
This question shows both effects. At θ 0.2 the gold turn itself fires and gets an SNN vote. At θ 0.4 it
does not fire, but only 5 chunks get an SNN vote, compared with 29 at θ 0.3. The weak chunks among the
other 24 that outranked the gold turn at θ 0.3 thanks to their SNN vote no longer do. The gold turn's own BM25 and
dense votes (dense rank 6) are then enough to bring it to RRF rank 7. Both extremes are better for this
question than the tuned value. The middle value gives weak chunks a vote but still leaves the gold turn
silent. The reranker gives rank 7 at every θ.

### θ 0.4 in one paragraph

Raising θ from the tuned value to 0.4 makes the SNN's lists shorter, removing only the weakest chunks at
their end. On LIMIT this changes nothing measurable, because the tuned θ 0.3 already silences the
partial matches. On LoCoMo per conversation, θ now decides the list length for 29% of questions (was 4%).
Dropping the weak tail removes small RRF votes that pushed gold turns down, so the fused system's
recall@5 gains +0.003 (p 0.009, recall@10 +0.003, p 0.054). This is the only significant result of the
θ 0.4 run, and it disappears after the reranker. LoCoMo pooled and all reranked rows do not change.

---

## Summary over the three θ values

| | θ 0.2 vs tuned | θ 0.4 vs tuned |
|---|---|---|
| SNN alone | no change anywhere | no change anywhere (1 query on limit-small) |
| BM25 + dense + SNN, LIMIT | worse: recall@2 −0.014 (limit-small, p<0.001), −0.007 (full, p 0.002) | same (+0.003, p 0.13; +0.001, p 1.0) |
| BM25 + dense + SNN, LoCoMo per conv | same | slightly better: recall@5 +0.003 (p 0.009) |
| BM25 + dense + SNN, LoCoMo pooled | identical | same |
| anything after the reranker | same, except SNN + rerank on limit-small −0.004 (p 0.014) | same |

* **θ never changes the order, only the length of the SNN's list.** Whether it matters depends on who
  sets the length: θ or the global inhibition (`top_k`). At the tuned values the inhibition sets it for
  96–100% of LoCoMo questions and θ sets it for 98–100% of LIMIT questions. On LoCoMo θ is mostly not active;
  on LIMIT it is.
* **In this system, a longer SNN list mostly adds noise to RRF.** The extra chunks are weak or partial
  matches, and in RRF every listed chunk gets a vote. This is why θ 0.2 hurts LIMIT (where the SNN has
  RRF weight 2) and θ 0.4 helps LoCoMo per conversation slightly. The SNN on its own is insensitive to θ
  in this range.
* **The reranker removes almost all of these differences.** It re-scores the same top 30 / 100 candidates,
  and the gold chunks are in that set at every θ.
* **θ is not re-chosen.** These runs are exploration on report questions, and choosing θ from them would
  use the report questions for tuning. The tuned values (0.3; pooled LoCoMo 0.01) stay as they are. If θ
  is revisited, it must be done on the tuning questions only, for example by looking at the tuning-question
  rows in results/theta_0.4/theta_tests.json.
