# Glossary

*Short meanings as used in this project. Section numbers point to the other handbook files.*

## Conversation numbering

LoCoMo has 10 conversations. Two systems are in use:

| system | tuning | stream | unseen | report questions | used in |
|---|---|---|---|---|---|
| **0-based** (code) | 0–2 | 3–8 | 9 | 3–9 | code, `work/*.json`, `RECAP`, `PLAN`, `STREAM_RESULTS.md`, this handbook |
| **1-based** | 1–3 | 4–9 | 10 | 4–10 | `HYBRID_RESULTS.md`, `HYBRID_TABLES.md`, `SYSTEM_WALKTHROUGH.md`, `THETA_EXPERIMENTS.md`, `BENCHMARKS_EXPLAINED.md`, `EMBEDDER_EXPLAINED.md`, `proggres.md`, the TPAM summary |

Traps:
- Memory names `conv1`–`conv10` in logs and traces are 1-based: `conv4` is conversation 3 (`bench_data.py`).
- Source files `sources/locomo/conv_0.txt`–`conv_9.txt` are 0-based.
- `CLAUDE.md` and `RERANKER_CHOICE.md` give both forms.

## Data and test sets

| term | meaning |
|---|---|
| **LoCoMo** | 10 long two-person chats, 5,882 turns; 1,535 scored questions with labelled evidence turns |
| **per conversation** | each conversation has its own memory (369–689 turns) |
| **pooled** | all 5,882 turns in one memory |
| **LIMIT**, full LIMIT | 50,000 documents like "X likes A, B, …"; 1,000 queries "Who likes A?", exactly 2 right documents each. Built so that single-vector search fails |
| **limit_small**, limit-small | the same task with 46 documents |
| **tuning questions** | used to choose settings: 383 LoCoMo, 200 LIMIT |
| **report questions** | never used for choices: 1,152 LoCoMo, 800 LIMIT |
| **calibration / reporting half** | the tuning questions split in two to set and to judge the teacher's thresholds (LoCoMo reporting half 192, LIMIT 100) |
| **stream** | 848 questions of conversations 3–8, asked and learned from one by one |
| **H_q** | 149 held-out questions from conversations 3–8. New questions, known conversations |
| **H_conv** | the 155 questions of conversation 9. Unseen conversation |
| **retention set** | the first 150 stream questions, asked again to see what was remembered |
| **A, B** | halves in the old learning experiment: A gives feedback, B is unseen. A′, B′ are the same on tuning questions |
| **gold, evidence** | the chunks labelled as right |
| **new gold** | right chunks that learning newly brings into the SNN's top 10. In the confirmation, only those also outside the no-learning fused top 20 |

## Metrics and statistics

| term | meaning |
|---|---|
| **hit@1** | share of questions whose first result is right |
| **recall@k**, R@k | share of the right chunks found in the top k, averaged over questions |
| **SNN R@10** | recall@10 of the SNN's own list |
| **fused R@20, fused R@30** | recall of the merged list before reranking. The reranker reads the top 20, so **fused R@20 is the ceiling for the answer**. The teacher judges the top 30 |
| **delta** | method minus baseline on the same questions |
| **points** | hundredths: +3.0 points = +0.030 (slides) |
| **paired bootstrap**, 95% CI | range of the difference when questions are resampled |
| **sign-flip p** | permutation p-value for the paired difference |
| **McNemar** | test on questions that only one of two methods gets right |
| **✓, sig** | the interval excludes 0 and p < .05 |
| **n.s.** | not significant |
| **precision, recall, F0.5** (teacher) | share of +1 that are right; share of right chunks that get +1; a mix that favours precision |
| **wrong +1, wrong −1** | +1 on a non-evidence chunk; −1 on an evidence chunk |
| **MRR** | mean reciprocal rank; a tie-breaker in tuning |

## System

| term | meaning |
|---|---|
| **chunk** | one stored piece: a turn, a document or a paragraph |
| **chunk_id** | its permanent number, never reused |
| **pointer table** | SQLite table from chunk_id to file, bytes, section, hash and text |
| **BM25** | keyword search. `k1` controls word repetition, `b` document length |
| **dense** | search by embedding similarity (cosine) |
| **BGE-large** | the embedding model `BAAI/bge-large-en-v1.5`, 1,024 numbers per text |
| **SNN** | spiking neural network; here the feature-neuron memory |
| **proposed system** | BM25 + dense + SNN, merged by RRF |
| **standard hybrid** | BM25 + dense, merged by RRF; the main baseline |
| **RRF** | reciprocal rank fusion: each list adds w / (60 + rank) |
| **w_snn, SNN ×2** | the SNN's weight in RRF; "×2" doubles the tuned value |
| **n_each** | how many results each search gives to RRF: 50 LoCoMo, 100 LIMIT |
| **shortlist** | the merged list handed to the reranker or teacher |
| **reranker, cross-encoder** | a model that reads question and chunk together and scores the pair |
| **@20, @30, @100** after a model name | rerank depth: how many chunks it reads |
| **gte_mb** | `Alibaba-NLP/gte-reranker-modernbert-base`, the current reranker and teacher |
| **MiniLM, minilm6** | `cross-encoder/ms-marco-MiniLM-L-6-v2`, the old reranker and teacher |
| **minilm12, mxbai_xs, bge_base, jina_v2, qwen06, yuanbao06, qwen4b** | other candidates (`reranker_zoo.py`); qwen4b was never run |
| **fp32, fp16, int8** | number precision of a model, from exact to coarse |
| **ONNX** | another model runtime; tried for speed, rejected |
| **live-scored pair** | a (question, chunk) pair missing from the cache and scored on the laptop during a run |
| **T4** | the Colab GPU |

## SNN

| term | meaning |
|---|---|
| **address neuron** | the output neuron of one chunk |
| **feature neurons** | input neurons in four groups: entity, concept, population, word |
| **entity / concept / population / word** | names and numbers / topic clusters / sparse code of the embedding / words of questions (learned only) |
| **gain** | the weight of a group; 0 switches it off |
| **group_norm** | divide each group's input by its own maximum before adding |
| **n_pop, pop_k** | size of the population code; how many of its neurons stay on |
| **k-WTA** | k winners take all: keep the k strongest |
| **LIF** | leaky integrate-and-fire, the neuron model |
| **I, I′** | input current; current divided by the largest one |
| **θ (theta)** | firing threshold on I′. It sets the length of the list, not the order |
| **top_k** | the readout stops after this many spikes; also the general "how many results" |
| **first spike, spike time** | earlier spike = better rank |
| **τ, τ_stdp** | time constants of the membrane and the learning trace, both 20 ms |
| **one-shot wiring** | storing sets the synapses once, with no training |
| **capacity test** | the population-only run: can a code of one embedding beat that embedding? (No) |

## Learning

| term | meaning |
|---|---|
| **STDP, R-STDP** | spike-timing-dependent plasticity; "R" = scaled by a reward |
| **pre, post** | activity of the question's word; how early the chunk fired |
| **η (eta)** | learning rate |
| **word gain** | gain of the learned word group (0.1 on LoCoMo) |
| **w_max** | weight limit, 2 |
| **teacher** | the model that gives rewards. In the code of the word rule, `teacher` = 0.5 is instead the `post` value of a rewarded chunk that did not fire |
| **reward** | +1, 0 or −1 for a chunk |
| **z, raw, floor** | per-question z-score of gte_mb; its raw score; the minimum raw score (1.90) for a +1 |
| **judged set** | the chunks the teacher scores: fused top 30 or 100, plus the SNN's top 10 |
| **cap** | maximum number of −1 per question |
| **gte3, gte1** | gte_mb teacher with cap 3 (standard) or cap 1 |
| **oracle** | teacher that uses gold labels. An upper bound, never a real system |
| **minilm** (as teacher) | the old rule with MiniLM |
| **team teacher** | mean of two models' z-scores; rejected, an upgrade path |
| **(a)** | no learning |
| **(b)** | word R-STDP |
| **(c)** | feature associations; matrix **M** |
| **(d)** | population-code adapter; matrix **A** |
| **(e)** | (c) + (d) |
| **(e_w)** | (e) with an adaptive SNN weight in fusion |
| **(f)** | control: the adapter on dense, no SNN learning |
| **g_A** | strength of the association current in (c) |
| **a_max** | size limit of A in (d) and (f) |
| **m_max, row budget** | limits of M: largest weight 1, 256 entries per row |
| **K_post, K_a** | features kept in an update (64) and in the forward pass (256) of (c) |
| **δ_df, λ_d** | (c): ignore words found in more than this share of chunks; decay of M |
| **λ_neg, κ** | how much −1 chunks count (0.5); pull-back term in (d) |
| **start: tuned / weak / blank** | tuned settings; untuned draft settings; tuned with entity and concept switched off |
| **order** | one random order of the stream questions; 5 were used |
| **seed** | random seed of the SNN; stream runs use seed 1 |
| **checkpoint** | test on the held-out sets every 100 stream questions |
| **prequential** | score each question first, learn from it afterwards |
| **ref, a_x2, e_x1, e_x2, e_x2o, c_x2** | confirmation runs: no learning; no learning with SNN ×2; (e) ×1; (e) ×2; (e) ×2 with the oracle; (c) ×2 |
| **teacher exploration** | the teacher also grades chunks at ranks 21–100 of each search; tested 23 December, no gain with the real teacher (02 §14) |

## TPAM phase

| term | meaning |
|---|---|
| **TPAM** | threshold phasor associative memory, the first design (Frady & Sommer 2019) |
| **ridge** | regularisation of TPAM's index: 3 per conversation, 100 pooled |
| **links** | Hebbian links between neighbouring turns |
| **index ceiling** | what the TPAM index would reach with unlimited neurons |
| **USE-lite, BGE-small** | earlier, weaker embedding models |
| **TF-IDF** | the keyword search used before BM25 |
| **prompt 1, prompt 2** | the two project briefs: `promet1.pdf` (understand) and `PROMPT_2…md` (build) |
