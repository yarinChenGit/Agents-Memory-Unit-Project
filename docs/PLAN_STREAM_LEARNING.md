# Plan: an SNN memory that improves from feedback on unseen questions

*Status: plan only, waiting for approval. No project code has been written. The timings in section 7 come
from a throwaway read-only pilot script (in the session scratchpad, not in the project) run on the laptop
CPU on 2026-12-13.*

---

## 0. The problem in one paragraph

Today's R-STDP learns **word → chunk** synapses. A synapse that says "the word *camping* points to chunk 202" is
useful only when a later question contains *camping* and wants chunk 202 again. A new question about a
different event cannot use it, so the oracle reward lifts the SNN's own recall@10 from 0.624 to 0.797 on the
feedback questions and leaves unseen ones unchanged (0.584 → 0.585, `HYBRID_RESULTS.md` §8). To transfer, the
learned weights must be **shared across questions and across chunks**. They must sit between feature spaces,
not between a question word and a chunk id. Two mechanisms do this:

* **(c) feature associations:** question features → answer features. "A question that contains *book* tends
  to be answered by turns that contain *novel*, *read* or *author*." The lesson applies to every chunk with
  those features, including chunks no question has rewarded yet.
* **(d) a learnable population code:** the random projection that turns the question's embedding into a
  sparse code is adapted, so that question codes move toward the codes of the turns that answer them. One
  shared map serves all questions: it learns a systematic question → answer shift in embedding space.

Both start at zero (M = 0, A = 0), so on question 1 the system is exactly today's system.

---

## 1. Setting and notation

* Memory: **pooled LoCoMo** (all 5,882 turns in one SNN). Transfer between conversations is impossible
  with one memory per conversation, the same reason `learning.py` uses the pooled memory.
* Base SNN: `FeatureSNNMemory` exactly as now (entity, concept, population and word groups → address
  neurons, relative θ, first-spike readout, inhibition after `top_k` = 50).
* For a question q:
  * x̃_q is the centred, normalised BGE embedding (`FeatureSNNMemory._norm`);
  * s_q ∈ {0,1}^{n_pop}·[0,1] is its population code: k-WTA of P x̃_q, where P is the fixed sparse ±1
    projection, n_pop = 32,768 and pop_k = 1,024 in the pooled tuning;
  * r_c ∈ [−1, 1] is the reward of chunk c, from the oracle or the reranker (section 4).
* Chunk c has stored features: entity strings, its 3 nearest concepts, its population code s_c (all
  fixed at storage), plus one **new fixed group, chunk words**. Its synapses connect each content word of
  the chunk to the chunk, with weight idf_C(w). This group is the target space in which "*novel*" can be
  activated; its own gain is 0, so it does not duplicate BM25.

---

## 2. (c) Feature-level association layer

### 2.1 Pre- and post-synaptic vectors

**Pre** (question side), x_q ∈ ℝ^{F_pre}, four blocks. Each block is L1-normalised and then weighted by
β_g:

| block | features active for q | value |
|---|---|---|
| qword | the question's content words (`content_words`) | 1/n |
| entity | the question's known entity strings | the existing idf-weighted rates |
| concept | the 3 nearest concept prototypes | cosine similarity |
| pop | the **64 strongest** of the question's 1,024 active population neurons | their activation |

Only 64 population neurons are used here, which keeps the update to 64 × |post| entries instead of
1,024 × |post| (section 7: the update costs 2.8 ms per question).

**Post** (answer side), y_c ∈ ℝ^{F_post}. Each block is L2-normalised and then weighted by γ_g:

| block | features of chunk c | value |
|---|---|---|
| cword | its content words, **only those whose chunk document frequency is below δ_df** | idf_C(w) |
| entity | its entity strings, same df filter | the stored synapse weight × idf |
| concept | its 3 nearest prototypes | cosine similarity |

The population code is deliberately **not** a post block; mechanism (d) handles the continuous code. This
keeps (c) and (d) separable in the ablation, and it keeps M small.

**Why the df filter.** The pilot shows the most frequent chunk words are chatter and names: *it's* 23.8%,
*john* 23.3%, *photo* 21.5%, *shares* 20.9%, *great* 18.9%, *thanks* 15.3%, *maria* 9.2%. Without the
filter, every rewarded turn teaches "question → *photo*, *john*, *thanks*". δ_df is tuned in {0.01, 0.02,
0.05}; a speaker who talks in about half of one conversation's turns sits near 5% in the pooled memory.

### 2.2 Update (three-factor rule)

For one question, after its answer has been scored:

```
y⁺ = Σ_{c: r_c > 0} r_c · y_c / Σ_{c: r_c > 0} r_c              (reward-weighted mean of rewarded chunks)
y⁻ = Σ_{c: r_c < 0} |r_c| · y_c / Σ_{c: r_c < 0} |r_c|          (same for rejected chunks; 0 if none)
post = top_Kpost( y⁺ − λ_neg · y⁻ )                             (keep the K_post = 64 largest |entries|)

ΔM[f, g] = η_M · ρ_f · x_q[f] · post[g]          for f active in x_q, g in post, f ≠ g (no self-association)
ρ_f      = 1 / sqrt(1 + n_f)                     n_f = number of earlier updates in which feature f took part
```

* **η_M · reward · pre · post** is your rule. The reward enters through y⁺ and y⁻: rewarded minus rejected.
* **ρ_f** (an adaptive pre-synaptic rate) stops frequent question features from dominating. *john* (237
  questions), *2023* (129), *jolene* and *evan* (about 107 each) are the most frequent question words. With
  ρ_f their rows converge to an average rather than growing with every question.
* **f ≠ g:** a question word associating to the same word in chunks is lexical matching, which BM25 and the
  entity group already do. Forbidding it forces the layer to learn *new* associations. Allowing it is one
  ablation.

### 2.3 Keeping M bounded and sparse

Applied after every update:

1. **Decay:** M ← (1 − λ_d) · M, with λ_d ∈ {0, 1e-3} (tuned). It is implemented lazily as one global scale
   factor, so it costs nothing per entry. With decay, M tracks recent statistics instead of summing forever.
2. **Cap:** M[f, g] ∈ [−m_max, m_max], with m_max = 1. Because x_q and post are normalised, one question can
   change an entry by at most η_M.
3. **Row budget:** each row keeps its R = 256 largest |M| entries; entries with |M| < ε = 1e-4 are deleted.
   This bounds memory at F_pre × 256. The pilot reached 1.17 M non-zeros after 200 synthetic worst-case
   questions without the budget; with it, at most 256 per active row.
4. **Negative weights are allowed.** "Questions like this are *not* answered by turns like that" becomes
   inhibition. The cap and the decay apply to them too.

### 2.4 Forward pass: what the layer adds to the address neurons

```
a        = k-WTA_{K_a}( M^T x_q )                     K_a = 256 strongest associated answer features (by |a|)
I_assoc  = W_post^T a                                 W_post: the fixed feature → address synapses of the
                                                      cword, entity and concept groups
I_c      = I_base,c + g_A · I_assoc,c                 I_base = today's input current (group-normalised groups)
```

**This group must not be group-normalised.** The existing `group_norm` divides each group by its own
maximum. With an almost empty M after one question, that would scale a tiny, random association up to full
strength. Instead, I_assoc stays on its natural scale. It is bounded because x_q is L1-normalised and
|M| ≤ m_max, so it starts at 0 and grows only as M fills. g_A is tuned. The relative threshold, firing order
and inhibition are unchanged.

---

## 3. (d) Learnable population code (query side)

### 3.1 Parametrisation

```
s_q = k-WTA_{pop_k}( P (I + A) x̃_q − b )            A: 1,024 × 1,024, starts at 0;  b: n_pop thresholds, start at 0
```

* **Only the question's code is learned.** Chunk codes s_c stay as stored (A = 0 at storage). So learning
  never re-encodes the memory and can never corrupt what is stored, as the original design required.
* P(I + A) is the learned projection. Storing A instead of a learned dense P (32,768 × 1,024 = 134 MB) costs
  4 MB, and P keeps its sparse random structure. A low-rank A = U Vᵀ (rank 32) is one ablation, in case the
  full A overfits.

### 3.2 Update

Define the back-projection of a code into embedding space, z(s) = Pᵀ s / ‖Pᵀ s‖ (the direction the code
stands for). Then:

```
z⁺ = normalise( Σ_{c: r_c > 0} r_c · z(s_c) )          z⁻ = normalise( Σ_{c: r_c < 0} |r_c| · z(s_c) )
x' = (I + A) x̃_q                                        (the current adapted question vector)
ΔA = η_A · [ (z⁺ − λ_neg · z⁻) − κ · x' / ‖x'‖ ] · x̃_qᵀ
```

* The first term is your rule: reward × post (the codes of rewarded minus rejected chunks, back-projected)
  × pre (the question's input). It pulls the question's code toward rewarded codes and pushes it away from
  rejected ones.
* The **−κ x'** term (κ = 1) makes it a delta rule. The update shrinks to zero once the question's code
  already points at the rewarded chunks, so A converges instead of growing without bound.

### 3.3 Sparsity and stability

* **Sparsity is structural.** k-WTA always keeps exactly pop_k winners, whatever A is, so learning cannot
  make the code dense. A test will check this.
* **Norm bound:** after each update, if ‖A‖_F > a_max (2, tuned), A is rescaled to a_max. So the learned
  part can never swamp the identity.
* **Decay toward the random code:** A ← (1 − λ_A) A. If feedback stops, the code drifts back to the original
  random code, never somewhere arbitrary.
* **Homeostasis against "hog" neurons:** once A exists, a few population neurons could start winning for
  every question. Each neuron j keeps an exponential moving average f_j of how often it wins, and its
  threshold moves with b_j ← b_j + η_b (f_j − pop_k / n_pop) (intrinsic plasticity). Frequent winners get
  harder to activate.

### 3.4 Control (f): the same adapter on dense retrieval

(d) is close to a learned linear "query adapter". Such adapters are known to help dense retrieval directly,
so the honest control is **(f)**: learn A with the same rule but z_c = x̃_c (the chunk's own embedding), and
use (I + A) x̃_q in the **dense** retriever instead of the SNN.
* If (f) ≥ (d), the gain is the adapter, not the spiking code, and we say so.
* This is the same kind of check as the population-only ablation in the main study.

---

## 4. Rewards

* **Oracle** (upper bound, clearly labelled): `reward.oracle_rewards`. +1 for gold, −1 for the SNN's
  non-gold top 10.
* **Reranker:** `reward.reranker_rewards` (+1 for the reranker's top 3 with logit > 0; −1 for SNN top-10 picks
  that the reranker ranks below 20 and scores below 0). One variant is tuned on conversations 1–3 only:
  **confidence-scaled** reward r_c = clip(score_c / τ_r, −1, 1) instead of ±1, so weak verdicts teach less.
* Both reuse the existing functions unchanged (imported, not edited).
* Known noise: on LoCoMo 67% of the reranker's +1 rewards go to non-evidence turns. That is an upper bound on
  the error, because evidence labels are incomplete (`HYBRID_RESULTS.md` §8).

---

## 5. Combining with BM25 + dense

* RRF as now: w_bm25 = w_dense = 1. The SNN's list is computed with I_base + g_A I_assoc and the learned code.
* **It works from question 1:** M = 0 and A = 0 reproduce today's SNN exactly, so the first answers equal
  today's proposed system. A test will check that the lists are identical.
* **Optional growing SNN weight**, as a separate variant, run only for (e):

```
h_snn(t)   = 1 if any chunk with r_c = +1 is in the SNN's top 10 for question t, else 0
h_dense(t) = the same for dense's top 10
ĉ(t)       = exponential moving average (α = 0.02) of h_snn − h_dense
w_snn(t)   = clip( w_0 · exp(κ_w · ĉ(t)), w_min, w_max )      w_0 = 0.5 (tuned pooled value), w_min 0.25, w_max 2
```

  The signal uses only the reward, which is the reranker in the real system, never gold labels. Gold enters
  only in the oracle runs. If the SNN starts outperforming dense on what the reranker accepts, it gets more
  votes; if not, its weight drifts down to 0.25. That follows the θ experiments' lesson: weak SNN votes
  should not crowd out BM25.

---

## 6. Evaluation: streaming (prequential) on LoCoMo

### 6.1 Splits (no tuning on reported questions)

Questions per conversation (0-based, from the pilot): 0: 150, 1: 81, 2: 152 | 3: 199, 4: 178, 5: 123, 6: 150,
7: 191, 8: 156, 9: 155.

| set | content | size | use |
|---|---|---|---|
| tuning | conversations 0–2 | 383 | all hyperparameters (section 6.4); never reported |
| **H_conv** | conversation 9, every question | 155 | fixed held-out set: an **unseen conversation** |
| **H_q** | 15% of conversations 3–8's questions, random (seed 0), stratified by conversation | ≈ 150 | fixed held-out set: **unseen questions about seen conversations** |
| **stream S** | the remaining questions of conversations 3–8 | ≈ 847 | answered, scored, then learned from |

H_q is the main generalisation test: an agent mostly gets new questions about people it already knows.
H_conv is the harder one: transfer to a conversation no question has touched.

### 6.2 Protocol for one run (method, reward, start, order, seed)

```
build the system (pooled, chosen start); M = 0, A = 0
measure checkpoint 0 on H_q, H_conv
for t, q in enumerate(order(S)):
    answer q (BM25, dense, SNN → RRF → reranker over the top 30) and record its metrics   ← scored first
    reward ← oracle or reranker on this answer
    update (b) / (c) / (d) / (e) from (q, answer, reward)                                 ← learned after
    if (t + 1) % 100 == 0 or last: measure H_q, H_conv and the retention set; nothing is learned from them
```

* **Prequential accuracy:** the window of the last 100 stream questions, each scored **before** it was
  learned from, so every one was unseen when scored. Also reported cumulatively.
* **Retention set:** the first 150 stream questions, asked again at each checkpoint. They show memorisation
  and forgetting separately from generalisation. This curve is not counted as unseen.
* **Metrics at every checkpoint**, at three stages:
  * SNN alone: R@10;
  * fused list before the reranker: R@10 and **R@30** (whether the gold reaches the shortlist);
  * final after the reranker: hit@1, R@5, R@10.
* **Headroom:** the reranker can only improve what reaches its top 30. On the tuning questions, the fused
  recall@30 is about 0.845 (the tuning log), so roughly 15% of gold turns never reach the reranker. That is
  what learning must fix.

### 6.3 Conditions

| | method | rewards |
|---|---|---|
| (a) | no learning (today's proposed system) | – |
| (b) | today's word → chunk R-STDP (word gain 0.1, η 0.5, `tuning/locomo_learning.json`) | oracle, reranker |
| (c) | feature associations | oracle, reranker |
| (d) | learnable population code | oracle, reranker |
| (e) | c + d (+ the adaptive SNN weight as a sub-variant) | oracle, reranker |
| (f) | control: the same adapter on dense, no SNN learning | oracle, reranker |

Each condition runs from two starts:
* **start-tuned:** `tuning/locomo.json` pooled;
* **start-weak:** the untuned draft defaults (`retrievers.SNN_DEFAULTS`: n_pop 8,192, pop_k 64, θ 0.1, default
  gains).

Repetitions: **5 question orders × 3 SNN seeds = 15 runs** per condition for start-tuned; 5 runs (order k with
seed k) for start-weak. (a) is the paired baseline for every run with the same order and seed.

**Confidence bands.**
* Learning curve: the difference to (a) at each checkpoint, with the 2.5–97.5% range over runs.
* Final checkpoint: a paired bootstrap over held-out questions (metric averaged over runs per question,
  10,000 resamples) plus a sign-flip permutation p-value, i.e. the same statistics as `hybrid_compare.py`.
* Caveat, as before: questions cluster by conversation, so the intervals are somewhat too narrow.

### 6.4 Tuning (conversations 0–2 only)

* Tuning stream = the questions of conversations 0–1 (231); tuning held-out = conversation 2 (152).
* 3 orders, reranker reward.
* Criterion: tuning held-out fused recall@30 at the end of the stream, mean over orders.
* Grid:

| knob | values |
|---|---|
| (c) η_M | 0.05, 0.2, 0.5 |
| (c) g_A | 0.1, 0.3, 1 |
| (c) δ_df | 0.01, 0.02, 0.05 |
| (c) λ_d | 0, 1e-3 |
| (d) η_A | 0.01, 0.05, 0.2 |
| (d) a_max | 1, 2 |
| (d) full or rank-32 A | both |
| reward | ±1, confidence-scaled |

  This is searched one mechanism at a time (about 60 settings), not as the full product.
* The oracle runs reuse the same settings. If the tuning chooses "no learning" (gain 0) for a mechanism, I
  report that and run it once with the least harmful active setting, clearly labelled, as was done for LIMIT.

---

## 7. Files (new modules only; no existing file is edited)

| new file | content |
|---|---|
| `hybrid_memory/assoc_layer.py` | `FeatureAssociation`: pre/post feature extraction (including the chunk-word group and the df filter), update (2.2), decay, caps and row budget (2.3), forward pass (2.4), state/load |
| `hybrid_memory/learned_code.py` | `QueryCodeAdapter`: A (full or low-rank), homeostatic thresholds, update (3.2), bounds (3.3); `DenseAdapter` for control (f) |
| `hybrid_memory/plastic_snn.py` | `PlasticSNN`: **wraps** a `FeatureSNNMemory` without changing it. It calls the base `encode_query` and `input_current`, swaps in the adapted population code, adds g_A · I_assoc, and reuses the base `spike_times` / readout. `feedback()` dispatches to (b), (c), (d) |
| `hybrid_memory/adaptive_fusion.py` | the competence tracker and w_snn(t) (section 5) |
| `hybrid_memory/stream_eval.py` | the prequential runner (6.2): orders, seeds, checkpoints, both rewards, both starts. Writes `results/stream/locomo_<condition>.json` and a per-question CSV |
| `hybrid_memory/stream_tune.py` | tuning (6.4) → `tuning/locomo_stream.json` (a new file) |
| `hybrid_memory/stream_report.py` | learning-curve plots (PNG), tables and statistics → `docs/STREAM_RESULTS.md` |
| `tests/test_plastic.py` | see below |

**Reused unchanged by import:** `bench_data`, `retrievers`, `fusion.rrf`, `reward`, `rerank.BenchReranker`,
`learning.fresh_copy`, `hybrid_compare` statistics.

**Reranker cache.** New reranker scores go to `results/stream/rerank_extra.npz`. The main cache
`work/rerank_cache_*.npz` is read but never written, as in the θ experiments.

**Tests (`tests/test_plastic.py`):**
* With M = 0 and A = 0, `PlasticSNN` gives exactly the lists of `FeatureSNNMemory` (on 300 questions) and
  (a) reproduces the pooled benchmark's top 10 for every report question.
* The population code keeps exactly pop_k winners after many random updates of A.
* M stays within [−m_max, m_max] and within the row budget; ‖A‖_F ≤ a_max.
* No leakage: in the prequential loop, a question's recorded metrics do not change if its own update is
  replaced by a no-op.
* The SNN state still holds no chunk text (the feature vocabularies are the only strings).

---

## 8. Timings measured in the pilot, and run-time estimates

Pilot: read-only, `tuning/locomo.json` pooled, seed 1, 200 report questions, laptop CPU (10 torch threads).

| operation | measured |
|---|---|
| build the pooled SNN, tuned (32,768 / 1,024) | 7.2 s (once per seed, then copied) |
| build the pooled SNN, draft defaults (8,192 / 64) | 2.6 s |
| BM25 + dense per question | 2.4 ms |
| SNN retrieve per question | 2.1 ms |
| today's word → chunk feedback per question | 0.2 ms |
| chunk-word group build (5,909 words) | 0.1 s |
| association update per question (synthetic worst case: 78 pre × 75 post, sparse add + decay) | 2.8 ms |
| association forward per question (K_a = 256, 5,882 chunks) | 0.6 ms |
| adapter encode + update per question (1,024 × 1,024 A, n_pop 32,768) | 8.4 ms |
| cross-encoder on **new** pairs (MiniLM, max_length 256) | 95 pairs/s |
| share of judged pairs not yet in the reranker cache (a different SNN list than the benchmark's) | 1.7% |

**Per run** (start-tuned):
* Stream of about 847 questions at about 20 ms each: about 17 s.
* 9 checkpoints × about 455 questions (H_q + H_conv + retention) at about 15 ms each: about 60 s.
* So **about 1.5 min per run** if the reranker pairs are cached.

**New reranker pairs:**
* A run judges about 40 pairs per answered question, so about 200,000 lookups.
* At 2–10% missing (learned lists drift further from the cached ones than the pilot's list did), that is
  4,000–20,000 new pairs: 1–4 min the first time. Later runs mostly hit those new pairs.

| phase | runs | estimate |
|---|---|---|
| 0. implement + tests; then time one full run of each condition to confirm the per-run figure | – | (code); 15 min of runs |
| 1. tuning on conversations 0–2 (about 60 settings × 3 orders, short streams) | ≈ 180 short runs | 1–1.5 h |
| 2. main, start-tuned: 11 conditions × 15 runs | 165 | ≈ 4 h + up to 1 h of new reranker pairs |
| 3. start-weak: 11 conditions × 5 runs | 55 | ≈ 1.3 h |
| 4. adaptive SNN weight variant of (e): 2 rewards × 15 runs | 30 | ≈ 0.75 h |
| 5. report, plots, statistics | – | minutes |

Total about **8 h of compute**, run one phase at a time with sleep disabled (`powercfg /change
standby-timeout-ac 0`). Phase 2 can be cut to 5 orders × 1 seed (55 runs, about 1.5 h) if the 15-run version
is too long. I will re-estimate after phase 0's measured run.

---

## 9. Risks and what the design does about each

| risk | where it bites | mitigation | how we will see it |
|---|---|---|---|
| **Noisy reward** (67% of reranker +1 on non-evidence) | (c) learns associations to wrong turns' features; (d) pulls codes toward wrong turns | reward-weighted means over several chunks; confidence-scaled reward (tuned); decay forgets old errors; the oracle run separates "the mechanism fails" from "the reward fails" | reward error rates per checkpoint; gap between oracle and reranker curves |
| **Imitating the reranker** | reranker-reward learning at best teaches the shortlist what the reranker likes; on LoCoMo that is mostly fine, because the reranker is the final judge | none needed for LoCoMo; noted as the ceiling of this design | – |
| **Over-generalising frequent words** (speaker names: *john* is in 237 questions and 23% of turns) | (c) | df filter on post features; adaptive pre-synaptic rate ρ_f; no self-association | share of total |M| on name features; top associations printed at each checkpoint |
| **Forgetting / drift** | both | decay plus caps; the delta rule in (d); the retention set | the retention curve; ‖A‖, nnz(M) and |M| mass over time |
| **Runaway or dense codes** | (d) | structural k-WTA; ‖A‖ bound; homeostatic thresholds | winner-frequency histogram (max f_j / mean f_j) |
| **SNN votes crowding out BM25** (the cause of today's −0.011 hit@1) | fusion | M, A start at 0; adaptive w_snn variant | first prequential window vs (a): must not be worse |
| **Too little data:** about 850 questions for a mapping with millions of potential entries | (c) mostly | row budget, sparsity, low-rank A option | tuning-stream curves; if flat with the oracle, stop |
| **Tuning overfit** (a winner's curse, as in §7.6 of the walkthrough) | everything | tuning only on conversations 0–2, a small grid, all reports on conversations 3–9 | – |
| **The gain is really the adapter, not the SNN** | (d) | control (f) | (d) vs (f) |

---

## 10. What counts as success (fixed before running)

Main comparison: the method vs (a), same order and seed, on **H_q**, with the **reranker reward**, at the final
checkpoint.

1. **Success:**
   * held-out **fused recall@30 ≥ +0.02** over (a) with p < 0.05;
   * final **R@10 after the reranker not worse** (≥ −0.005);
   * the held-out difference **grows with the stream**: the slope over checkpoints has a 95% interval
     above 0;
   * it **beats (b)**, today's learning;
   * for (d), it **is not explained by (f)**: (d) or (e) beats (f), or (c) adds significantly on top of (f).
2. **Strong success:** in addition, final hit@1 or R@10 after the reranker is significantly above (a) on H_q,
   and H_conv (the unseen conversation) also improves.
3. **Partial success:** the criteria hold with the **oracle** reward but not with the reranker reward. Then the
   mechanism generalises and the reward is the bottleneck, and the next step is a better reward signal.
4. **Failure:** no held-out gain even with the oracle. Then the design does not generalise on LoCoMo, and we
   stop and write it up as a negative result.

In every case: the first 100 prequential questions must not be worse than (a) by more than 0.01 (no early
harm).

**My prior, for calibration.** I expect (d) with the oracle to give a small held-out gain in fused
recall@30 (about +0.01 to +0.03), and (f) to give about the same. I expect (c) to be limited by data size and
the reranker reward to erase most gains. The experiment is designed so that any of these outcomes can be
stated clearly.

---

## 11. Decisions I need from you before coding

1. Held-out design: H_conv = conversation 10 (0-based 9) plus H_q = 15% of conversations 4–9 (OK, or
   different?).
2. Run budget: the full 15 runs per condition (about 8 h in all), or 5 runs per condition first (about 3.5 h)?
3. Should control (f), the dense adapter, be included? I recommend yes: it is what keeps any claim about the
   SNN honest.

## Addendum (2026-12-14): reranker decisions that change the stream setup

Full reasoning: docs/RERANKER_CHOICE.md, sections 6, 9 and 10.

**Answering model:** gte_mb (Alibaba-NLP/gte-reranker-modernbert-base, f7481e6), fp32, rerank depth 20. It replaces MiniLM-L6 everywhere in the stream (curves "after rerank").

**Teacher:** z-scored gte_mb alone (`hybrid_memory/rr_teacher_final.py`).
- z is computed over the judged set: the fused top 30 plus the SNN's top 10.
- **+1:** z > 2.88 and raw > 1.90.
- **−1:** an SNN-top-10 chunk with z < 1.25; at most `cap` per question, lowest z first.
- This replaces `reward.reranker_rewards` (the top-3 / rank-20 rule).

**Teachers in the 5-run pilot** (5 orders × seed 1):
- gte_mb with cap = 3;
- **gte_mb with cap = 1** (added: does the roughly 9:1 ratio of −1 to correct +1 on LoCoMo slow learning?);
- the oracle;
- MiniLM-L6 with the old rule, as the historical reference.

**Upgrade path:** if the teacher-vs-oracle gap is large, try MEAN gte_mb+yuanbao06 as the teacher. Its tuning scores are cached; the stream pairs would need a Colab run, to be asked for first.

**Cache misses:** `hybrid_memory/live_cache.py` (LiveCache).
- **First** it uses the Colab-scored pool in `work/rr_cache_gte_mb.npz`, which is read only.
- **On a miss** it scores live on the laptop with gte_mb (same model, revision and fp32).
- Live scores go to `results/stream/live_gte_mb.npz`, never to the main cache. Every miss is logged to `results/stream/live_gte_mb.npz.log.jsonl`.
- Live scoring is capped at 300 pairs per run. Past that, the run stops and reports instead of grinding on the CPU.
- Each curve report includes the miss counts.
