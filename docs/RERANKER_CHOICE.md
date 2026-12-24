# Choosing the rerankers: a teacher and an answering model

All numbers come from **tuning questions only**:
- **LoCoMo:** conversations 1–3 (0-based 0–2), 383 questions.
- **LIMIT:** the 200 tuning queries of `work_limit/split.json`.

Shortlists come from the proposed system: BM25 + dense + SNN with RRF, the tuned settings and SNN seed 1. Each question's shortlist is the fused top k, plus the SNN's own top 10, which the −1 rule judges.

Code: `hybrid_memory/reranker_zoo.py` (all models), `rr_choice.py` (build / merge / analyze), `rr_speed.py` (laptop cost), `colab_rr.py` (Colab scoring).
Raw results: `results/reranker_choice/` (`analysis.json`, `depth.json`, `laptop/`, `laptop_vs_colab.json`, `teacher_matched_recall.json`).
Caches: one per model, `work*/rr_cache_<key>.npz`. They hold exactly the exported tuning pairs, with no other model's scores.

**Caveat:** LoCoMo has unlabelled relevant turns, so LoCoMo reward precision is understated. Compare models with each other, not with 1.0. LIMIT's labels are complete.

## 0. Candidates (pinned revisions and licences)

| key | model | revision | licence | scoring (from the card) |
|---|---|---|---|---|
| minilm6 (baseline) | cross-encoder/ms-marco-MiniLM-L-6-v2 | 233902d | apache-2.0 | classification logit |
| minilm12 | cross-encoder/ms-marco-MiniLM-L-12-v2 | 7b02352 | apache-2.0 | classification logit (card example matched to 1e-5) |
| mxbai_xs | mixedbread-ai/mxbai-rerank-xsmall-v1 | b5c6e9d | apache-2.0 | logit → sigmoid |
| bge_base | BAAI/bge-reranker-base | 2cfc18c | MIT | logit, max_length 512 |
| jina_v2 | jinaai/jina-reranker-v2-base-multilingual | 9cfeff2 | **cc-by-nc-4.0 (non-commercial)** | remote code, logit → sigmoid (card matched) |
| gte_mb | Alibaba-NLP/gte-reranker-modernbert-base | f7481e6 | apache-2.0 | logit, max_length 512 (card matched) |
| qwen06 | Qwen/Qwen3-Reranker-0.6B | e61197e | apache-2.0 | p(yes) from the card's prefix, suffix and default instruction |
| yuanbao06 | Yuanbao-Search/Yuanbao-Reranker-0.6B | 67ca28e | apache-2.0 | Qwen3-style prompt with the card's blank lines and position IDs (card matched) |
| qwen4b | Qwen/Qwen3-Reranker-4B | 22e6836 | apache-2.0 | **not run**: stopped on Colab while loading for the precision check (see §7) |

Stored score = the raw logit, or the log-odds of yes − no for the decoders. The card's score is sigmoid(raw), so the ordering is identical. No pair was truncated.

## 1. Rerank depth: share of questions with a gold chunk in the fused top k (mean recall@k in brackets)

| k | LoCoMo per conversation | LoCoMo pooled | LIMIT |
|---|---|---|---|
| 10 | .739 (.686) | .736 (.673) | 1.000 (1.000) |
| 15 | .822 (.772) | .809 (.753) | 1.000 |
| 20 | .875 (.821) | .843 (.793) | 1.000 |
| 30 | .909 (.864) | .888 (.845) | 1.000 |
| 50 / 100 | – | – | 1.000 |

## 2. Teacher table

**Measures:**
- **Reward precision:** the share of +1 rewards that land on evidence.
- **Reward recall:** the share of shortlist evidence that gets +1.
- **−1 on gold:** the share of −1 rewards that land on evidence.

**Calibration:** each model's threshold on its raw score is chosen on a fixed random half of the tuning questions (seed 0) to maximise F0.5 of the +1 rewards. All numbers are reported on the other half. The reward rule is `reward.reranker_rewards`: +1 for the top 3 above the threshold; −1 for the SNN's top 10 when ranked below 20 and scored below the threshold.

### 2a. LoCoMo, pooled memory (the stream experiment's setting), reporting half = 192 questions

| model | thr (F0.5) | precision | recall | n(+1) | −1 on gold (n −1) | thr 0: precision | recall | n(+1) | P at recall ≥ .30 | P at recall ≥ .50 |
|---|---|---|---|---|---|---|---|---|---|---|
| minilm6 (baseline) | 4.07 | .500 | .305 | 116 | .003 (393) | .315 | .579 | 349 | .516 | .363 |
| **minilm12** | 5.10 | **.541** | .311 | 109 | .002 (409) | .296 | .600 | 385 | **.564** | **.394** |
| mxbai_xs | 0.27 | .479 | .358 | 142 | .000 (391) | .446 | .411 | 175 | .523 | .376 |
| bge_base | −0.48 | .353 | .289 | 156 | .006 (476) | .362 | .247 | 130 | .342 | .269 |
| jina_v2 | 0.17 | .295 | .447 | 288 | .002 (470) | .290 | .511 | 334 | .337 | .292 |
| gte_mb | 2.66 | .461 | .405 | 167 | .000 (477) | .240 | .726 | 576 | .508 | .374 |
| qwen06 | 8.92 | .440 | .211 | 91 | .000 (425) | .267 | .737 | 524 | .356 | .331 |
| yuanbao06 | 6.23 | .535 | .279 | 99 | .000 (425) | .322 | .721 | 425 | .406 | .375 |
| qwen4b | not run | | | | | | | | | |

Bootstrap 95% CIs (5,000 resamples of the reporting-half questions):

| comparison | estimate | 95% CI |
|---|---|---|
| minilm12 precision | .541 | [.443, .645] |
| gte_mb precision | .461 | [.390, .538] |
| yuanbao06 precision | .535 | [.430, .649] |
| minilm12 − gte_mb | +.081 | [−.000, +.163] |
| minilm12 − yuanbao06 | +.005 | [−.101, +.110] |

The LoCoMo precisions of the top models overlap.

LoCoMo per conversation gives the same picture: minilm12 .554 (calibrated) and mxbai_xs .565 (at matched recall .30) lead, with yuanbao06 .505 and gte_mb .415. Full rows are in `analysis.json`.

### 2b. LIMIT, reporting half = 100 queries

| model | thr (F0.5) | precision | recall | n(+1) | −1 on gold (n −1) | thr 0: precision | recall | n(+1) | P at recall ≥ .85 | P at recall ≥ .95 |
|---|---|---|---|---|---|---|---|---|---|---|
| minilm6 (baseline) | 1.02 | .631 | .650 | 206 | .750 (8) | .643 | .785 | 244 | .620 (R .84) | .567 (R .85) |
| minilm12 | 0.97 | .594 | .645 | 217 | .600 (5) | .599 | .770 | 257 | .560 (R .82) | .543 (R .82) |
| mxbai_xs | −1.55 | .451 | .485 | 215 | .900 (20) | .286 | .010 | 7 | .397 (R .60) | .397 (R .60) |
| bge_base | −4.87 | .398 | .495 | 249 | .769 (13) | .100 | .005 | 10 | .377 (R .57) | .377 (R .57) |
| jina_v2 | −0.91 | .789 | .895 | 227 | .500 (4) | .788 | .130 | 33 | .818 | .754 (R .92) |
| **gte_mb** | 1.89 | **.941** | .885 | 188 | .000 (2) | .650 | .975 | 300 | **.960** | **.900** |
| qwen06 | 4.80 | .749 | .865 | 231 | .000 (1) | .630 | .935 | 297 | .747 | .676 (R .93) |
| yuanbao06 | 2.17 | .893 | .915 | 205 | .000 (0) | .714 | .975 | 273 | .905 | .847 (R .97) |
| qwen4b | not run | | | | | | | | | |

Notes on 2b:
- A recall in brackets means the model can't reach the target recall: its +1 rewards stop at the top 3, which hold no more gold.
- LIMIT CIs: gte_mb .941 [.905, .973]; yuanbao06 .893 [.840, .939]; gte_mb − yuanbao06 = +.049 [+.001, +.099].
- −1 rewards are rare on LIMIT (0–25 per model), so the "−1 on gold" rates are noisy.

## 3. Answering table (each cell: the metric after reranking the fused top k)

"none" = the fused order without reranking. Values in brackets are the 0.6B models, which fail the speed rule (§4) and are shown as references only.

### 3a. LoCoMo per conversation

| metric | k | none | minilm6 | minilm12 | mxbai_xs | bge_base | jina_v2 | **gte_mb** | (qwen06) | (yuanbao06) |
|---|---|---|---|---|---|---|---|---|---|---|
| hit@1 | 10 | .381 | .504 | .517 | .501 | .483 | .512 | .535 | (.530) | (.567) |
| | 15 | .381 | .530 | .538 | .525 | .507 | .540 | .561 | (.556) | (.598) |
| | 20 | .381 | .538 | .546 | .527 | .507 | .561 | **.564** | (.559) | (.608) |
| | 30 | .381 | .538 | .546 | .530 | .488 | .540 | .564 | (.561) | (.611) |
| R@5 | 10 | .562 | .640 | .653 | .645 | .622 | .659 | .671 | (.655) | (.670) |
| | 20 | .562 | .710 | .735 | .726 | .685 | .718 | **.760** | (.755) | (.765) |
| | 30 | .562 | .721 | .739 | .740 | .681 | .731 | .766 | (.765) | (.786) |
| R@10 | 10 | .686 | .686 | .686 | .686 | .686 | .686 | .686 | (.686) | (.686) |
| | 20 | .686 | .771 | .778 | .796 | .766 | .801 | **.801** | (.805) | (.817) |
| | 30 | .686 | .788 | .794 | .814 | .765 | .817 | .821 | (.829) | (.841) |

### 3b. LoCoMo pooled

| metric | k | none | minilm6 | minilm12 | mxbai_xs | bge_base | jina_v2 | **gte_mb** | (qwen06) | (yuanbao06) |
|---|---|---|---|---|---|---|---|---|---|---|
| hit@1 | 10 | .379 | .512 | .517 | .501 | .486 | .507 | .538 | (.530) | (.567) |
| | 15 | .379 | .530 | .533 | .522 | .493 | .527 | .546 | (.546) | (.585) |
| | 20 | .379 | .535 | .535 | .525 | .501 | .533 | **.556** | (.546) | (.593) |
| | 30 | .379 | .540 | .543 | .522 | .480 | .520 | .559 | (.546) | (.595) |
| R@5 | 10 | .571 | .634 | .646 | .645 | .605 | .648 | .658 | (.649) | (.651) |
| | 20 | .571 | .682 | .710 | .705 | .660 | .710 | **.731** | (.727) | (.744) |
| | 30 | .571 | .704 | .727 | .718 | .658 | .728 | .755 | (.742) | (.764) |
| R@10 | 10 | .673 | .673 | .673 | .673 | .673 | .673 | .673 | (.673) | (.673) |
| | 20 | .673 | .754 | .760 | .775 | .736 | .775 | **.784** | (.779) | (.791) |
| | 30 | .673 | .768 | .779 | .795 | .736 | .809 | .808 | (.813) | (.829) |

The k=15 rows for R@5 and R@10 are in `analysis.json`.

### 3c. LIMIT (200 tuning queries)

| metric | k | none | minilm6 | minilm12 | mxbai_xs | bge_base | jina_v2 | **gte_mb** | (qwen06) | (yuanbao06) |
|---|---|---|---|---|---|---|---|---|---|---|
| R@2 | 10 | .988 | .853 | .830 | .748 | .750 | .943 | .983 | (.925) | (.978) |
| | 15 | .988 | .838 | .810 | .703 | .705 | .935 | .983 | (.920) | (.975) |
| | 20 | .988 | .830 | .797 | .680 | .667 | .932 | **.980** | (.915) | (.973) |
| | 30 | .988 | .823 | .790 | .623 | .618 | .932 | .980 | (.912) | (.970) |
| | 50 | .988 | .802 | .777 | .588 | .552 | .920 | .975 | (.902) | (.968) |
| | 100 | .988 | .782 | .748 | .542 | .492 | .907 | .973 | (.895) | (.963) |
| R@10 | 10 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | (1.000) | (1.000) |
| | 20 | 1.000 | .968 | .983 | .978 | .958 | .993 | **1.000** | (1.000) | (1.000) |
| | 30 | 1.000 | .965 | .973 | .938 | .935 | .993 | 1.000 | (.998) | (1.000) |
| | 100 | 1.000 | .945 | .953 | .825 | .833 | .990 | .993 | (.988) | (.998) |

### 3d. Paired tests (sign-flip permutation, 20,000 flips)

| comparison | LoCoMo per conversation hit@1 | LoCoMo pooled hit@1 | LIMIT R@2 |
|---|---|---|---|
| gte_mb@20 − minilm6@30 (current system) | +.026, p .22 (wins 32 / losses 22) | +.016, p .50 | **+.157, p < .001** (51 / 2) |
| gte_mb@20 − minilm6@20 | +.026, p .21 | +.021, p .32 | |
| gte_mb@20 − gte_mb@30 | .000, p 1.0 | −.003, p 1.0 | |
| gte_mb@20 − no rerank | | | −.008, p .60 |
| (yuanbao06@10) − gte_mb@20 | +.003, p 1.0 | +.010, p .70 | |
| (yuanbao06@30) − gte_mb@20 | **+.047, p .020** | +.039, p .059 | |
| (qwen06@10) − gte_mb@20 | −.034, p .14 | −.026, p .25 | |

## 4. Quality vs speed (laptop: i7-13620H, fp32, 10 threads, plugged in, "Best performance")

Each entry is seconds per question as LoCoMo / LIMIT. The rule is ≤ 5 s on **both** datasets at the depth the model is used. ✗ = fails the rule.

| model | LoCoMo pairs/s | LIMIT pairs/s | k=10 | k=15 | k=20 | k=30 | LIMIT k=50 / 100 | peak RAM | T4 pairs/s (fp32) |
|---|---|---|---|---|---|---|---|---|---|
| minilm6 | 218 | 93 | .05 / .11 | .07 / .16 | .09 / .22 | .14 / .32 | .5 / 1.1 | 0.53 GB | 605 |
| minilm12 | 116 | 44 | .09 / .23 | .13 / .34 | .17 / .46 | .26 / .69 | 1.1 / 2.3 | 0.58 GB | 362 |
| mxbai_xs | 50 | 23 | .20 / .44 | .30 / .66 | .40 / .88 | .60 / 1.32 | 2.2 / 4.4 | 0.96 GB | 289 |
| bge_base | 23 | 7.8 | .43 / 1.28 | .65 / 1.92 | .87 / 2.55 | 1.30 / 3.83 | ✗ 6.4 / 12.8 | 1.22 GB | 118 |
| jina_v2 | 22 | 7.6 | .45 / 1.32 | .68 / 1.98 | .91 / 2.64 | 1.36 / 3.96 | ✗ 6.6 / 13.2 | 2.27 GB | 117 |
| **gte_mb ← chosen, k=20** | 18 | 5.8 | .56 / 1.73 | .85 / 2.59 | **1.13 / 3.45** | ✗ 1.69 / 5.18 | ✗ 8.6 / 17.3 | 1.01 GB | 87 |
| qwen06 | 2.3 | 1.1 | ✗ 4.4 / 8.7 | ✗ | ✗ | ✗ 13.3 / 26.2 | ✗ | 5.04 GB | 17 |
| yuanbao06 ← best regardless of speed (k=30) | 2.3 | 1.1 | ✗ 4.3 / 8.7 | ✗ | ✗ | ✗ 13.0 / 26.2 | ✗ | 3.95 GB | 17 |

**Speed-ups** (tried only for the models that fail the rule, i.e. the two 0.6B decoders; quality measured on the 500 check pairs against the same model's fp32):

| speed-up | pairs/s LoCoMo / LIMIT | max \|Δp\| | corr with fp32 | hit@1 / R@2 changed on the 12 check questions | verdict |
|---|---|---|---|---|---|
| qwen06 torch dynamic int8 | 3.4 / 1.8 | .992 | .51 | 6 of 10 LoCoMo, 2 of 2 LIMIT | rejected (≫ .005) |
| yuanbao06 torch dynamic int8 | 3.5 / 1.9 | .988 | .75 | 2 of 10 LoCoMo, 1 of 2 LIMIT | rejected |
| qwen06 ONNX fp32 | 1.9 / 0.86 (slower) | 1e-5 | 1.000 | none | rejected (no gain): the exported graph computes the vocabulary head at every position |

Even with a speed-up within the quality bound, the 0.6B models would need about 2× on LIMIT at k=10.
Timings first taken throttled on battery are kept in `laptop/*_throttled.json`; the cross-encoders were 1.3–1.9× slower then.

## 5. fp16 and laptop-vs-Colab checks

| model | fp16 max \|Δp\| | fp16 max \|Δraw\| | fp16 order changes (of 12 questions) | NaN/inf | determinism (fp32 twice) | Colab precision used | laptop vs Colab fp32: max \|Δraw\| / order changes |
|---|---|---|---|---|---|---|---|
| minilm6 | .0013 | .009 | 4 | 0 | 0 | fp32 | 7.6e-6 / 0 |
| minilm12 | .0010 | .009 | 3 | 0 | 0 | fp32 | 8.6e-6 / 0 |
| mxbai_xs | .0013 | .006 | 5 | 0 | 0 | fp32 | 1.1e-5 / 0 |
| bge_base | .0012 | .043 | 4 | 0 | 0 | fp32 | 2.7e-5 / 1* |
| jina_v2 | .0009 | .004 | 3 | 0 | 0 | fp32 | 6.9e-6 / 0 |
| gte_mb | .0015 | .006 | 6 | 0 | 0 | fp32 | 6.9e-6 / 1* |
| qwen06 | **.0132** | .056 | 6 | 0 | 1e-4 | fp32 | 6.8e-5 / 0 |
| yuanbao06 | .0051 | .028 | 6 | 0 | 0 | fp32 | 2.9e-5 / 0 |

\* The two laptop-vs-Colab order changes are adjacent non-gold chunks deep in a LIMIT list (ranks 32/33 and 86/87), with score gaps of 4.5e-6 and exactly 0: ties.

Further checks:
- **Versions:** Colab ran with the laptop's pinned versions (transformers 4.57.6, huggingface-hub 0.36.2, tokenizers 0.22.2).
- **Consistency with the existing MiniLM caches:** on all shared pairs, the new minilm6 cache matches the project's existing MiniLM caches to 1.1e-5 (LoCoMo, 15,772 pairs) and 1.7e-5 (LIMIT, 20,000 pairs).

## 6. Choices and why

**Answering model: gte_mb (gte-reranker-modernbert-base) at depth 20.**
- **Why it wins:** among the six models that meet the speed rule, it has the best LoCoMo hit@1 at every depth: per conversation .564 at k=20/30, pooled .556–.559.
- **Why k=20:** k=30 breaks the rule on LIMIT (5.18 s). At k=20 nothing is lost: per-conversation hit@1 is the same at k=20 and k=30, pooled is −.003 (p 1.0), and LIMIT R@2 is .980 at both.
- **Tie-breaker:** LIMIT R@2 .980, where every other cross-encoder is ≤ .943.
- **Against MiniLM-L6:**
  - Not significant on LoCoMo hit@1 (+.026 per conversation, p .22; +.016 pooled, p .50).
  - Large and significant on LIMIT R@2 (+.157, p < .001). Almost all of MiniLM's LIMIT drop goes away (.823 → .980), but reranking still doesn't beat no reranking on LIMIT (−.008, p .60).
- **What the speed rule costs:** at k=10, the best the laptop allows on LoCoMo, yuanbao06 is not better than gte_mb@20 (+.003 per conversation, p 1.0). Only yuanbao06 at k=30, at 13 s per question on LoCoMo and 26 s on LIMIT, is better: +.047 hit@1 per conversation (p .02), +.039 pooled (p .06).

**Teacher: superseded by §9**, which uses a revised rule: separate roles, full shortlist, teams, and one threshold shared by both datasets. Under the original rule (highest reward precision with the top-3 reward rule), no single model won:
- **LoCoMo pooled (the stream experiment):** minilm12 is highest (.541) but tied with yuanbao06 (.535, difference CI [−.10, +.11]). minilm12 vs gte_mb is +.081 [−.000, +.163], borderline.
- **LIMIT:** gte_mb is clearly highest (.941; better than yuanbao06 by +.049 [+.001, +.099]; minilm12 .594).

**One model for both roles:** possible only if the teacher is gte_mb. The 0.6B teachers fail the answering speed rule, and minilm12 is .018 below gte_mb on per-conversation hit@1 (more than .01).

## 7. Open items
- **qwen4b (the reference teacher) was not run.** The gap between the chosen teacher and the 4B is unknown. Another Colab run only if you ask for one.

## 8. Surprises
- **Reranking never helps on LIMIT.** The fused list already has R@2 .988 on the tuning queries, and every reranker lowers it. bge_base and mxbai_xs collapse (.49–.75), and the harm grows with depth for every model.
- **Teacher precision and answering quality disagree on LoCoMo.** minilm12 gives the most precise +1 rewards but answers worse than gte_mb. yuanbao06's calibrated precision comes at low recall: at matched recall .30 it drops to .406, while minilm12 stays at .564.
- **Threshold 0 is a poor default for some models.** It gives almost no +1 on LIMIT for bge_base, mxbai_xs and jina_v2 (their scores are mostly negative there), and too many +1 on LoCoMo for gte_mb and the decoders (precision about .24–.33). Calibration matters more than the choice between similar models.
- **fp16 is numerically close for all models (|Δp| ≤ .015) but changes near-tie orders in 3–6 of 12 questions,** so all models ran in fp32 under the order rule.
- **Dynamic int8 destroys the 0.6B decoders' scores** (correlation .51 / .75), while ONNX fp32 is exact but slower.


## 9. Teacher choice (revised rule: separate roles, full shortlist, teams)

**Roles.**
- **Answering:** gte_mb at depth 20, judged on hit@1 and recall (§6).
- **Teacher:** judged only on the training data it gives the SNN: precise rewards, and as many correct ones as possible. No speed limit.

**Setup** (`hybrid_memory/rr_teacher.py`, cached tuning scores only, no new scoring).
- **Judged set per question:** the full shortlist, i.e. the fused top 30 (LoCoMo, pooled memory, the stream's setting) or top 100 (LIMIT), plus the SNN's top 10.
- **Rule, threshold only (no top-3 or rank-20 cut-offs):**
  - +1 for every judged chunk above the threshold;
  - −1 for every SNN-top-10 chunk below it.
- **Candidates:**
  - **single model:** raw score, one threshold;
  - **AND team:** +1 only if every member is above its own calibrated threshold, −1 only if every member is below its own;
  - **MEAN team:** the mean of each member's per-question z-scores (z-scored over the judged set), one threshold.
- **Calibration:** one threshold shared by both datasets, maximising the mean of the LoCoMo and LIMIT F0.5 on the calibration halves (seed 0, the same halves as §2). Everything below is on the reporting halves: LoCoMo 192 questions, LIMIT 100.
- **Bootstrap:** 5,000 resamples of questions within each dataset, the same resamples for every candidate, compared with gte_mb alone.
- Raw results: `results/reranker_choice/teacher_choice.json` and `teacher_zsingle_diagnostic.json`.

| candidate | threshold | mean F0.5 | Δ mean F0.5 vs gte_mb [95% CI] | LoCoMo P | R | correct +1/q | +1/q | −1/q | −1 on gold | LIMIT P | R | correct +1/q | +1/q | −1/q | −1 on gold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **MEAN gte_mb+yuanbao06** | z 2.54 | 0.784 | +0.285 [+0.238, +0.333] | 0.695 | 0.432 | 0.43 | 0.61 | 9.47 | 0.035 | 0.942 | 0.975 | 1.95 | 2.07 | 0.07 | 0.714 |
| MEAN gte_mb+minilm12+yuanbao06 | z 2.55 | 0.769 | +0.270 [+0.218, +0.320] | 0.717 | 0.426 | 0.42 | 0.59 | 9.48 | 0.035 | 0.900 | 0.940 | 1.88 | 2.09 | 0.14 | 0.857 |
| MEAN gte_mb+minilm12 | z 2.51 | 0.738 | +0.239 [+0.186, +0.291] | 0.658 | 0.416 | 0.41 | 0.62 | 9.45 | 0.036 | 0.877 | 0.925 | 1.85 | 2.11 | 0.17 | 0.882 |
| yuanbao06 | 2.59 | 0.521 | +0.025 [-0.034, +0.079] | 0.192 | 0.589 | 0.58 | 3.04 | 8.19 | 0.028 | 0.816 | 0.840 | 1.68 | 2.06 | 0.34 | 0.941 |
| AND gte_mb+yuanbao06 | own (AND) | 0.515 | +0.016 [+0.000, +0.032] | 0.227 | 0.505 | 0.50 | 2.20 | 7.55 | 0.018 | 0.988 | 0.415 | 0.83 | 0.84 | 0.30 | 0.933 |
| gte_mb | 2.18 | 0.499 | +0.000 [+0.000, +0.000] | 0.180 | 0.637 | 0.63 | 3.51 | 8.00 | 0.025 | 0.989 | 0.435 | 0.87 | 0.88 | 1.17 | 0.966 |
| AND gte_mb+minilm12 | own (AND) | 0.473 | -0.027 [-0.070, +0.011] | 0.299 | 0.447 | 0.44 | 1.48 | 7.72 | 0.021 | 0.981 | 0.255 | 0.51 | 0.52 | 1.07 | 0.981 |
| AND gte_mb+minilm12+yuanbao06 | own (AND) | 0.469 | -0.031 [-0.077, +0.011] | 0.311 | 0.395 | 0.39 | 1.26 | 7.39 | 0.018 | 0.980 | 0.245 | 0.49 | 0.50 | 0.29 | 0.931 |
| jina_v2 | -0.19 | 0.356 | -0.141 [-0.215, -0.077] | 0.109 | 0.689 | 0.68 | 6.24 | 7.01 | 0.026 | 0.717 | 0.330 | 0.66 | 0.92 | 1.36 | 0.985 |
| qwen06 | 5.51 | 0.348 | -0.144 [-0.224, -0.052] | 0.126 | 0.695 | 0.69 | 5.46 | 7.29 | 0.024 | 0.516 | 0.705 | 1.41 | 2.73 | 0.61 | 0.967 |
| minilm6 | 3.42 | 0.345 | -0.148 [-0.219, -0.060] | 0.362 | 0.358 | 0.35 | 0.98 | 9.32 | 0.044 | 0.341 | 0.290 | 0.58 | 1.70 | 1.44 | 0.986 |
| minilm12 | 3.27 | 0.296 | -0.197 [-0.263, -0.113] | 0.248 | 0.500 | 0.49 | 1.99 | 8.71 | 0.033 | 0.321 | 0.295 | 0.59 | 1.84 | 1.43 | 0.986 |
| mxbai_xs | -0.70 | 0.241 | -0.255 [-0.311, -0.192] | 0.185 | 0.563 | 0.56 | 3.01 | 8.26 | 0.033 | 0.355 | 0.135 | 0.27 | 0.76 | 1.78 | 0.972 |
| bge_base | -2.30 | 0.192 | -0.303 [-0.357, -0.239] | 0.133 | 0.468 | 0.46 | 3.49 | 8.12 | 0.041 | 0.258 | 0.160 | 0.32 | 1.24 | 1.72 | 0.977 |

Diagnostic, outside the decision rule: single models z-scored per question, with one shared z threshold.

| candidate | z threshold | mean F0.5 | Δ vs gte_mb (raw) [95% CI] | MEAN gte_mb+yuanbao06 minus this [95% CI] | LoCoMo P | R | correct +1/q | LIMIT P | R | correct +1/q |
|---|---|---|---|---|---|---|---|---|---|---|
| z gte_mb | 2.88 | 0.767 | +0.268 [+0.221, +0.318] | +0.017 [-0.012, +0.046] | 0.722 | 0.342 | 0.34 | 0.953 | 0.910 | 1.82 |
| z yuanbao06 | 2.75 | 0.769 | +0.270 [+0.219, +0.320] | +0.015 [-0.016, +0.045] | 0.758 | 0.395 | 0.39 | 0.899 | 0.890 | 1.78 |
| z minilm12 | 2.66 | 0.583 | +0.084 [+0.027, +0.142] | +0.201 [+0.156, +0.245] | 0.591 | 0.358 | 0.35 | 0.625 | 0.725 | 1.45 |
| z qwen06 | 2.73 | 0.627 | +0.128 [+0.068, +0.190] | +0.157 [+0.105, +0.208] | 0.767 | 0.242 | 0.24 | 0.753 | 0.610 | 1.22 |

**Decision by the rule: MEAN gte_mb+yuanbao06.**
- **The scores:** it has the highest mean F0.5 (.784). Against gte_mb alone it gains +.285, 95% CI [+.238, +.333], which excludes zero.
- **Against gte_mb alone, per dataset:**
  - LoCoMo precision +.514 [+.437, +.593];
  - LoCoMo correct +1 per question −.20 [−.29, −.13];
  - LIMIT precision −.047 [−.097, −.005];
  - LIMIT correct +1 per question +1.08 [+.90, +1.25].

**Caveat 1: the gain comes from z-scoring, not from teaming.**
- **Why single models look bad:** with one raw threshold shared by both datasets, a single model can't fit both score scales. gte_mb alone gets precision .180 on LoCoMo but .989 on LIMIT.
- **What z-scoring does:** it makes the threshold relative to each question, which removes that problem.
- **The evidence:** z-scored gte_mb alone reaches mean F0.5 .767, also far above raw gte_mb (+.268). The team beats z-scored gte_mb by only +.017, CI [−.012, +.046], which includes zero.
- **Under the rule's own principle** ("a team wins only if its CI excludes zero, otherwise keep the simpler single model"), with the single model on the same z scale, **z-scored gte_mb alone** would be chosen. It is also the answering model, so one model would serve both roles. This needs your decision.

**Caveat 2: −1 floods on LoCoMo.**
- **What happens:** +1 and −1 share one threshold, set high by F0.5 (z ≈ 2.5–2.9). So almost every SNN-top-10 chunk on LoCoMo gets −1: about 9.5 of 10 per question, for every candidate.
- **The cost:** 3.5–4.2% of those −1s hit evidence, about 0.35–0.40 wrong −1 per question. That is about as many as the correct +1s (0.34–0.43 per question).
- **On LIMIT, −1 is rare** (0.07–0.24 per question) but mostly lands on evidence. The rates are noisy, with only 7–24 events.
- **Implication:** this rule (same threshold for −1) gives the SNN mostly negative updates on LoCoMo. A separate, lower −1 threshold would likely be better training data, but it isn't part of this test.

## 10. Final teacher (your decision): z-scored gte_mb alone, with a raw floor and a capped −1 rule

**Why the team was rejected.** MEAN gte_mb+yuanbao06 won under the rule as written (+.285 over raw gte_mb). But that gain is a scaling confound: z-scoring the single model gives almost all of it. Against z-scored gte_mb alone, the team gains only **+.017, 95% CI [−.012, +.046], which includes 0**. So the simpler single model is kept, and it is also the answering model.

**Upgrade path:** if the stream experiment shows a large gap between the teacher and the oracle reward, try MEAN gte_mb+yuanbao06 as the teacher. Its scores are already cached for the tuning pairs, and yuanbao06 has no speed limit as a teacher.

**Rule** (`hybrid_memory/rr_teacher_final.py`). z = gte_mb's raw score, z-scored over the question's judged set (fused top 30 / top 100 plus the SNN's top 10).
- **+1:** z > **2.88** and raw > **1.90** (the floor).
- **−1:** an SNN-top-10 chunk with z < **1.25**, at most **3** per question, lowest z first, never a chunk that got +1.

**Calibration** (calibration halves, one value shared by both datasets):
- **z threshold:** from §9 (F0.5).
- **Floor:** maximises the mean F0.5 of the +1s given the z threshold.
- **−1 threshold:** the highest z whose −1s hit evidence on at most 1.5% of −1s in each dataset's calibration half.

Reporting halves:

| dataset | floor | precision | recall | correct +1/q | +1/q | −1/q | −1 on evidence (n −1) | correct +1 per −1 |
|---|---|---|---|---|---|---|---|---|
| locomo | without | 0.722 | 0.342 | 0.34 | 0.47 | 3.00 | 0.005 (576) | 0.11 |
| locomo | **with** | 0.730 | 0.342 | 0.34 | 0.46 | 3.00 | 0.005 (576) | 0.11 |
| limit | without | 0.953 | 0.910 | 1.82 | 1.91 | 0.03 | 0.333 (3) | 60.67 |
| limit | **with** | 0.966 | 0.850 | 1.70 | 1.76 | 0.03 | 0.333 (3) | 56.67 |

**The floor's purpose, simulated:** remove every evidence chunk from each reporting question's judged set, z-score again, and count the +1s (all of them wrong).

| dataset | false +1 per question, without floor | with floor | questions with ≥ 1 false +1, without | with |
|---|---|---|---|---|
| LoCoMo | 0.23 | 0.22 | 22.4% | 21.9% |
| LIMIT | 0.38 | 0.07 | 23.0% | 5.0% |

**Reading:**
- **On LIMIT, the floor removes most of the empty-memory +1s** (0.38 → 0.07 per question), at a cost of −.06 recall.
- **On LoCoMo it barely acts.** The best non-evidence turns score high in raw terms too. Many are probably on the same topic, or are unlabelled evidence, so these "false" +1s are partly label noise.
- **On the 31 LoCoMo reporting questions with no evidence in the shortlist,** both versions give 6 +1s.
- **The −1 target is met on LoCoMo:** 0.5% of −1s hit evidence. The cap binds there (3.00 per question).
- **On LIMIT, −1s are almost absent** (3 in 100 questions, 1 on evidence), because the tuned LIMIT SNN fires few non-evidence chunks.
- **On LoCoMo, −1s outnumber correct +1s about 9 to 1** (0.34 correct +1 vs 3 −1 per question). The SNN still gets mostly negative updates. If the stream shows that the −1s dominate learning, lower the cap.

## 11. Teacher error rates: gte_mb rule vs the old MiniLM rule (same fixed judged sets)

Source: `hybrid_memory/rr_teacher_errors.py` → `results/reranker_choice/teacher_errors.json`.
- **Judged sets:** the proposed system, SNN seed 1, no learning; fused top 30 (LoCoMo pooled) or top 100 (LIMIT), plus the SNN's top 10.
- **Wrong +1** = the share of +1 rewards on non-evidence. **Wrong −1** = the share of −1 rewards on evidence.
- **The historic 67% (LoCoMo) and 40% (full LIMIT)** were measured while the SNN learned. This static setup reproduces MiniLM at 65–69% and 36%.

| question set | teacher | +1/q | wrong +1 | correct +1/q | −1/q | wrong −1 |
|---|---|---|---|---|---|---|
| LoCoMo report (1,152; calibrated on neither) | gte_mb cap 3 | 0.44 | 21.0% | 0.35 | 3.00 | 0.5% |
| LoCoMo report (1,152; calibrated on neither) | gte_mb cap 1 | 0.44 | 21.0% | 0.35 | 1.00 | 0.5% |
| LoCoMo report (1,152; calibrated on neither) | MiniLM old rule | 1.86 | 65.1% | 0.65 | 2.19 | 0.6% |
| LoCoMo tuning reporting half (192) | gte_mb cap 3 | 0.46 | 27.0% | 0.34 | 3.00 | 0.5% |
| LoCoMo tuning reporting half (192) | gte_mb cap 1 | 0.46 | 27.0% | 0.34 | 1.00 | 0.0% |
| LoCoMo tuning reporting half (192) | MiniLM old rule | 1.82 | 68.5% | 0.57 | 1.99 | 0.3% |
| LIMIT tuning reporting half (100) | gte_mb cap 3 | 1.76 | 3.4% | 1.70 | 0.03 | 33.3% |
| LIMIT tuning reporting half (100) | gte_mb cap 1 | 1.76 | 3.4% | 1.70 | 0.02 | 50.0% |
| LIMIT tuning reporting half (100) | MiniLM old rule | 2.44 | 35.7% | 1.57 | 0.02 | 0.0% |

**LIMIT report queries are not included.** gte_mb has only their top 20 cached, but the rule judges the top 100, so 40,836 pairs are missing. They were not scored on the CPU; computing this needs a small Colab run, about 6 minutes.

**Reading:**
- **Wrong +1 falls from 65% to 21% on LoCoMo report questions, and from 36% to 3.4% on LIMIT.**
- **The price is fewer correct +1s on LoCoMo:** 0.35 vs 0.65 per question. MiniLM's rule rewards the top 3 whenever they score above 0, so it gets more right by rewarding many more chunks.
- **Wrong −1 stays below 1% on LoCoMo** for both rules. Cap 1 vs cap 3 changes the number of −1s (1 vs 3 per question), not their accuracy.
- **On LIMIT, −1s are nearly absent** (0.02–0.03 per question), so their error rate is noise.
