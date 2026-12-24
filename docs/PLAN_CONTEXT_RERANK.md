# Plan: rerank the top 20 with context, and SNN chunk links

*Written 23 December 2026, before any new score exists. **Approved by the user the same day:** the decision rule, the session date in every new format, and keeping W2. The link test has been run (section 6). The Colab bundle is ready but not run (section 7). The MemReranker plan is on hold until this is decided.*

LoCoMo tuning questions (conversations 0-2, 383 questions, pooled memory). Reranker: gte_mb, fp32, the same revision as the cache. "A" is a chunk of the merged top 20.

## 1. What is already known (cached scores, 23 December)

| score used to rank the top 20 | hit@1 | R@5 |
|---|---|---|
| A0: A alone (today's system) | .556 | .731 |
| **A0+A3**: A alone, plus A with date and previous turn | **.616** | **.761** |

"+" = mean of the two z-scores over the question's 20 chunks, equal weights, nothing tuned. A0+A3 costs no new scoring here, so **it is the one to beat**, not only A0.

## 2. Decision rule for context (fixed now)

Candidates: A0+W1, A0+W2, A0+R3 (section 3). Always the equal-weight mean of z-scores; no weight is tuned. Single formats without A0 are reported but cannot win.

A candidate is accepted for the held-out check only if it meets **all five**:

| | condition |
|---|---|
| 1 | hit@1 above **A0**: 95% interval above 0, and sign-flip p < .05 after Holm correction over the 3 candidates |
| 2 | hit@1 above **A0+A3**: 95% interval above 0 |
| 3 | R@5 not below A0+A3 (point estimate), and the 95% interval against A0 above 0 |
| 4 | at most 5 s per question on the laptop for both scorings together, measured |
| 5 | hit@1 not below A0 in any of the three conversations |

- Several pass: highest hit@1 (tie: the cheaper one).
- **None passes: the new contexts are dropped, and A0+A3 is the candidate for the held-out check**, if it meets condition 4.
- **Held-out check, once, only after approval:** conversations 3-9, 1,152 questions. Accepted if hit@1 against A0 has a 95% interval above 0 and p < .05, and R@5 is not lower. 23,040 pairs per added format.
- Intervals: 5,000 resamples by question. The 383 questions were already used to find A0+A3, so only the held-out check counts as evidence.
- Condition 2 is strict: a gain below about +.03 over A0+A3 will probably not be detected.

## 3. Context formats

| format | text | pairs | mean / max tokens | tokens |
|---|---|---|---|---|
| W1 | 1 turn before, A, 1 after | 7,660 | 134 / 264 | 1.03M |
| W2 | 2 before, A, 2 after | 7,660 | 211 / 432 | 1.61M |
| R3 | A, plus the 3 chunks most related by SNN features | 7,660 | 193 / 370 | 1.48M |
| **total** | | **22,980** | | **4.1M** |

- Turns come from the same session only. A is marked, so the model knows which turn is judged: `[Before] ... | speaker: turn | [After] ...`, and `[Related] ...` for R3.
- **Every format starts with the session date of A, as in A3** (approved), so W1 and A3 differ only in the turns shown. The date adds about 12 tokens to the lengths above (measured in the export: W1 145 / 274, W2 215 / 434, R3 198 / 376; 4.3M in total).
- Related chunks in R3 carry no date of their own.
- No pair passes 512 tokens, so nothing is cut (to be checked again in the export).
- "Related" = the 3 chunks that fire first when A itself is the cue in the tuned SNN (seed 1). Already computed: 90% are from the same conversation as A, but only 13% are within 2 turns of it.

**Colab time (T4), estimate, not measured for these texts:** 5-15 min of scoring for 22,980 pairs, about 30 min with setup, the 500-pair check and a pilot. Basis: 87 pairs/s measured earlier on a mix of LoCoMo and LIMIT pairs. The pilot replaces this number.

**Laptop speed is a real risk.** From the measured 18 pairs/s on short LoCoMo chunks, scaled by length and with the date added (estimates):

| | A0 | A0+A3 | A0+W1 | A0+W2 | A0+R3 |
|---|---|---|---|---|---|
| seconds per question | 1.1 (measured) | about 3 | about 4 | **about 5.5** | **about 5** |

W2 will probably fail condition 4, and R3 is on the edge.

## 4. SNN chunk-to-chunk links (separate experiment)

When A fires, the chunks linked to it get extra current, once: `I'_c = I_c + g * max over fired A of (link(A, c) * I_A)`, with I normalised to a maximum of 1. Only the first 20 chunks to fire send current. No stored synapse changes.

- **Links:** T = the turns 1 before and 1 after, same session; F = the 3 related chunks of section 3. Tested separately.
- **g:** 0.1, 0.2, 0.4. Chosen on one half of the questions, judged on the other, both ways (the Phase A halves).
- **What it can reach:** 60 questions have no right chunk in the top 20. In 27 of them a right chunk is 1 turn away from a top-20 chunk; in 18 it is an F link. Starting from the top 5 only: 18 and 3. These are upper limits, since linked wrong chunks rise too.

**Rule, step a (free, no scores needed):** the merged list's recall@20 gains, 95% interval above 0, and the number of questions with a right chunk in the top 20 does not fall. If neither T nor F passes, the links are dropped with no Colab run.

**Rule, step b:** hit@1 after reranking is not lower than without links, and R@5 is higher with a 95% interval above 0. This needs A0 scores for chunks that newly enter the top 20: at most 5,611 pairs for T (13,486 of 19,097 are cached), about 1-3 min on a T4. F is counted after step a.

Earlier evidence: in the TPAM phase, links between neighbouring turns gave R@5 +.011 per conversation; for pooled memory the tuned link strength was 0.

## 5. Order

1. Links, step a: laptop, free, a few minutes.
2. One Colab run for W1, W2, R3, plus the link pairs if step a passes.
3. Measure the laptop speed. Its pairs count against the live budget unless agreed otherwise (121 of 300 used).
4. Tables, decision, stop. The held-out check is a separate approval.

## 6. Result of the link test, step a (23 December, free, tuning questions)

Merged top 20 against today's system: recall@20 0.793, a right chunk in 323 of 383 questions, 60 missing. g chosen on one half and judged on the other; the interval repeats that choice in each of 5,000 resamples.

| boost | recall@20 | gain | p | missing questions fixed (of 60) | questions lost | right chunks in / pushed out |
|---|---|---|---|---|---|---|
| SNN, neighbour links (T) | 0.793 | -0.001 [-0.013, +0.010] | 1.0 | 2 | 1 | 3 / 4 |
| SNN, related links (F) | 0.788 | -0.005 [-0.021, +0.003] | .43 | 0 | 3 | 2 / 3 |
| **Control: neighbour bonus on the merged list** | **0.811** | **+0.018 [+0.001, +0.041]** | .064 | **10** | 3 | 15 / 8 |
| Control: related bonus on the merged list | 0.789 | -0.004 [-0.021, +0.017] | .67 | 6 | 6 | 9 / 11 |
| Control: neighbour bonus on BM25 + dense, no SNN at all | 0.794 | +0.001 [-0.035, +0.024] | .95 | 13 | 11 | 19 / 26 |
| BM25 + dense, no bonus, no SNN | 0.750 | -0.044 | < .001 | 4 | 19 | 6 / 28 |

- **Neither SNN link type passes step a. By the rule, both are dropped with no Colab run.**
- The bonus works better outside the SNN: SNN neighbour links minus the merged-list control is -0.018 [-0.042, -0.002]. The SNN list has half weight in the merge, so a boosted chunk rarely reaches the top 20.
- The merged-list control meets the letter of step a (interval above 0, no net loss of questions), but not the project's ✓ rule, because p is .064. It is promising, not proven, and was not one of the approved candidates.
- With one fixed g for all questions, its gain is +0.014 to +0.026 for g from 0.05 to 0.6 and negative from 0.8 (a sensitivity check that decides nothing).
- The SNN as a *search list* still matters here: without it recall@20 falls by 0.044. But the SNN was tuned on these same questions, so that number favours it. BM25 + dense with the neighbour bonus reaches the same recall as today's system.

Source: `results/links/link_test.json` (`python -m hybrid_memory.link_test`).

## 7. Colab run for W1, W2, R3 (prepared, NOT run)

Upload `colab_ctx_rerank/colab_ctx_rerank.zip`. Runtime: T4 GPU.

**Cell 1: install** (then Runtime > Restart session, and go on with cell 2)
```
!pip install -q transformers==4.57.6 huggingface-hub==0.36.2 tokenizers==0.22.2
```
**Cell 2: Drive and bundle**
```
from google.colab import drive, files
drive.mount('/content/drive')
files.upload()                      # choose colab_ctx_rerank.zip
!unzip -oq colab_ctx_rerank.zip -d /content
OUT = '/content/drive/MyDrive/ctx_rerank_w1w2r3'
```
**Cell 3: pilot** (stop and report the PILOT SUMMARY)
```
!python /content/colab_ctx_rerank/colab_ctx_rerank.py pilot $OUT
```
**Cell 4: full run** (after an interruption: repeat cells 1-2, then this one; finished parts are kept)
```
!python /content/colab_ctx_rerank/colab_ctx_rerank.py run $OUT
```
It ends with `ALL DONE`. Download `scores_W1.npz`, `scores_W2.npz`, `scores_R3.npz` and `report.json` into `colab_ctx_rerank/out/`, then on the laptop: `python -m hybrid_memory.context_rerank merge`.

Checked without a model: 7,660 pairs per format, all from the 383 tuning questions; W1 equals a separate rebuild from `locomo10.json` for all 1,789 chunks; an interrupted run resumed and scored only the missing pairs; changed texts, a used folder and scores from old texts were refused. Not testable here: the GPU and real speed.

## 8. Result for W1, W2, R3, and the bonus test (rule fixed 24 December, before any new score)

**Result:** none of A0+W1, A0+W2, A0+R3 meets condition 2 (hit@1 above A0+A3). All three are dropped; A0+A3 stays. Tables: handbook 02 §13, `results/context_rerank/decision.json`.

**Bonus test (approved).** Does the neighbour bonus on the merged list help when A0+A3 ranks the top 20? 383 tuning questions, pooled, SNN seed 1.
- The bonus is the one of section 6: `x'_c = x_c + g * max over the first 20 merged chunks A of (neighbour(A, c) * x_A)`, x = merged score divided by its maximum. It changes which 20 chunks are reranked. A0+A3 = mean of z-scores over those 20.
- g from 0.1, 0.2, 0.4, chosen by recall@20 on one half and judged on the other (Phase A halves; tie: smaller g). The interval repeats this choice in each of 5,000 resamples; p is the sign-flip p at the chosen g.

The bonus is kept only if **all four** hold against A0+A3 without it:
1. recall@5 higher: 95% interval above 0 and p < .05;
2. hit@1 not lower;
3. hit@1 not below A0 (today's list) in any of the three conversations;
4. at most 5 s per question on the laptop in total, measured.

If one of 1-3 fails, A0+A3 without the bonus is the final winner. If the bonus is kept, the g for later use is the one with the best recall@20 on all tuning questions of that setting (tie: smaller g).

**Result of the bonus test (24 December): the bonus fails conditions 1 and 2 and is dropped.** Final winner: A0+A3 without the bonus.

| | A0 | A0+A3 | A0+A3 + bonus | bonus gain |
|---|---|---|---|---|
| hit@1 | 0.556 | 0.616 | 0.611 | -0.005 [-0.016, +0.013], p .68 |
| recall@5 | 0.731 | 0.761 | 0.778 | +0.017 [+0.001, +0.037], p .053 |
| recall@10 | 0.784 | 0.786 | 0.799 | +0.014 [-0.002, +0.038], p .15 |

Condition 1 fails because p is not below .05 (the interval is above 0). Condition 3 holds; condition 4 was not needed. Chosen g: 0.4 and 0.1. Source: `results/bonus/decision.json` (`hybrid_memory/bonus_test.py`).
