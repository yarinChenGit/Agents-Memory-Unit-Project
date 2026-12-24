*Report of an independent reviewer agent, 24 December 2026, saved word for word by the manager.*

# Review of the held-out check of A0+A3 (24 December 2026)

## Verdict
**The result holds.** My own code gives the same values, gains and better/worse counts. All four conditions pass in both settings. Condition 4 passes only because of the approved retest (finding 1). I found no leak and no error in the scoring.

## Findings, most serious first

**No critical finding.**

**1. Medium: the speed condition failed first, and passed only on a retest.**
- PLAN_HELDOUT says: "If condition 4 fails in the timing test, the held-out questions are not used at all." It does not mention a retest.
- The first timing was 5.35 s (fail). The one retest was 4.00 s (pass). The user approved it, with its conditions written down first and before any held-out score. This is a disclosed change to the rule, so always report both timings.
- The pass is not wide. Only 12 questions were timed, and 2 of them took over 5 s. My 95% interval over questions is 3.51 to 4.55 s.
- The timing covers reranking only, not the three searches.
- The 12 questions are tuning questions. Their texts are about as long as the report texts (about 2,270-2,310 words per question, against 2,170-2,210), so they are a fair sample in length.

**2. Medium: the gain comes from the reranking, not from the SNN.**
- A0 and A0+A3 rerank the same 20 chunks, and the SNN is in both. This check has no arm without the SNN, so it gives the SNN no credit and takes none away.

**3. Low: the freeze does not cover everything.**
- `FROZEN.json` leaves out the cached A0 scores, `work/questions.json`, `work/chunks.json`, `rr_choice.py` (the p-value) and `bench_data.py` (the gold). `decide` does not check the speed result.
- I found no sign of harm. The A0 file is dated 15 December. With it I get the saved benchmark top 10 for all 6,912 report rows (2 settings x 3 seeds x 1,152).
- The rule, code and results are not in git. The order of events therefore rests on file times, which can be changed.

**4. Low: the two settings are not two independent proofs.**
- They use the same 1,152 questions, and 20,192 pairs are shared. Holm is still valid.

**5. Low: p = 5e-5 is the smallest value this test can give** (1 / 20,001). Write "p < .001".
- Questions in one conversation are related, and there are only 7 conversations. A stricter test that flips whole conversations gives p = .016 in both settings. That is the smallest value possible with 7. hit@1 rises in all 7 conversations, least in conversation 8 (+.013 per conversation, +.024 pooled).

**6. Low: condition 3 was loosened before scoring, but it did not matter.**
- Recall@5 and recall@10 both rose, so the old, stricter wording passes too.

## Numbers: mine / claimed

A0, A0+A3, the gains and the better/worse counts agree in every digit saved. Differences are only in the random parts.

| per conversation | A0 | A0+A3 | gain | my 95% interval / claimed | p, mine / claimed | better / worse |
|---|---|---|---|---|---|---|
| hit@1 | .5613 | .6039 | +.0425 | [.0269, .0579] / [.0278, .0576] | .00005 / .00005 | 74 / 22 |
| recall@5 | .7099 | .7325 | +.0226 | [.0140, .0317] / [.0138, .0315] | .00005 / .00005 | 73 / 20 |
| recall@10 | .7563 | .7670 | +.0108 | [.0059, .0162] / [.0061, .0161] | .00005 / .00005 | 32 / 7 |

| pooled | A0 | A0+A3 | gain | my 95% interval / claimed | p, mine / claimed | better / worse |
|---|---|---|---|---|---|---|
| hit@1 | .5535 | .5966 | +.0431 | [.0286, .0587] / [.0278, .0582] | .00005 / .00005 | 71 / 17 |
| recall@5 | .6955 | .7118 | +.0163 | [.0091, .0244] / [.0087, .0242] | .00010 / .00005 | 55 / 19 |
| recall@10 | .7367 | .7430 | +.0063 | [.0018, .0111] / [.0017, .0112] | .0077 / .0080 | 19 / 7 |

- Interval ends differ by at most .0009. I used 5,000 resamples and 20,000 sign flips, with another random seed.
- Holm p for hit@1: .0001 in both settings, as claimed.
- Intervals that resample whole conversations, hit@1: [.029, .052] and [.034, .051]. They match the saved ones to within .0004.

| condition | per conversation | pooled |
|---|---|---|
| 1. hit@1 interval above 0 | pass | pass |
| 2. Holm p < .05 | pass | pass |
| 3. recall@5 and recall@10 at most .01 below A0 | pass (both higher) | pass (both higher) |
| 4. at most 5 s on average | pass on the retest, 4.00 s (first timing 5.35 s) | same measurement |

## Fixed and broken questions (hit@1, out of 1,152)

| | per conversation | pooled |
|---|---|---|
| fixed in all 3 seeds | **63** | **61** |
| fixed in only 1 or 2 seeds | 11 (8 + 3) | 10 (4 + 6) |
| total "better" | 74 | 71 |
| broken in all 3 seeds | **16** | **16** |
| broken in only 1 or 2 seeds | 6 (4 + 2) | 1 (0 + 1) |
| total "worse" | 22 | 17 |
| no change in any seed | 1,056 | 1,064 |

- "Better" and "worse" count a question if the mean over the 3 seeds changes, so one seed is enough. No question is fixed in one seed and broken in another.
- For a plain statement, use the first and fourth rows: **63 fixed and 16 broken per conversation, 61 and 16 pooled.**
- In a single seed: 67-69 fixed and 18-20 broken per conversation; 63-68 and 16-17 pooled.

## Other checks
- **Texts:** I rebuilt all 4,540 A3 texts from the raw files; 0 differ. The previous turn is always the one just before, in the same session. 226 texts have none because they start a session. 157 were cut at 60 words. No later turn and no gold label is in them. All 1,432 question texts match.
- **Coverage:** all 1,152 report questions, 33,712 different pairs (27,821 per conversation, 26,083 pooled). The scored pairs are exactly the pairs used. No tuning question is in the result. Per-conversation lists hold only chunks of their own conversation.
- **Hashes:** all 8 frozen files match. `texts.json`, `pairs.npz` and `check.json` match the manifest. The scores hash is cb419d62..., as claimed. The hashes in the speed file match too.
- **Zip:** all 7 files equal the folder, and its 3 code files equal the project code.
- **Order by file times:** rule 00:55, freeze 00:56, first timing 01:03, retest 03:03, scores 09:51:44, decision 09:51:48.
- **Colab:** the report says the 500-pair check differed by at most 7e-6, with nothing cut.
- **Earlier use:** in the `.npz` files under `results/` and `colab_*/`, I found no earlier context score (A1, A2, A3, W1, W2, R3) for a report question.

## What may be claimed
- On 1,152 LoCoMo questions not used to choose it, A0+A3 beats A0 by about 4 points on hit@1, in both settings. Recall@5 and recall@10 also rise, by less.
- By the rule, A0+A3 replaces A0 for LoCoMo-type memories.
- The gain is smaller than on the tuning questions (+.060, pooled, seed 1), as expected after choosing the best of several options.

## What may not be claimed
- Nothing about LIMIT or other data: only LoCoMo, 7 conversations.
- Not "within 5 s" in general. Say: "4.00 s on average on a rested laptop, 5.35 s right after heavy work, reranking only".
- Not that the SNN causes the gain.
- Not that these questions were never seen. They were used before to report A0 and older systems. Only the context scores are new.
- Not better final answers. This measures finding the right chunk; no answers were generated.
- These questions are now used up for this idea.

## What I could not check
- I did not run the model, so I did not recompute any A3 score. I rely on the hashes and on the Colab report.
- I cannot see the Colab session itself, or prove that `decide` ran only once. The code refuses to overwrite a result, and one result file exists.
- I did not rebuild the BM25, dense and SNN lists. I only checked that they lead to the saved benchmark top 10.
- I did not repeat the laptop timing.

My scripts are `nums.py`, `texts.py` and `len.py` in `C:\Users\YarinChen2\AppData\Local\Temp\claude\s\253206812332\scratchpad\review_heldout`. `nums.py` and `texts.py` import no project code. `len.py` (text lengths and the speed interval only) uses the project's text builder, after `texts.py` had matched all A3 texts. I changed no project file.
