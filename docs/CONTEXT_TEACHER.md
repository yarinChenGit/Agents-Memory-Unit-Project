# Phase A: does gte_mb recognise more right chunks when it reads them with context?

*23 December 2026. LoCoMo tuning questions only (conversations 0-2, 383 questions, pooled memory). No stream runs.*

## Answer

**No gain was found on the explored chunks (ranks 21-100).** There are 69 right chunks there. The teacher recognises 6 of them reading the chunk alone (A0), 8 with the session date (A1), 3 with the previous turn (A2) and 4 with both (A3). None of these differences in recall is significant.

- **The previous turn does harm.** With it, the teacher gives many more wrong +1 rewards on explored chunks: 5 (A0) against 35 (A2) and 60 (A3).
- **The date alone (A1) is the only format that is not worse on recall or on ordinary precision**, but its gain is not established either.
- **The test is small.** With 69 right chunks, the interval for A1 runs from -0.08 to +0.09: a modest gain or loss cannot be ruled out.

## Setup

| format | what the teacher reads |
|---|---|
| A0 | `speaker: turn` (cached scores) |
| A1 | `[session date] speaker: turn` |
| A2 | `[Before] previous turn (first 60 words) \| speaker: turn` |
| A3 | date and previous turn |

- **Ordinary set:** the usual shortlist (fused top 30 + SNN top 10); 408 right chunks.
- **Explored set:** ranks 21-100 of BM25, dense and the SNN, minus the ordinary set; 69 right chunks. The other 42 of the 519 right chunks are in neither set.
- **Reward rule:** +1 if the z-score (against the ordinary set) is above t and the raw score is above a floor. Both are chosen per format on the ordinary set, by F0.5.
- **"Cross" results:** each half of the questions is scored with the thresholds chosen on the other half, so every question counts once.

## Table 1. Recognition (cross, 383 questions)

| format | explored: right found | explored recall | explored +1 (wrong) | explored precision | ordinary precision | ordinary recall |
|---|---|---|---|---|---|---|
| A0 | 6 / 69 | .087 | 11 (5) | .545 | .689 | .353 |
| A1 date | 8 / 69 | .116 | 20 (12) | .400 | .710 | .414 |
| A2 previous turn | 3 / 69 | .043 | 38 (35) | .079 | .636 | .338 |
| A3 both | 4 / 69 | .058 | 64 (60) | .062 | .579 | .431 |

For reference, the current teacher rule (`teacher_final.json`, A0) finds 5 / 69 with 7 explored +1, and has ordinary precision .760 and recall .333. This includes the questions it was calibrated on.

LoCoMo has unlabelled relevant turns, so some "wrong" +1 may be right. Compare formats with each other, not with 1.0.

## Table 2. Difference from A0, thresholds recalibrated in every resample

5,000 resamples of questions within each half; the same draw for all formats. ✓ = the 95% interval excludes 0 and p < .05.

| measure | A1 - A0 | A2 - A0 | A3 - A0 |
|---|---|---|---|
| **explored recall** (main) | +.029 [-.082, +.086], p 1.0 | -.043 [-.121, +.061], p .65 | -.029 [-.114, +.070], p .86 |
| explored precision | -.145 [-.604, +.333], p .60 | **-.467 [-.906, -.063], p .021 ✓ worse** | **-.483 [-.927, -.078], p .013 ✓ worse** |
| ordinary precision | +.021 [-.071, +.129], p .60 | -.053 [-.169, +.045], p .26 | -.110 [-.212, +.032], p .13 |
| ordinary recall | +.061 [-.086, +.088], p .94 | -.015 [-.127, +.073], p .51 | +.078 [-.070, +.132], p .42 |

The two ✓ are not corrected for the 12 comparisons in this table and would not survive a strict (Bonferroni) correction.

## Table 3. The same differences with thresholds kept fixed

| measure | A1 - A0 | A2 - A0 | A3 - A0 |
|---|---|---|---|
| explored recall | [-.027, +.090] | [-.135, +.035] | [-.125, +.058] |
| ordinary precision | [-.015, +.057] | [-.115, +.012] | [-.165, -.053] |
| ordinary recall | [+.033, +.090] | [-.051, +.022] | [+.038, +.119] |

With fixed thresholds, A1 and A3 seem to raise ordinary recall (sign-flip p < .001 for both) and A3 to lower ordinary precision. **None of these three holds once the thresholds are recalibrated**: they depend on where the thresholds happened to land. For example, the 95% range of A0's own t is 2.24 to 3.02.

## Table 4. Rank of the 69 explored right chunks (no thresholds, descriptive)

Rank among all chunks judged for the question, about 194 on average.

| format | median rank | mean rank | in top 5 | in top 10 | in top 20 | better / worse than A0 |
|---|---|---|---|---|---|---|
| A0 | 17 | 34.6 | 18 | 28 | 35 | - |
| A1 | 17 | 33.3 | 17 | 26 | 37 | 26 / 29 |
| A2 | 16 | 28.8 | 17 | 23 | 37 | 27 / 35 |
| A3 | 18 | 27.9 | 20 | 22 | 37 | 28 / 37 |

Context lowers the mean rank (fewer very bad ranks) but not the median, and it puts fewer right chunks in the top 10. So the result is not only a matter of thresholds.

## Table 5. Explored right chunks recognised, by type (cross)

| type | n | A0 | A1 | A2 | A3 |
|---|---|---|---|---|---|
| different words | 38 | 2 | 2 | 0 | 0 |
| context in the neighbouring turn | 12 | 2 | 3 | 2 | 2 |
| detail inside a long turn | 6 | 1 | 2 | 0 | 0 |
| other | 5 | 0 | 0 | 0 | 0 |
| date | 4 | 1 | 1 | 0 | 1 |
| short reply | 3 | 0 | 0 | 1 | 1 |
| decoy | 1 | 0 | 0 | 0 | 0 |

The counts are too small to compare types. For 7 of the 12 "neighbouring turn" chunks, only the *next* turn shares words with the question, and no format shows it.

## Limits

- Tuning questions only, one SNN seed. Nothing here is a held-out result.
- 69 right chunks: only a large effect could have been detected.
- The recalibrated intervals are wide, and some are not centred on the point estimate, because the thresholds jump between resamples.
- No success criterion for Phase A was found written in the project, so none is claimed.
- The recalibrating bootstrap was added after the review and written once the scores existed. The reward rule and the sets were fixed before.

## Checks

- **Colab run (as reported by the user):** largest difference from the cached A0 scores 8.37e-06 over 500 pairs; 0 truncated; bundle v2. `report.json` is not in `colab_ctx/out/`, so these were not re-read from a file.
- **Merge:** 74,232 pairs per format; question and chunk IDs match the export; all scores finite.
- **Same text, same score:** for the 3,951 pairs whose chunk opens a session, A2 equals A0 within 2.3e-05 and A3 equals A1 within 1.1e-05.
- **Bootstrap code:** its fast calibration and counts equal those of `context_teacher.py` on the full data, for all formats and both halves. A0 equals the analysis saved before the run.

## Files

- `hybrid_memory/context_boot.py` (new): `python -m hybrid_memory.context_boot`, about a minute.
- `results/context_teacher/scores.npz`: merged scores.
- `results/context_teacher/final/analysis.json`: point estimates, types, fixed-threshold intervals.
- `results/context_teacher/final/bootstrap_recalibrated.json`: Tables 2 and 4.
- `results/context_teacher/analysis.json`: A0 only, from before the run; unchanged.
