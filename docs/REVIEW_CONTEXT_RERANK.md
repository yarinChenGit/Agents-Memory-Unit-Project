*Report of an independent reviewer agent, 24 December 2026, saved word for word by the manager.*

# Independent review: context reranking, frozen check, timing

## 1. Verdicts

| claim | verdict |
|---|---|
| 1. Tuning gains of A0+A3 | **Confirmed.** Tuning questions only; not proof for new questions |
| 2. W1, W2, R3 and the bonus dropped | **Confirmed.** That the rules came first is plausible, but not provable |
| 3. Held-out check frozen and not run | **Confirmed with a caveat.** The code does not enforce the speed rule, and the freeze misses some inputs |
| 4. 5.35 s on average, so condition 4 fails | **Confirmed with a strong caveat.** It fails the written rule, but this does not show that A0+A3 normally needs more than 5 s |

**In short:** the ranking numbers are right. By your rule the held-out questions stay unused. The weak point is the timing: the laptop ran much slower than in the test that chose gte_mb.

## 2. Findings, most serious first

**1. The 5 s verdict depends on the state of the laptop.** (`results/context_rerank/speed.json`)

Shown:
- The first 2 questions took 3.65 and 3.31 s. The other 10 averaged 5.72 s.
- Text length does not explain this. Time per 1,000 tokens (padding included) rose from 0.88 to 1.43 s, or 1.6 times.
- At the speed of the old test, the same 12 questions would take about **3.8 s**. This is a calculation, not a measurement.
- With 12 questions, the 95% interval for the average is **4.6 to 6.1 s**, which includes 5 s. It covers only this one session, not other laptop states.

Guessed:
- Heat or a power limit is a likely cause. The previous heavy job ended at 01:01:06 and the timing finished at 01:03:39. No temperature or processor speed was recorded, and I found no matching Windows event.
- The script checks the charger and other Python programs. It does not check the power mode or other programs. The mode is "Best performance" now; I cannot prove it was then.

**2. The old and new timings are not like for like.** (`hybrid_memory/rr_speed.py:48-51`)
- The old test sorted 100 pairs by length and scored them in one call. Real use scores 20 per question, which wastes more padding.
- A0 rose from 1.13 to 1.90 s, 1.68 times. About 1.19 of that is padding and 1.41 is a slower laptop.
- So 1.13 s is too low for real use even on a fast laptop: about **1.35 s**.
- The LIMIT figure of 3.45 s becomes about **3.6 s** with real batches (estimate from 40 questions). If LIMIT slowed as much as this run, it would take about **5.1 to 5.7 s**. So **gte_mb alone might also miss the 5 s limit on LIMIT**. This was not measured.
- gte_mb's first timing, on battery, was also slow (13.2 against 17.7 pairs/s). It was repeated on the charger, and the better figure was used. A0+A3 has had one run.

**3. The held-out code does not enforce the speed rule.** (`hybrid_memory/heldout_check.py:105, 110`)
- Condition 4 is only the fixed text "measured before the run". `decide` never reads `speed.json`.
- If scores were placed in the folder, it would run although condition 4 failed. Only people following `docs/PLAN_HELDOUT.md:36` prevent that.

**4. The freeze is incomplete.** (`heldout_check.py:26`)
- All 8 stored hashes match. Not covered: the cached A0 scores (`work/rr_cache_gte_mb.npz`), the questions with their right answers, `rr_choice.py` (p-values), `link_test.py`, and the scoring scripts inside the bundle.
- `PLAN_HELDOUT.md:58` says "the code" is hashed, which is too strong.
- `FROZEN.json` can be rewritten, and nothing is in git. It protects against accidents, not against deliberate changes.

**5. The order "rule first, result second" cannot be fully proven.**
- Supporting it: the W analysis code was last saved at 00:07, before the first W scores (00:08) and the decision (00:14). The bonus code was saved at 00:37, before its scores (00:38).
- Not provable: `PLAN_CONTEXT_RERANK.md` was last saved after both results, because results were added to it.
- Conditions 3 and 4 were changed by 00:55, before the timing at 01:03. Saved older copies show that only these rules, their notes and the matching code changed. The held-out pairs are identical.
- The condition 4 change did not affect the outcome: the slowest question, 6.73 s, would fail too.

**6. A0+A3 was picked as the best of several options, on the same questions.**
- It was the best of 6 at first. Three more mixes and the bonus came later, and none beat it on hit@1.
- My check of picking among the first 6 gives about +.055 on questions left out of the pick, against +.060. So the visible selection effect is small. Choices never written down cannot be checked.

**7. Outdated or missing statements.**
- `docs/handbook/02_RESULTS.md:378` says the speed is not measured yet. Lines 359 and 391 do not mention that the timing now blocks the held-out check.
- `docs/PLAN_CONTEXT_RERANK.md:3` and `:103` say the W1/W2/R3 Colab run was not done. It was.
- `docs/PLAN_CONTEXT_RERANK.md:57` expected "about 3" s for A0+A3. The gap to 5.35 s is not explained anywhere.
- `docs/STATUS.md:12` gives 5.35 s without the interval or the slowdown.

**No leak found.**
- All saved context scores belong to conversations 0-2.
- I rebuilt all 4,540 held-out A3 texts from the source file. They are identical, and use only the previous turn of the same session.
- Right answers are not used to build the lists or texts. They are used to choose the bonus strength, on tuning questions, as planned.

## 3. Recomputed numbers (own code)

| | claimed | mine |
|---|---|---|
| hit@1, A0 to A0+A3 | .556 to .616 | .5561 to .6162 |
| gain | +.060 [+.034, +.089] | +.060 [+.034, +.089]; 26 fixed, 3 broken |
| recall@5 | .731 to .761 | .7307 to .7607, p .001 |
| recall@10 | .784 to .786 | .7839 to .7856, p .75 (no real difference) |
| W1 / W2 / R3 against A0+A3, hit@1 | -.010 / -.010 / -.034 | the same; none has an interval above 0 |
| bonus, hit@1 | -.005, p .68 | -.005 [-.016, +.013], p .69 |
| bonus, recall@5 | +.017, p .053 | +.017 [+.002, +.038], p .053 |
| bonus strengths chosen | 0.4 and 0.1 | 0.4 and 0.1 |
| held-out pairs | 33,712 | 33,712, exactly the needed set, conversations 3-9 only |
| lists against the benchmark's top 10 | 9,210 rows equal | 9,210 equal |
| timing: average / median / slowest | 5.35 / 5.85 / 6.73 s | the same; 8 of 12 over 5 s |

- **Bundle:** the zip equals the folder. Conditions 1-3 in the code match the written rule. `colab_heldout/out/` is empty and `results/heldout/` does not exist.
- **The model really ran:** the counter shows 520 rows, which is 480 plus 40 warm-up. Scores differ from the saved ones by less than 0.00001.
- **The timed part is fair:** it includes building the text, tokenising twice and scoring, but not the three searches. Scoring A0 and A3 in one call would not reduce the padded tokens (4,039 against 3,994).
- **The sample is typical:** all 383 questions have about 2% more padded tokens than these 12.

## 4. What I could not check
- Why the laptop slowed down, and how fast it runs in normal use. I did not rerun the timing.
- Whether the plan texts existed before the results. OneDrive version history might show this.
- Whether options were tried and not recorded.
- The Colab runs themselves; I saw only their saved files.
- Whether A0+A3 helps on held-out questions. I did not compute or look at this.

## For your decision
As written, the rule says stop, and one result over the limit is enough for that. A repeat timing would be a **new decision by you**, because the first result is already known. If you want one, fix these points beforehand: laptop state (rested or warm), power mode, number of questions, and that the new result counts whatever it is. Timing gte_mb alone on LIMIT in the same way would show whether today's system meets the same limit.

My scripts are in `C:\Users\YarinChen2\AppData\Local\Temp\claude\s\253206812332\scratchpad\review_context`. I changed no project files.
