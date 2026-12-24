*Report of a third independent reviewer agent, 24 December 2026, saved word for word by the manager.*

**Review of the long-learning experiment (24 December 2026)**

**Verdict:** the main result stands. By the rule, longer learning did not help. My own code gives the same numbers. I found no error that changes the decision. I found one small overlap between test and learning questions, one probably wrong explanation, and some sentences that are too strong.

## Verdict per claim

| claim | verdict |
|---|---|
| Longer learning does not help, by the rule | **Confirmed** |
| Main table and ticks | **Confirmed.** All 120 table differences match. Two ticks are borderline (finding 5) |
| The oracle does not gain from more passes; its SNN list falls .659 → .532 | **Confirmed.** "Brings nothing" is too strong |
| Cap 16 harms the SNN list on conversation 9 | **Confirmed**, also directly against cap 4 |
| 1,794 pairs used, count 1,915 | **Confirmed** in three places |
| Test questions are never learned from | **True by question number, but two H_q questions have an exact copy in the stream** |
| The rule was written before the runs | **Cannot be proven** |
| The noise claim | **Fair**, but the reason given for the first failed check is probably wrong |
| The budget exception is for this experiment only | **True today, by convention only.** It is still open |

## Findings, most serious first

**1. Medium. Two "new" test questions are not new** (`docs/LONG_STREAM.md:88`)
- H_q questions 1095 and 1132 have exact copies in the stream (1127 and 1107): same text, same right chunks. The system learned from those copies in every pass.
- The split goes by question number (`stream_eval.py`, class `World`), so the pilot, the confirmation and the exploration have the same overlap.
- Without these two, the decision is the same:
  - pass 5 − pass 1: +0.0005 [−0.007, +0.008]
  - pass 5 − no learning: +0.0083 [−0.007, +0.027]
- The document should say this. The small minus sign of −0.0029 means nothing.

**2. Medium. The rule's date cannot be proven** (`LONG_STREAM.md:5`)
- The document and the code were never committed to git. The document was last saved at 01:46, after the runs. `stream_long.py` was last saved at 01:08:38, after three passes had been seen and about 30 seconds after `live_budget.py` was changed.
- What supports the claim: the code applies the same rule (lines 359-361), its header calls this condition "decision rule" (line 13), and the limit patch does not touch the rule.
- The logs do not quote the rule. Write "written before any run (not provable from git)".

**3. Medium. The first failed check probably has another cause** (`LONG_STREAM.md:93`)
- The document blames the hash seed for both failed checks.
- In the first check, only gte_mb order 2 really differed (39 differences). That is the run affected by the hidden pair, which was still visible then. In the second check only the pool sizes differed for that run.
- So the hidden pair is the likely cause of the first failure. The seeds of both checks are unknown, so this is not proven.
- The second failure (oracle order 3, 11 differences) does fit the hash explanation.
- The pass limit of 0.002 was set after these failures. The document says "new gate", but should say this clearly. It did no harm: the final check was exact.

**4. Medium. The decision rests on very few questions** (missing)
- Between pass 1 and pass 5, fused R@20 changed on only 8 of 149 questions. Against no learning it changed on 11.
- The test could only see a large effect. "No gain shown" is right; "no effect" would be wrong.
- `docs/handbook/02_RESULTS.md:476` says more passes "bring nothing" even with perfect rewards. The oracle interval is [−0.017, +0.023]. Better: "no gain was shown".

**5. Low. Two borderline ticks**
- Oracle, pass 4, fused R@20 on H_q: p = .049 in the file, .053 in mine.
- Cap 16, pass 3, SNN R@10 on H_q: no tick in the file (p = .052), a tick in mine (p = .049).
- Both depend on the random draws. Do not build on them.

**6. Low. "Upper bound" is too strong for the oracle** (`LONG_STREAM.md:87`, and the chart)
- It is rewarded only for right chunks that are in the judged lists or already cached. The skipped, uncached chunks grow from about 10,300 to 17,800 per pass.
- Its own SNN list ends below the real teacher's (.532 against .668). Better: "perfect rewards on the visible chunks".

**7. Low. Missing: how good the rewards were**
- About 21-24% of gte_mb's +1 rewards (cap 4) are wrong in every pass.
- Exploration almost stops: 21 extra +1 in pass 1 (15 wrong), about 5 in pass 5 (4 wrong). So this hardly tests long exploration.

**8. Low. The budget exception is still open** (`live_budget.py:30`)
- Only `stream_long.py` uses it, but any code could ask for it by name. 1,585 pairs are left under it. Close it if the experiment is over.
- "Live scoring for any other job is now refused" (line 142) holds only for code that uses this counter. The handbook lists two places that do not.
- `budget_start.json` still says 170. The code no longer uses that value.

## Why the oracle's SNN list gets worse

**Shown by the saved data**
- **The loss is mostly on H_q questions whose right chunks are never a right answer in the stream.**

| H_q questions, oracle, SNN R@10 | no learning | pass 1 | pass 5 |
|---|---|---|---|
| 55 whose right chunks are never rewarded | .691 | .676 | **.452** |
| 94 with a right chunk that is rewarded | .541 | .649 | .579 |

- With gte_mb, the 55 questions do not fall (.688 → .706).
- **Rewarded chunks can be lost too.** Question 1095 has an exact copy in the stream. Its SNN R@10 was 1.0 without learning and is 0 from pass 2 on, in all three orders. So later learning can overwrite what was learned.
- **The adapter being at its cap is not enough to explain it.** gte_mb is at the same cap after every pass and does not fall like this.
- **The size of the associations alone is not enough either.** gte_mb reaches size 10.1 with .668; the oracle at 9.3 has .609. I did not measure the association current; it was not saved.
- Almost no single association reaches its own limit.
- The oracle gives about 3 times more −1 (about 7,500 against 2,544 per pass) and 3.5 times more +1. It also changes the adapter about 2.4 times as often.
- On conversation 9 the oracle's list hardly changes (−0.007), so the harm is mainly in the known conversations.

**Guessed**
- The best fit is over-learning: the SNN moves towards the chunks rewarded in the stream and away from the others.
- The −1 rewards may play a part. Among the 55 questions, the loss is larger when a right chunk was wrongly in the SNN's top 10 for stream questions (39 questions, −0.28) than when it was not (16 questions, −0.08). I counted this with the no-learning SNN. The direct link is weak (rank correlation −0.18, p = .19), so this is not proven.
- To separate the causes you would need runs without −1, and with associations or the adapter alone.

**Why the fused list hardly falls:** BM25 and dense do not learn, so they probably hold it up.

## My numbers next to the claimed ones

| item | claimed | mine |
|---|---|---|
| gte_mb cap 4, pass 5 − pass 1 | −0.0029 [−0.0137, +0.0065], p .68 | −0.0029 [−0.0134, +0.0065], p .69 |
| pass 5 − no learning x1 | +0.0082 [−0.0089, +0.0282], p .42 | +0.0082 [−0.0097, +0.0285], p .42 |
| pass 5 − no learning x2 (not in the document) | – | +0.0086 [−0.0089, +0.0288], p .41 |
| each order, pass 5 − pass 1 | – | +0.001, −0.003, −0.007 |
| oracle SNN R@10 on H_q, pass 5 − pass 1 | −0.127 [−0.176, −0.082] | −0.127 [−0.176, −0.081] |
| cap 16 SNN R@10 on conversation 9, pass 5 − pass 1 | −0.092 [−0.131, −0.058] | −0.092 [−0.130, −0.058] |
| cap 16 − cap 4 there, pass 5 (from `summary.json`; not in the document) | – | −0.070 [−0.101, −0.043] |
| live pairs: per-run log / score file / counter | 1,794 | 1,794 / 1,794 / 1,915 − 121 |

## Checked and fine
- **Pass 1:** all six gte_mb cap 4 and oracle runs equal the saved runs. Only pool sizes differ.
- **Restart:** the restarted run equals its earlier three passes exactly.
- **Baselines:** both equal the saved confirmation runs (order 1).
- **Learning:** measuring the test questions does not change the learned state. No learning step uses an H_q or conversation 9 question number.
- **Shuffles:** I rebuilt all 15. They are fixed, all different, and hold only the 848 stream questions.
- **Exploration:** it uses only pairs cached before the experiment. The old score files have not changed since.
- **Hidden pair:** 457 / 1633 is a stream question with a wrong chunk. It is hidden from exploration only; it could still be graded if it entered the normal list. "Slightly favours gte_mb" fits H_q in the one run we can compare (.761 hidden, .760 visible). On conversation 9 it went the other way (.734 and .741). That comparison may also contain hash noise.
- **Raising the limit:** I see no way it changed the result. All 9 planned runs finished, and the seen passes were repeated exactly. It was still a decision made after seeing results, and the document says so.
- **Live scores:** answering uses them in the same way in all conditions. The oracle rewards from the right answers, not from scores, so it needed few pairs.
- **Noise:** the test covers one run and one pass, and the document says so.
- **Budget tests:** 5 of 5 pass.

## The chart
- The values match. It has no intervals, so small moves look like trends (cap 16 fused R@20, hit@1).
- The scales differ between panels.
- Bottom right: the blue line is hidden behind the others, and the jumps are one chunk in one of three runs.

## What I could not check
- When the rule was written, and what the code looked like before 01:08.
- When and why the owner approved 1,200 and then 3,500.
- The live scores themselves (no model was loaded).
- Hash noise in passes 2-5, other SNN seeds, or a run without the brake.
- The learned weights: they were not saved, so the cause of the oracle's fall stays partly open.

My scripts are in `C:\Users\YarinChen2\AppData\Local\Temp\claude\s\253206812332\scratchpad\review_long`. I changed no project files.
