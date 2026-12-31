# Six ideas for the SNN: master plan

**Goal:** help the SNN find right chunks that BM25 and dense search miss.

We test six ideas, one at a time. An idea that fails is not a wasted step: we write down why it failed, then move on.

| Step | File | Idea |
|---|---|---|
| 0 | this file | Shared test setup and a map of today's failures |
| 1 | IDEAS_01_MULTIPLE_REPRESENTATIONS.md | Several neurons per chunk: event, cause, result, time |
| 2 | IDEAS_02_RELATIONS.md | Match relations such as person → did → thing |
| 3 | IDEAS_03_REWRITTEN_QUESTIONS.md | Learn from chunks that only a reworded question finds |
| 4 | IDEAS_04_TWO_STEP_RECALL.md | The first chunks that fire send their features back, then search again |
| 5 | IDEAS_05_RARE_FINDS.md | Bigger reward for right chunks the others rank low |
| 6 | IDEAS_06_ORDER_OF_EVENTS.md | Directed links in time: before, after, why |
| 7 | IDEAS_07_COMBINE.md | Combine what worked, final report |

## Changes to this plan

**24 December 2026, before any idea was tested (decided by the user):**

1. **Second merge option: reserved places.** Everywhere below, read "merge weight {x1, x2}" as "merge {x1, reserved places}". Reserved places = the last R places of the merged top 20 go to the SNN's highest-ranked chunks that are not already in the merged top 20. S0w means S0 with the same choice, and PLAIN gets the same option. R is chosen once in Step 0 and then frozen: the largest of 1, 2, 3 and 5 that costs S0 at most 0.005 recall@20.
   - **Reason:** weight x2 lowers S0's recall@20 from .816 to .781, and at x1 a chunk that only the SNN finds almost never reaches the top 20 (`docs/SNN_UNIQUE.md`). Without this option a good idea could fail only because of the merge.
   - **Chosen R: 2** (24 December, Step 0). It costs S0 .0038 recall@20; R = 3 costs .0060. Frozen in `results/ideas/frozen_R.json`.
2. **Names and topics.** These SNN neurons are off per conversation. If an idea switches them on, S0 with them switched on is shown too, so the idea's gain can be told from theirs.
3. **Failure map:** it also shows how many missing right chunks are in the SNN's top 20 but were lost in the merge.
4. **Order of the steps** (decided by the user, before any idea was tested): Step 4 (two-step recall) runs now, while Step 1 waits for a GPU. **Reason:** Step 4 needs no LLM and does not depend on Steps 1-3. The two steps have separate files, subagents and reports.
5. **Step 6 moved forward too** (decided by the user on 24 December, after Step 4 was closed as NO GAIN SHOWN): Step 6 (order of events) starts with its question count and ceiling check while Step 1 still waits for the Lambda setup. **Reason:** these two checks need no GPU. The Step 1 pilot has priority as soon as the setup is ready.

The text before this change: `docs/ideas/IDEAS_00_MASTER_original.md`.

## How to work

1. **Open only the current step's file.** Do not read or start a later step until the user writes "next".
2. In each step: read the file, compare it with the real code, and give the user a plan of at most 15 lines with a time estimate. Wait for the OK. Then build, test, review, write the result file, and stop.
3. Where this plan and the real code disagree, the code is right. Tell the user about the difference before building.
4. Move on after every step, whether the idea worked or not.
5. The manager plans and checks. A subagent builds. A different, fresh subagent reviews.

## Rules for every step

**Data**
- Tuning questions only: LoCoMo conversations 0-2, 383 questions.
- Main setting: **per conversation** (1,451 chunks, one memory per conversation). Pooled memory is a second check, only for ideas that pass.
- Never use the LoCoMo report questions (conversations 3-9), H_q or conversation 9. One final held-out check may follow Step 7, only with the user's OK.
- No model may see the gold labels or the LoCoMo answers. Gold is used only for scoring, for the ceiling checks and for runs named "oracle".

**Code**
- New files only: `hybrid_memory/ideas/`, `results/ideas/`, `docs/ideas/`. Do not change existing files or results.
- Do not change MemoryUnit. An idea goes into it only after the held-out check.
- Fix `PYTHONHASHSEED=1` and refuse to start without it. Use SNN seeds 1, 2 and 3 and average them.
- Every run must be repeatable and resumable. No commits; the user commits.

**Computing**
- One heavy laptop job at a time.
- No live reranker scoring on the laptop. Score missing question-chunk pairs in one Colab batch per step, with the pinned gte_mb setup and a check against 500 cached scores.
- LLM work runs on a free Colab T4. Lambda is the fallback. Never buy units.
- Sending a step file is the user's approval for up to 3 free Colab sessions in that step, each at most 90 minutes. Ask before anything beyond that.

## Systems compared in every step

| Name | What it is |
|---|---|
| **S0** | Today's system: BM25 + dense + SNN, merged with RRF, then top 20 |
| **S0w** | S0 with the SNN's merge weight chosen from x1 and x2. Shows how much comes from the weight alone |
| **IDEA** | S0 with the idea built into the SNN. The SNN's merge weight is chosen from x1 and x2 |
| **PLAIN** | The same idea with the same information, but without neurons. It replaces the SNN's list |

PLAIN answers a separate question: does the idea need neurons? An idea can pass even if PLAIN does equally well.

## Choosing settings fairly

- **Leave one conversation out:** choose settings on two conversations, test on the third, and rotate. All 383 questions are tested once, with settings chosen without them.
- Choose by recall@20. On a tie, take the setting closest to today's system.
- Try at most 12 settings per idea, listed before the first run. IDEA and PLAIN get the same number.

## Measures

1. **recall@20** of the merged list: the main measure.
2. **New finds:** right chunks in IDEA's merged top 20 that are not in S0's. Also **losses:** the reverse.
3. **SNN-only finds:** right chunks in the SNN's list that neither BM25 nor dense has in its top 20.
4. **hit@1 and recall@5** after A0+A3 reranking. Needed only if recall@20 passes or is promising.
5. **Seconds per question** on the laptop, at most 5 on average.

## Verdicts

Write the settings, the rule and the expected result into the step's result file **before** the first test run, and save its hash.

| Verdict | When |
|---|---|
| **PASSED** | recall@20 is at least 0.01 above S0, its 95% interval is above 0, p < .05, it is also above S0w, hit@1 is at most 0.01 lower, and the time limit holds |
| **PROMISING** | recall@20 is at least 0.01 above S0 but not significant |
| **NO GAIN SHOWN** | anything between -0.01 and +0.01 |
| **HARMFUL** | recall@20 is more than 0.01 below S0 |
| **NO ROOM** | the ceiling check shows the idea could not gain 0.02 even if it worked perfectly |
| **NOT TESTABLE** | LoCoMo has too few questions of the needed kind |

- Intervals: paired bootstrap over questions, 10,000 draws. p: paired sign-flip test.
- PASSED means "goes to Step 7", not "proven". Six ideas are tried on the same questions, so luck is possible. Step 7 corrects for that.
- **"The neurons help"** may be written only if IDEA beats PLAIN by the same test.

## Ceiling check: always first

Before building an idea, use the gold labels to work out the most it could gain if it worked perfectly. If that is below 0.02 recall@20, write NO ROOM, explain it, and stop building. This saves days.

## The "why" file: required for every step

Write `docs/ideas/RESULT_<step>.md` in simple words:

1. **What we tried**, in 5 lines.
2. **Result table:** S0, S0w, IDEA, PLAIN, with intervals, p, new finds and losses.
3. **Verdict** by the rule above.
4. **Where the right chunks got lost.** For every question whose right chunk is missing from S0's top 20, find the first stage that failed:

| Stage | Question to answer |
|---|---|
| 1. Representation | Did the chunk get the right new information, or did the LLM miss it? |
| 2. Activation | Did the question send any new current to the right chunk? |
| 3. Ranking | It got current, but was it too low in the SNN's own list? |
| 4. Merge | It was high in the SNN's list, but did the merge push it out? |
| 5. Reranking | It reached the top 20, but did it not come first? |
| 6. Learning (steps 3 and 5) | Was the reward missing, wrong, or too weak? |

   Give the count for each stage.

5. **Did it do anything?** Number of questions whose SNN list and merged top 20 changed at all.
6. **Ten real examples:** five that got better and five that got worse or stayed wrong, with the question, the right chunk and what happened.
7. **Why it worked or failed:** facts first, then guesses clearly marked as guesses.
8. **What would have to change** for it to work, and whether that is worth trying.
9. **The reviewer's findings**, unedited.

Also add one line to `docs/ideas/SCOREBOARD.md`: step, idea, verdict, gain, does PLAIN match it, main reason.

## The reviewer

A fresh subagent that did not build the step: recomputes the main numbers with its own code, looks for gold labels leaking into settings or prompts, checks that IDEA and PLAIN had the same information, and checks that the rule was written before the results.

---

# Step 0: setup and failure map

**0.1 Test harness.** Build `hybrid_memory/ideas/harness.py`, which all steps use. It takes a function that returns a ranked list per question, merges it, applies leave-one-conversation-out, and prints all measures, intervals and p-values.

**0.2 Reproduce today's system.** S0 must give recall@20 of about **.816 per conversation** and **.793 pooled**, with the same top 20 as the saved lists for all 383 questions. If not, stop.

**0.3 Baseline for the final ranking.** Compute hit@1 and recall@5 after A0+A3 per conversation. Score missing pairs on Colab.

**0.4 Failure map.** Save `results/ideas/failure_map.csv` with one row per question and right chunk:
- its rank in BM25, dense, SNN and the merged list;
- whether it is first, in the top 20, or missing;
- the question type from LoCoMo's own categories (check in the dataset what each number means);
- the reason it is missed: different words, neighbouring turn, date only, detail in a long turn, short reply, other. Reuse `embed_diag.py`;
- cue words in the question: why, because, before, after, first, next, when, how long.

**0.5 How small a gain can we see?** Estimate the smallest recall@20 gain that 383 questions can detect with 80% power. Write it down, because it limits what every step can show.

**0.6 Test the test.** Run the harness once with a copy of S0 (gain must be exactly 0) and once with a list that puts one right chunk first for 20 questions (gain must be clearly positive).

**Report:** the baseline table, the failure map as counts, the smallest visible gain, and which of the six ideas has the most room according to the map. Write `docs/ideas/RESULT_0.md` and `SCOREBOARD.md`. Then **stop and wait for "next"**.
