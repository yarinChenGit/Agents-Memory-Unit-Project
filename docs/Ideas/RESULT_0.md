# Step 0: setup and failure map

## Part A. Fixed before any run (24 December 2026)

*Exact copy: `docs/ideas/PRE_0.md`; its hash is in `results/ideas/FROZEN_0.json`.*

**Data.** LoCoMo conversations 0-2, 383 questions, 519 right chunks. Per conversation is the main setting, pooled the second. SNN seeds 1-3; measures are averaged over the seeds for each question first. `PYTHONHASHSEED=1`.

**S0.** BM25 + dense + SNN, 50 chunks each, settings of `tuning/locomo.json`, RRF, top 20. These settings were chosen on the same 383 questions, so S0 may look slightly too good.

**Stop rule.** For every question, seed and setting the rebuilt merged top 20 must equal `colab_lists/out` in content and order, and mean recall@20 must round to .816 (per conversation) and .793 (pooled). If not, stop.

**Merge options.**
- x1: today's weights. x2: the SNN's weight doubled (pooled: 0.5 becomes 1.0). x2 is only reported.
- Reserved places R: take the merged top 20 at x1. Walk down the SNN's own list and collect the first R chunks that are not in that top 20. They replace the last places, in SNN order. If the SNN has only r < R such chunks, only the last r places change.

**Choice of R.** Per conversation, S0, all 383 questions, three seeds. Cost = mean recall@20 at x1 minus mean recall@20 with R. Take the largest R of 1, 2, 3, 5 with a cost of at most 0.005 (not rounded). If none qualifies, stop and ask the user. The pooled cost is reported and decides nothing.

**Planted chunks.** For every seed and every right chunk that is missing from S0's top 20: move it to place 1, 3 or 5 of the SNN's list (the others keep their order, the list stays 50 long), merge again, and see if it is in the final top 20. Share that gets through for x1, x2 and each R. This uses gold labels on purpose; it is a ceiling check.

**Tests.** Difference per question, 10,000 bootstrap draws over questions for the 95% interval, two-sided sign-flip test with 10,000 draws, fixed seeds.

**Leaving one conversation out.** Settings are chosen by mean recall@20 over the questions of two conversations and tested on the third. Ties go to the setting listed first; settings are listed from closest to today's system to farthest.

**Testing the harness.** (a) A copy of S0 as the idea: gain exactly 0, no finds, no losses. (b) 20 questions, drawn with seed 0 from those with a missing right chunk in seed 1: one missing right chunk is put first in the merged list. The gain must equal the value calculated by hand, its interval must be above 0 and p < .05.

**Smallest visible gain.** Simulation with the 383 questions and their real numbers of right chunks. A system finds one more right chunk in some questions that have a missing one, and loses one in a share of 0, 1, 2 or 4% of the questions that have one to lose. For each loss share: the smallest mean gain in recall@20 that the sign-flip test finds (p < .05) in 80% of 1,000 simulated runs.

**Final ranking.** gte_mb, A0+A3, on S0's top 20 per conversation: hit@1 and recall@5. The missing scores come from one Colab session, accepted only if 500 cached scores are reproduced within 0.001.

**Failure map.** One row per question and right chunk, per conversation. Ranks for each seed, "below 50" where a list ends. "Missing" = not in the top 20 in at least 2 of 3 seeds. "Lost in the merge" = missing, although it is in the SNN's top 20 (same seeds). Reasons: the rules of `embed_diag.py`, applied to each right chunk; the wrong chunk they compare with is the first wrong chunk of the merged list (seed 1). The next rule that also matches is shown as the second reason.

**List length.** The top 20 before reranking with 100 chunks per search (MemoryUnit's default) against 50, on the tuning questions, both settings, three seeds. Reported only.

**What I expect** (guesses): x1 lets through under 10% of the chunks planted first, and x2 many more; R = 1 or 2 is chosen; the smallest visible gain is 0.015-0.02; the largest group of missing chunks is low in all three lists, not lost in the merge; 100 instead of 50 changes the top 20 in some questions but hardly moves recall@20.

**How the idea with the most room is picked.** For each idea: the number of missing right chunks of the kind it aims at, from the map (reason, question type, cue words, lost in the merge), as named in the table of the master file. This is a count, not a promise. The later step files are not read for it.

---

## Part B. Results (24 December 2026)

Code: `hybrid_memory/ideas/` (`harness.py`, `step0.py`, `test_harness.py`; 17 tests pass). Numbers: `results/ideas/`.

### 1. What we did
We built one test harness for all six ideas and checked it. We rebuilt today's system and got exactly the saved lists. We measured the new merge option (reserved places) and fixed R. We then looked up where each of the 519 right chunks ends up today, and how small a gain 383 questions can show.

### 2. Baseline

| today's system (S0) | recall@20 | seeds 1 / 2 / 3 |
|---|---|---|
| per conversation | **.8156** | .8208 / .8052 / .8208 |
| pooled | **.7927** | .7933 / .7940 / .7909 |

The top 20 equals the saved lists for all 383 questions, 3 seeds and both settings, in content and order.

**Missing: hit@1 and recall@5 after A0+A3 (0.3).** Colab refused a GPU at about 13:56 (usage limit). 378 scores are missing (328 per conversation, 76 pooled, some in both). The bundle is ready in `results/ideas/step0_colab/`; then `step0 baseline` finishes it. Nothing else in Step 0 depends on it. Second try on 24 December at 20:08: refused again, same reason; not repeated.

### 3. Reserved places: R = 2

| merge option | per conv. recall@20 | cost | pooled cost |
|---|---|---|---|
| x1, today | .8156 | 0 | 0 |
| x2 | .7805 | .0350 | -.0064 (a gain, not significant) |
| R = 1 | .8198 | -.0042 (a gain, not significant) | -.0013 |
| **R = 2, frozen** | .8117 | **.0038** | .0051 |
| R = 3 | .8096 | .0060 | .0114 |
| R = 5 | .7940 | .0216 | .0229 |

Missing right chunks planted in the SNN's list, and the share that reaches the top 20 (393 cases per conversation = about 130 chunks x 3 seeds):

| place in the SNN's list | x1 | x2 | R = 1 | **R = 2** | R = 3 | R = 5 |
|---|---|---|---|---|---|---|
| first | 33% | 48% | 99.7% | **97%** | 96% | 92% |
| third | 32% | 42% | 89% | **95%** | 95% | 91% |
| fifth | 30% | 40% | 73% | **90%** | 92% | 90% |

- **At x1, a chunk that only the SNN has never gets through:** 0 of 216 cases, even when planted first (chunks outside the top 50 of BM25 and dense; this split was added after the first look and decides nothing). With R = 2, all 216 do.
- **R = 2 is a fragile choice.** R = 2 passes and R = 3 fails by less than half a question. In resamples of the questions the rule often picks R = 1 or 3.
- An idea that uses R = 2 starts .004 behind and must earn that back.
- S0w picks x1 for every left-out conversation, so S0w = S0 today.
- Side effect of the rule as written: a chunk at place 19 or 20 of the merged list is pushed out even if the SNN ranks it first.

### 4. Where the right chunks get lost (per conversation)

519 right chunks: 149 first, 240 in the top 20, **130 missing** (in 91 questions).

| where the missing chunk was | chunks | recall@20 if all were found |
|---|---|---|
| in no list's top 50 | **54** | +.073 |
| in some top 50, in no top 20 | 32 | +.040 |
| in BM25's or dense's top 20, lost in the merge | 27 | +.044 |
| **in the SNN's top 20, lost in the merge** | **17** | +.024 |

Stages 5 (reranking) and 6 (learning) are not measured here: the scores are missing, and nothing learned.

| reason (automatic, rough) | missing | of all such chunks |
|---|---|---|
| different words | **63** | 99 |
| neighbouring turn | 23 | 51 |
| detail in a long turn | 18 | 160 |
| other | 9 | 76 |
| decoy: a wrong chunk shares more words | 7 | 33 |
| date only | 6 | 94 |
| short reply | 4 | 6 |

| question type | missing | all |
|---|---|---|
| 1 several turns | **72** | 184 |
| 2 time | 6 | 93 |
| 3 general knowledge | 21 | 36 |
| 4 one turn | 31 | 206 |

- **The strongest pattern is the number of right chunks:** 11% are missed if a question has one, 35% with two, 40% with three, 59% with four or more (reviewer).
- Cue words are rare: 14 of the 130 missing chunks belong to a question with one, 8 of them only "when".
- The dataset file holds only category numbers. The names come from `docs/BENCHMARKS_EXPLAINED.md` and fit the data (84 of 90 type-2 questions start with "when").
- The reviewer read 22 rows: about 14 reasons make sense, 4 partly, 4 mislead. Use them for a rough order only.

### 5. Smallest gain we can see (80% power)

| the idea also loses chunks in | smallest visible gain in recall@20 |
|---|---|
| no question | .010 |
| 1% of the questions | .019 |
| 2% | .025 |
| 4% | .031 |

This is a best case. With chance in the number of finds, the reviewer gets .013 to .038. **So an idea with a true gain of .01-.02 will usually end as PROMISING or NO GAIN SHOWN, even if it works.**

### 6. Testing the harness
- Copy of S0: gain exactly 0, no finds, no losses.
- 20 planted chunks: gain +.0303, equal to the value by hand, interval .017 to .046, p .0001.

### 7. Extra checks
- **100 instead of 50 chunks per search** (MemoryUnit's default is 100): the top 20 changes in 373 of 383 questions (any seed). recall@20 falls from .816 to .799 per conversation (p .07) and from .793 to .771 pooled (p .02). Clear only pooled. Nothing was changed. With 50, MemoryUnit gives exactly the saved lists.
- **Names and topics switched on** (gains of the pooled setting): .8117 against .8156, -.004 (interval -.014 to +.004). No help on their own. This is the reference row for ideas that need them.

### 8. Which idea has the most room?

Missing chunks of the kind each idea aims at. My mapping from the one-line descriptions in the master file; the step files were not read. **The counts overlap and are upper limits, not forecasts.** Each step does its own ceiling check.

| idea | kind of missing chunk | chunks | recall@20 if all were found |
|---|---|---|---|
| **1 several representations** | different words, detail in a long turn, date only | **87** | **+.107** |
| 4 two-step recall | another right chunk of the question is already found, or the neighbouring turn has the words | 67 | +.086 |
| 3 reworded questions | different words | 63 | +.067 |
| 2 relations | decoy, other | 16 | +.023 |
| 6 order of events | question with a cue word (without plain "when": 6 chunks, +.010) | 14 | +.027 |
| 5 rare finds | everything BM25 and dense do not have in their top 20 (not one kind, so not comparable) | 98 | +.131 |

**Most room: idea 1, then idea 4.** Ideas 2 and 6 are close to the NO ROOM limit of .02.

### 9. Examples (the first right chunk that is missing, by kind)

| question | right chunk | what happened |
|---|---|---|
| What is Caroline's identity? | "The transgender stories were so inspiring! ..." | different words; in no top 50 |
| What career path has Caroline decided to persue? | "I'm thinking of working with trans people, helping them ..." | the label "neighbouring turn" comes from one word; dense 50, SNN 33, merged 29 |
| What did Melanie paint recently? | "My kids and I just finished another painting like our last one." | dense 23, SNN 21, merged 26: just missed |
| What transgender-specific events has Caroline attended? | "Wow! Did you see that band?" | short reply; BM25 17, merged 51 |
| Where did Caroline move from 4 years ago? | "... a gift from my grandma in my home country, Sweden ..." | **SNN 9**, in no other top 50, merged 42: lost in the merge |
| What kind of art does Caroline make? | "Representing inclusivity and diversity in my art is important ..." | dense 9, SNN 27, merged 28 |

The five better / five worse examples of the master's template need an idea to compare with, so they start in Step 1.

### 10. Why it looks like this
**Facts:** 54 of 130 missing chunks are in no list, so merging alone cannot save them. 44 were in some list's top 20 and were lost in the merge. Questions with several right chunks cause most of the misses.
**Guess:** one search with one question finds the most obvious right chunk and misses the others. That speaks for ideas 1 and 4, but it is not tested.

### 11. Against my expectations
Right: R = 2 (I expected 1 or 2); most missing chunks are low in all lists. Wrong: x1 lets 33% through, not under 10% (all of them were in BM25's or dense's top 50 already); 100 chunks per search does move recall@20; the smallest visible gain is a wider range than .015-.02.

### 12. Limits to remember
- S0's settings and R were chosen on these same questions. Leaving one conversation out, the rule would pick R = 3, 2 or 1. All systems share the same R, so it favours none of them.
- S0 uses 50 chunks per search, MemoryUnit 100.
- The code was edited after the first results (file names, a displayed split); all commands gave the same numbers again, and the reviewer recomputed them. The 100-chunk lists the reviewer asks about in point 8 are the builder's cross-check of the list-length result.
- **Decided by the user (24 December):** a significant gain that fails S0w, hit@1 or the time limit is called NOT PASSED, with the reason.

## Part C. The reviewer's report, unedited

*The review was done before Part B and the scoreboard were written.*

# Independent review of Step 0

**Verdict: yes, later steps can rely on the harness for recall@20, finds/losses and the choice of settings.** Every number I recomputed matches, and I found no gold leak in the choice of settings. The cautions are about how to read R = 2, the failure reasons and the smallest visible gain. hit@1 and recall@5 are still unmeasured (328 pairs missing per conversation, 76 pooled).

I used my own RRF, reserved places, recall, bootstrap and sign flips. No model was loaded, no metric was computed on conversations 3-9, and no project file was changed.

| Claimed | Recomputed | Same? |
|---|---|---|
| S0 per conversation, seeds .8208/.8052/.8208, mean .8156 | same | yes |
| S0 pooled .7933/.7940/.7909, mean .7927 | same | yes |
| Top 20 equals the saved lists, 1,149 of 1,149 per setting | same, whole lists too | yes |
| Cost per conv.: x2 .0350; R1 -.0042, R2 .0038, R3 .0060, R5 .0216 | same | yes |
| Cost pooled: x2 -.0064; R1 -.0013, R2 .0051, R3 .0114, R5 .0229 | same | yes |
| R = 2 by the rule | same | yes |
| Planted, 393 cases, x1/x2/R1/R2/R3/R5: place 1 128/187/392/383/377/363; place 3 126/167/350/374/374/356; place 5 119/157/288/355/361/354 | same | yes |
| Map: 519 rows, 130 missing, 91 questions, 17 lost in merge, 54/32/27/17 | same; all ranks equal | yes |
| Reasons 63/23/18/9/7/6/4; categories 1/4/3/2: 72/31/21/6 | same on all 519 rows | yes |
| Smallest gains .010/.019/.025/.031 | .010/.019/.025/.031 (6/16/25/37 finds) | yes, see 3 |
| 100 vs 50 chunks: .8156 -> .7987; .7927 -> .7712 | same, own SNN top 100 in both settings | yes |

## Problems, most important first

1. **R = 2 follows the rule but is a fragile choice.** R2 passes and R3 fails by under half a question each. In 4,000 resamples of the questions the rule picks R1 39%, R2 16%, R3 40%, R5 4%, none 1%. R2's cost interval is -.007 to +.015, so "costs at most .005" is true of this sample, not proven. Pooled, R2 costs .0051, just over the limit (by the rule, pooled decides nothing).
2. **R was chosen on all three conversations, so it is a small leak.** Leaving one out, the rule gives R = 3, 2, 1 for conversations 0, 1, 2. For S0 this shifts recall@20 by only about .001. IDEA, PLAIN and S0w share the same R, so it does not favour an idea. Disclose it; no rebuild needed.
3. **The smallest visible gain is a best case.** The simulation fixes the exact number of finds and losses. If these vary by chance, I get about .013/.026/.031/.038. With no losses, 6 finds average .0099, below the master's .01 line, so PASSED needs 7. Real changes do lose chunks (names and topics: 12 questions worse, R2: 16), so plan with .02-.04. An idea with a true gain of .01-.02 will usually end as PROMISING or NO GAIN SHOWN.
4. **Reserved places fix less than the planted table suggests.** That table puts the chunk at SNN places 1, 3 or 5. Most of the 17 really lost chunks sit lower, often at 5-17. R2 rescues 5 of the 17 (R3 8, R5 16). Per seed, R2 brings in 7.0 right chunks and pushes out 8.3. S0w equals S0 here: x1 wins in all three rotations.
5. **"17 lost in the merge" counts only the SNN's top 20.** Another 27 were in BM25's or dense's top 20 and also did not make the merged top 20: 44 of 130 in total. Also, 6 of the 54 "in no list's top 50" are in the SNN's top 50 in one seed (majority rule).
6. **The automatic reasons are rough labels, not causes.** I read 22 missing rows: about 14 make sense, 4 partly, 4 mislead.
   - q1 and q241 are "date only" just because they are "when" questions; the right-chunk label itself looks doubtful in both.
   - q27 is "neighbouring turn" through the single word "pursue"; q79 is "detail in a long turn" through "home". Both really need inference.
   - "Detail in a long turn" chunks are missed less than average (18 of 160, 11%, against 25% overall), so length is not shown to be a cause.
   - The map does not name a strong pattern: 11% of chunks are missed when a question has one right chunk, 35% with two, 40% with three, 59% with four or more.
   - Use the reasons for rough ordering of ideas only.
7. **Code was edited after results existed.** `harness.py` and `step0.py` were last saved at 14:02:25; `frozen_R.json` is from 13:59:54, and the reserved, power and map files from 14:01:51-14:02:08. I cannot see what changed. My recomputation covers those numbers, so they stand.
8. **An extra run is not explained by the current code.** At 14:01:25-14:01:45 SNN lists with 100 chunks were cached, but no current Step 0 command makes them. The builder should say what it was.

## Smaller points
- The guess "x1 lets through under 10%" was wrong: 33% at place 1. All of those were already in BM25's or dense's top 50; of the 216 in neither, x1 lets through 0. The 393 cases are about 130 chunks counted over three seeds.
- 100 against 50: pooled p = .02, per conversation p = .07 (interval -.035 to +.001). Say "lower, clear only pooled". About 3.3 of 20 places change per question. S0 (50) is therefore not MemoryUnit's default (100).
- The harness adds a verdict the master lacks ("NOT PASSED, no word in the master for it"): significant gain, but not above S0w, hit@1 down, or too slow. The user should name it.
- 12 settings times 2 merge options allows 24 combinations per system; the master's "at most 12" can be read either way. Nothing enforces an equal number for IDEA and PLAIN.
- `w.gold` is open to any idea function, so each step's reviewer must check for gold use. The SNN cache key does not cover `tuning/locomo.json` directly (its values are in the key).

## Harness and freezing
- Leave-one-out uses only the other two conversations. I scrambled the gold of each conversation in turn and its chosen setting did not change (weak test: the choice was always today/x1; the code reading is the stronger evidence). Ties, S0w, finds, losses, SNN-only finds and verdict limits match PRE_0 and the master. The 17 harness tests pass.
- PRE_0 and the original master match their hashes. They are dated 13:53:51, the first cached result 13:59:26. These are local file times and nothing is committed, so this is good but not tamper-proof evidence.
- I found no choice that broke the frozen rule. The "in neither BM25 nor dense" split of the planted chunks is not in PRE_0; it is descriptive.

## Not checked
- hit@1, recall@5, the Colab scoring and its 500-pair check (no scores yet).
- The names-and-topics result (.8117) and the harness's test (b) were read, not recomputed.
- `RESULT_0.md` holds only the frozen Part A, `SCOREBOARD.md` does not exist, and the master still says "Chosen R: not measured yet". So I could not review the written interpretation, including which idea has the most room.

Scratch scripts: C:\Users\YarinChen2\AppData\Local\Temp\claude\s\646858609137\scratchpad\rev.py, C:\Users\YarinChen2\AppData\Local\Temp\claude\s\646858609137\scratchpad\rev2.py, C:\Users\YarinChen2\AppData\Local\Temp\claude\s\646858609137\scratchpad\rev3.py, C:\Users\YarinChen2\AppData\Local\Temp\claude\s\646858609137\scratchpad\leak.py (the last one imports the harness, only to test it).

---

## Part D. Two extra checks (24 December 2026, after the review)

Asked for by the user. Rules fixed before the runs: `docs/ideas/PRE_0b.md`. Code: `hybrid_memory/ideas/extra0.py`. Nothing was scored. Not covered by the reviewer's report above.

### D1. Chunk links again, with the 2 reserved places
Pooled memory, 383 tuning questions, SNN seed 1. The rows without reserved places repeat last night's numbers exactly.

| system | recall@20 | against today (.7933) | against today + 2 reserved places (.7902) |
|---|---|---|---|
| links to neighbouring turns, x1 (last night) | .7927 | -.001 [-.013, +.010] | +.003 [-.019, +.022] |
| **links to neighbouring turns, R = 2** | **.7999** | +.007 [-.016, +.029], p .59 | +.010 [-.012, +.031], p .35 |
| links to related chunks, x1 (last night) | .7881 | -.005 [-.021, +.003] | -.002 [-.025, +.016] |
| **links to related chunks, R = 2** | **.7869** | -.006 [-.031, +.013], p .59 | -.003 [-.019, +.008], p .59 |
| neighbour bonus on the merged list, x1 (no SNN links) | .8111 | +.018 [+.001, +.041], p .06 | +.021 [+.001, +.045], p .06 |
| neighbour bonus on the merged list, R = 2 | .8031 | +.010 [-.005, +.029], p .23 | +.013 [-.003, +.034], p .16 |

- **Both link types fail the same rule again, so they stay dropped.**
- **It is not shown that the merge hid their effect.** Neighbour links look slightly better with reserved places, but the interval includes 0.
- The plain bonus without SNN links is still the highest row. It was already dropped because it failed after reranking (handbook 02).

### D2. LIMIT with 50 instead of 100 chunks per search
200 tuning queries, 3 seeds. The full SNN lists had not been saved, so they were rebuilt; with 100 the merged top 20 equals the saved one in 600 of 600 cases. The 800 report queries were not used.

| LIMIT | 100 | 50 |
|---|---|---|
| merged recall@2 | .9875 | .9883 |
| merged recall@10, @20 and @100 | 1.000 | 1.000 |
| recall@2 after gte_mb | .980 | **between .9775 and .980** |
| recall@10 after gte_mb | 1.000 | 1.000 |

- Before reranking nothing gets worse.
- After reranking it is **undecided**: 3 scores are missing, all for one query ("Who likes Video game music?", chunks 14788, 37391 and 2816). None of the three chunks mentions video game music, so they will probably score low. That is not certain: over all 200 queries, 47 of 35,905 scored chunks without the item reached the score of the lower right chunk.
- **By the rule fixed beforehand, `MemoryUnit`'s default stays 100 until these 3 scores exist.** No code was changed. 50 can already be set with `n_each=50`.

**Decision by the user (24 December, after this result):** the default is now 50. The worst case on LIMIT is one right chunk of 400, and pooled LoCoMo gains .022. 100 stays an option (`n_each=100`) for large document collections, and a saved folder keeps its own value. The 3 missing scores are added to the next Colab try, only for the record. That try was refused too (20:08), so the number stays between .9775 and .980.

Tests after the change: 60 passed, 1 skipped (it needs the real model), 1 failed. The failing test, `test_minilm_equals_the_committed_version`, compares the old committed version (100) with today's default (50). With `n_each=100` in that test it passes (tried in a temporary copy).

Later the same day the user approved `n_each=100` in that one line of `tests/test_default_rerank.py`. All tests again: 81 passed (with the new Step 1 tests), 1 skipped, 0 failed.
