# Step 4: two-step recall

## Part A. Fixed before any Step 4 code or run (24 December 2026, second freeze)

*Exact copy: `docs/ideas/PRE_4b.md`; its hash is in `results/ideas/FROZEN_4b.json`. The first freeze (14:46) is kept: `docs/ideas/PRE_4.md`, `FROZEN_4.json`. At the time of the second freeze no Step 4 code and no result existed.*

**What changed since the first freeze (decided by the user):**
1. **Version B counts.** A is not tested; only its ceiling is shown next to B's.
2. **Names in B are cleaned:** a "name" is dropped if the same word also appears in lowercase in that conversation, such as "Good", "Sorry" or "What's" (section 2).
3. **The "why" file shows what names, finer topics and content words each contributed** (section 6).
4. If B's ceiling is at least 0.02, the step goes on to the end without another question.

**Question.** If the first chunks that are found send their own names, topics and words back as extra input, does a second search find more right chunks?

**Data.** LoCoMo conversations 0-2, one memory per conversation, 383 questions, 519 right chunks (130 of them missing today). SNN seeds 1-3, `PYTHONHASHSEED=1`, harness and R = 2 from Step 0. Pooled only if the idea passes.

### 1. What the code really has (facts looked up before these rules; no right chunks were used)
- Names: 273 / 212 / 241 per conversation. They include capitalised words from sentence starts ("Good", "Sorry", "What's").
- Topics: 16 / 16 / 26 per conversation, 3 per chunk. **Every topic is in more than 5% of the chunks**, so the step file's 5% rule removes all of them.
- Learned word features: none. They only appear when learning is on, and it is off in today's system.

**So there were two versions. The user chose B before any result existed.**
- **Version A, to the letter:** today's names and topics, 5% rule. In practice names only. Ceiling only, names not cleaned.
- **Version B, repaired, the one that counts:** today's names, cleaned as in section 2; finer topics (one prototype per 5 chunks instead of 25, same code otherwise); and a feature for every content word of a chunk (`content_words`, weight 1), fixed when the chunk is stored. The 5% rule holds for all three.

### 2. Features
- A feature of a chunk: a name (weight 1, single word of a longer name 0.5), a topic (weight = cosine, as stored), in version B also a word (weight 1).
- The question's features are found by the same code. Topics of the question: its 3 nearest.
- Rarity: idf = ln(1 + (M - n + 0.5) / (n + 0.5)), M = chunks of this memory, n = chunks with the feature.
- **Cleaning the names in B.** The lowercase words of a conversation are all words in its stored chunks that start with a small letter (same tokens as `entities`). A name of one word is dropped if it is one of them. A name of several words is dropped if every one of its words is one of them, the two speakers' names not counted ("Thanks Melanie"). Numbers have no small letter and stay. This holds for chunks and questions alike and uses only the stored chunks, never a question or a label.
- A dropped name can still count as a content word, like every other word ("sorry"), if it passes the 5% rule.
- In B a word that is also a (kept) name in the same chunk counts once, as the name.
- Known leftovers, not changed: words that are never written small in a conversation stay names, for example "I'll", "Yep" or "Hey" in "Hey Mel".

### 3. Ceiling check, first
For each of the 130 missing right chunks and each seed in which it is missing: the first 3 chunks of today's merged list (x1) are the seeds.
1. Does the right chunk share a feature with a seed that the question does not have, and that is in at most 5% of the chunks?
2. Add exactly one such feature, in the way of section 4 with K = 3 and lambda 0.6 (the strongest setting tested). Does the right chunk reach the merged top 20, with x1 or with 2 reserved places? The best shared feature counts.

- **Ceiling** = gain in recall@20 if all chunks of (2) were found and nothing were lost; a mean over the seeds. It is worked out for A and for B. **If B is below 0.02: NO ROOM, the step ends.** A is only shown.
- Reported: the count for names, topics and words apart; the same without the 5% rule; how often the first 3 chunks hold a right chunk of the question; everything apart for questions with one and with two or more right chunks.
- Luck, reported only: the same test for wrong chunks. For each missing right chunk, 20 random wrong chunks (default_rng(1)) that are not in the top 20 of the same question: how many could be lifted in the same way?

### 4. IDEA
1. **First step: exactly today's search**, with names and topics off, as today. Seeds = the first K chunks of its merged list (x1), with weights 1, 1/2, 1/3.
2. **Feedback:** all features of the seeds, without those of the question and those in more than 5% of the chunks. Strength of a feature = sum over the seeds of (seed weight x feature weight in the seed) x idf. The 10 strongest stay (equal: names, then topics, then words; then the smaller number).
3. **Extra current** of a chunk = sum over these features of strength x feature weight in the chunk, divided by the largest value of any chunk that is not a seed. Seeds get none. New input = the question's current (largest value 1, as today) + lambda x extra current.
4. **Timing in the SNN:** the extra current starts when the last seed fires (the latest first-step spike time among the seeds that fired; if none fired, the time of the first spike). From there each neuron that has not fired follows today's LIF equation with the new input and today's threshold 0.3. Neurons that fired before keep their time. The readout stops after 50 chunks. Ties: smaller chunk number.
5. One round only. The new list replaces the SNN's list in the merge. BM25 and dense do not change.

**12 settings:** lambda 0.1, 0.3, 0.6 x K 1, 3 x merge x1, R = 2, in this order for ties (lambda, then K, then merge).

Checks: with lambda 0 the lists equal today's exactly; the formula agrees with a step-by-step simulation of the neurons on a sample; a small case worked out by hand.

### 5. PLAIN (pseudo-relevance feedback)
Same seeds, features, strengths, extra score, lambda, K and merge options, without neurons: score = plain cosine search of the fair LIMIT test with names off (negative = 0, divided by the best) + lambda x the same extra score; seeds stay at their first-step places in its list; others are sorted by the new score; cut at 0.3 of the best, top 50.

### 6. Rows, tests and verdict
S0, S0 with names and topics on (Step 0: gains 0.25 and 0.15), S0w, IDEA, PLAIN. Settings by leaving one conversation out, bootstrap, sign flips and verdict words as in the master file, and NOT PASSED with the reason (user, 24 December). "The neurons help" only if IDEA beats PLAIN by at least 0.01 with an interval above 0 and p < .05. hit@1 and recall@5 only if IDEA is PASSED so far or PROMISING.
**Everything is also shown apart for questions with one right chunk and with two or more.**

**What each kind of feature contributed (names, finer topics, content words), reported only,** for IDEA and PLAIN with the settings already chosen: (a) only this kind in the feedback; (b) all kinds but this one; the 10 strongest are picked again each time; (c) for every new find and every loss, the share of the extra current of that chunk that came from each kind (for a loss: of the chunks that came in instead); (d) how many of the 10 feedback features are of each kind.

**Extra checks, reported only:** wrong seeds (questions whose seeds hold a right chunk against the others); perfect seeds (for every missing right chunk of a question with two or more: up to 3 of its other right chunks as seeds, with the settings already chosen); seconds per question; drift (share of the top 20 that changed; do the new chunks have the same speaker, a name or a topic in common with the question); why it failed (no shared feature, the shared feature too common, wrong seeds); the 10 features that helped most and the 10 that did most harm; and the comparison with last night's chunk links (same questions fixed or others; those were tested in the pooled memory). Version A is not run.

### 7. What I expect (guesses)
- Ceiling: A around 0.02, B 0.04 to 0.07; clearly higher for questions with two or more right chunks. Many wrong chunks could be lifted just as easily.
- IDEA between -0.01 and +0.01: NO GAIN SHOWN. lambda 0.1 or 0.3 is chosen; K = 3 brings in more wrong chunks than right ones.
- PLAIN does about the same.
- Perfect seeds help clearly more than real ones.

---

## Part B. Result (24 December 2026)

Code: `hybrid_memory/ideas/two_step.py`, `step4.py`, `test_step4.py` (18 tests pass). Numbers: `results/ideas/step4/`. Nothing was scored by a model.

### 1. What we tried
The first search stays as it is today. The first 1 or 3 chunks then send their own names, topics and words back into the SNN as a second wave of input, and the SNN searches once more. The aim: one memory leads to the next. PLAIN does the same without neurons. Version B was tested; A only has a ceiling.

### 2. Ceiling check
What could one shared feature do, if we knew the best one and nothing were lost?

| | A, as written | **B, repaired** |
|---|---|---|
| **ceiling, recall@20** | .004 (2 chunks) | **.032 (21 of 130 chunks)** |
| through names / topics / words alone | .004 / 0 / - | .003 / .006 / **.027** |
| without the 5% rule | .026 | .043 |
| part from questions with one / with two or more right chunks | .002 / .002 | .018 / .014 |
| within these questions only | .002 / .009 | .024 / .057 |

- B is above .02, so the step went on. **A would have ended with NO ROOM.**
- The first 3 chunks hold a right chunk in 55% of all questions, but only in 21% of the questions that miss one.
- **Luck:** about half of this ceiling could be luck. Compared with wrong chunks that start at the same places, the right ones are lifted about 2 times as often (reviewer).
- It is not a true maximum: several features together can find more. About a third of IDEA's finds lie outside it.

### 3. Result, 383 questions

| | recall@20 | against S0 | p | new finds / losses (chunks per seed) |
|---|---|---|---|---|
| S0, today | .8156 | - | - | - |
| S0 with names and topics on | .8117 | -.004 [-.014, +.004] | .43 | 4.0 / 5.0 |
| S0w | .8156 | 0 (it always picks x1) | 1 | 0 / 0 |
| **IDEA** | **.8235** | **+.008 [-.004, +.020]** | .20 | 10.7 / 6.0 |
| PLAIN | .8201 | +.005 [-.010, +.020] | .58 | 15.7 / 11.7 |

| gain apart | questions | IDEA | PLAIN |
|---|---|---|---|
| one right chunk | 291 | +.005 [-.009, +.018] | +.001 |
| **two or more right chunks** | 92 | **+.019 [-.002, +.041], p .12** | +.015 [-.019, +.050] |

- IDEA against PLAIN: +.003 [-.008, +.015], p .59. "The neurons help" is **not** shown. PLAIN also replaces the SNN's list by a cosine list, so this row does not isolate the feedback.
- Chosen settings: IDEA lambda .6 every time; with K 3 and 2 reserved places once, with K 1 and x1 twice. PLAIN .3, .6 and .6.
- The gain by SNN seed is .000, .015 and .008: the seed alone moves it as much as the effect.

### 4. Verdict: NO GAIN SHOWN
+.008 is below the limit of .01 and not significant. By the rule, hit@1 was not measured. This does not prove that there is no gain: the interval goes up to +.020.

### 5. What names, finer topics and content words contributed

| IDEA | names | finer topics | content words |
|---|---|---|---|
| recall@20 with only this kind (S0 .8156, all kinds .8235) | .8133 | .8128 | **.8244** |
| recall@20 without this kind | .8239 | .8239 | **.8133** |
| how many of the 10 feedback features | 0.4 | 0.4 | **8.0** |
| share of the extra input of the new finds | 12% | 4% | **84%** |
| share of the extra input behind the losses | 3% | 15% | 82% |

| PLAIN | names | finer topics | content words |
|---|---|---|---|
| only this kind (all kinds .8201) | .8123 | .8096 | .8168 |
| without this kind | .8162 | .8216 | .8148 |

- **This was in practice a test of content words.** They are rarer, so they take 8 of the 9 places. Names and topics had too few places to be judged; this does not show that they are useless.
- Taking the words out costs IDEA .010 (p .03), but that is one of 12 comparisons without correction. For PLAIN it is not shown.
- **Cleaned names:** words like "Good" and "Sorry" are gone. Left over are words that are never written small, such as "Hey Mel" and "I'll". "Hey Mel" is on the list of harmful features.

### 6. Where the right chunks got lost
Missing today: 126 right chunks per seed. After IDEA:

| stage | chunks | |
|---|---|---|
| found now | 9 | |
| 1. representation | **77** | 41 share no new feature with the seeds; in 37 the shared feature is in more than 5% of the chunks |
| 2. activation | 16 | the shared feature was not among the 10 strongest |
| 3. ranking | 13 | got extra input, still below place 20 in the SNN's list |
| 4. merge | 10 | in the SNN's top 20, lost in the merge |

Stages 5 (reranking) and 6 (learning) were not measured here. For 109 of the 126, no right chunk was among the seeds. Words must match exactly: "volunteer" and "volunteering" count as different.

### 7. Did it do anything?
Yes, a lot. The top 20 holds other chunks in 372 of 383 questions (any seed); on average 11% of it changed. But of the chunks that came in only 1.3% were right ones (32 of 2,459, three seeds together). A second step costs .0003 seconds.

### 8. Extra checks
- **Wrong seeds:** with a right chunk among the seeds +.006 (170 questions), without +.010 (213). So most finds did **not** come from one right memory leading to the next: only 2.3 of 10.7 per seed did.
- **Perfect seeds** (other right chunks of the same question): PLAIN finds 16 chunks per seed instead of 10, IDEA 5 instead of 6. This is not a fair test for IDEA: these seeds fire late, so in 46% of the cases the second wave starts when the readout is already over. Even perfect seeds send some input to only 32 of about 94 chunks.
- **Compared with last night's links** (-.001 and -.005): other questions changed. IDEA improved 20 questions, the links share at most 3 of them. This proves little, because the links ran in the pooled memory with one seed.
- **Features that helped most:** nature, took, lake, sunset, check, reminds, Rome, raise, health, counseling. **Most harm:** "Hey Mel", posing, picture, park, ever, even, best, back, time, fun. Each rests on one or two questions, 7 of the harmful ones on a single question. Anecdotes, not a pattern.

### 9. Ten examples (merged place in the three seeds, today -> IDEA)

| question | right chunk | what happened |
|---|---|---|
| **Better** | | |
| Which city have both Jean and John visited? | "Took a short trip last week to Rome" | 24, 24, 21 -> 8, 8, 7. The first chunk is about cities and names Rome. **The idea as intended** |
| When did John participate in a 5K charity run? | "Last weekend, I participated in a community event to raise mo..." | 59, 61, 60 -> 15, 16, 14, through "raise" and "cause". As intended |
| What career path has Caroline decided to persue? | "thinking of working with trans people ... mental health" | 29, 37, 31 -> 20, 20, 21, through "counseling" and "health". As intended |
| When did Maria go to the beach? | "John: ... I took plenty of beach pics" | 31, 34, 39 -> 18, 15, 20, through "took" and "nature". Looks like luck |
| What did Gina find for her clothing store on 1 February? | "I emailed some wholesalers and one replied" | 27, 26, 26 -> 12, 13, 26, through "check". Looks like luck |
| **Worse** | | |
| How often does John get to see sunsets like the one he shared with Maria? | "I see them at least once a week" | 17, 23, 19 -> 24, 57, 57. "enjoy", "look" and "take" lifted others |
| How does Melanie prioritize self-care? | "carving out some me-time each day" | 16, 17, 17 -> 15, 25, 25. Shares only words that are too common |
| When did Gina go to a dance class with a group of friends? | "Last Friday at dance class with a group of friends" | 8, 13, 12 -> 9, 24, 12. The feedback was "around", "fun", "time" |
| Which cities has Jon visited? | "Took a short trip last week to Rome" | 23, 21, 20 -> 22, 23, 21. The first chunks were "Agreed!" and similar: nothing useful to send back |
| What would Caroline's political leaning likely be? | "I ran into a group of religious conservatives" | 20, 64, 12 -> 63, 65, 13. "keen", "issues" and "similar" lifted others |

### 10. Why
**Facts**
- Most missing chunks share no usable feature with the first chunks (77 of 126). The second step cannot reach them.
- The first chunks are rarely right where it matters: they hold a right chunk in 21% of the questions that miss one.
- The words sent back are often everyday words. They lift wrong chunks too: about 6 wrong chunks per question could be lifted, against 0.16 right ones (reviewer).
- 2 to 3 of the 10 features occur only in the seeds themselves and lift nobody.

**Guesses**
- Questions with two or more right chunks may really gain a little (+.019), but 92 questions are too few to show it.
- Matching by meaning instead of by the exact word would reach more chunks. Then it is close to what dense search already does.

### 11. What would have to change
1. Start the second wave at a fixed early time, not when the last seed fires.
2. Do not give places to features that only the seeds have, and join word forms.
3. Send feedback only when the first chunks look reliable.

**Is it worth it? Not now.** These changes repair small losses (point 2: under 3 chunks per seed). The main limit stays: 41 of the 126 share nothing new with the seeds, and 37 only common words. Because lambda .6 was always chosen, a stronger feedback might do more; this was not tested, and it would also bring in more wrong chunks.

### 12. Against my expectations
Right: NO GAIN SHOWN, PLAIN about the same, questions with several right chunks have more room. Wrong: A's ceiling was far below .02; the strongest lambda was chosen, not a weak one; perfect seeds did not help IDEA (because of the start time).

### 13. Order of events
Rules frozen again 14:49, first Step 4 code 14:52, last code change 15:15, results 15:18-15:20. The builder says no code was changed after a result, and that the real right chunks were first used after all tests had passed. The reviewer found nothing against it, but cannot prove it: nothing is in git, and a check script was saved at 15:00.

## Part C. The reviewer's report, unedited

*The review was done before Part B was written.*

**REVIEW OF STEP 4 (two-step recall). NO GAIN SHOWN stands. I found no error in any number I recomputed. The problems are in how some numbers may be read.**

I wrote my own code from PRE_4b.md, without importing `hybrid_memory.ideas`. I changed nothing in the project.

| Claimed | Recomputed | Same? |
|---|---|---|
| S0 .8156, IDEA .8235, PLAIN .8201 | .8156, .8235, .8201; all 1,149 top-20 lists of each identical | yes |
| 12 settings each; setting chosen per left-out conversation | largest difference 0.0; same choices | yes |
| The 10 feedback features, with strengths | equal in 1,149 of 1,149, both systems | yes |
| IDEA +.0079 [-.0037, .0200], p .199 | +.0079 [-.0036, .0200], p .198 (own random draws) | yes |
| PLAIN +.0045 [-.0104, .0201], p .578 | +.0045 [-.0107, .0200], p .573 | yes |
| IDEA against PLAIN +.0034, p .589 | +.0034 [-.0082, .0154], p .576 | yes |
| Finds / losses: IDEA 10.7 / 6.0, PLAIN 15.7 / 11.7 | same, also per SNN seed | yes |
| One right chunk (291): IDEA +.0046, PLAIN +.0011. Two or more (92): +.0185, +.0152 | same; none significant | yes |
| Ceiling B .0321 (20.7 chunks), A .0038 | same; 0 of 378 rows differ | yes |
| Luck: right 16.4%, random wrong 1.4% | 62/378 and 106/7,560; all wrong chunks: 1.3% | yes |
| Only this kind / all but this kind (12 runs) | all 12 the same | yes |
| Lost-by-stage counts | same for both; 0 of 378 rows differ in each | yes |
| S0 with names and topics .8117 | .8117 | yes |

**Problems, most important first**

1. **"Perfect seeds" is not a fair test for IDEA.** With perfect seeds the second wave starts very late: the median is after 43 chunks have fired, against 5 with real seeds. In 46% of cases 50 or more have fired, so nothing can change.
   - IDEA finds 16 with perfect seeds and 17 with real ones (three SNN seeds together). PLAIN, which has no timing, goes from 30 to 47.
   - *Changes:* do not write "even perfect seeds don't help, so the feature links are too weak". The start-time rule blocks IDEA here.
2. **The luck reference is too easy.** Random wrong chunks mostly start far down; missing right chunks start much nearer the top 20.
   - Compared with wrong chunks from the same starting places, luck alone would lift about 29 of the 378; the real number is 62. That is about 2 times luck, not 12 times.
   - About 6 wrong chunks per question can be lifted, against 0.16 right ones.
   - 162 of the 378 cases are in no list at all, and none of those can be lifted.
   - *Changes:* the wording around the ceiling, not the decision to go on.
3. **The ceiling is not a true maximum.** It means "best single feature, K 3, lambda .6, nothing lost". It also skips 15 right chunks that are missing in only one SNN seed (at most +.005 more).
   - 10 of IDEA's 32 finds lie outside it: 6 it called unreachable, 4 it skipped. For PLAIN it is 22 of 47.
   - *Changes:* call it "what one feature could do". B passes .02 either way.
4. **Seed-only features waste places.** 2.2 of 8.2 features (K 1) and 3.0 of 9.9 (K 3) are in no other chunk, so they send nothing. This follows the frozen rule, and the builder had a script measuring it before the results (15:05).
   - It costs little: in 8 of IDEA's 47 "not among the 10" cases a shared feature would have got in. That is under 3 chunks per seed, at most about .007 even if all were found.
   - *Changes:* belongs in the "why" file as a design weakness. It is not a reason to rerun.
5. **Lambda .6 was always chosen for IDEA only.** PLAIN took .3 for conversation 0.
   - May be said: no gain shown for lambda up to .6, and the best value may lie higher. May not be said: a larger lambda would work, or the idea is refuted.
   - For left-out conversation 0 the choice was nearly a tie (.82628 against .82599).
6. **"Only removing words hurts" is too strong.** For IDEA: -.0102, p about .03, one of 12 comparisons without correction. For PLAIN it is not shown (-.0053, p .42).
   - "In practice a test of content words" is fair: 8.0 of 8.9 features are words. But names and topics got too few places to be judged, so this does not show they are useless.
7. **Helped / harmed lists are anecdotes.** 7 of the 10 "most harmful" features come from one question (323), each with one lost chunk, so they cannot be added up.
8. **Chunk links: "other questions fixed" proves little.** The links ran in pooled memory with other weights and one SNN seed.
9. **IDEA against PLAIN does not isolate the neurons.** PLAIN also replaces the SNN's list by a cosine list, so its +.0045 is not the gain of feedback alone. "The neurons help" is not shown, which is what the file says.
10. **Extra current is always scaled up to 1.** Weak feedback therefore pushes as hard as strong feedback; at lambda .6 about 10 chunks per question could fire on it alone. This is as frozen. Of 2,459 chunks IDEA brought in, 32 were right.
11. **Stage labels.** I read 20 IDEA rows, 4 per stage; every stage fits. Two wordings mislead:
    - "Got extra current, but not enough" (23.7) includes 10.3 that were in the SNN's top 20 and lost in the merge.
    - "No shared feature" means none beyond the question's own. Words must match exactly: "volunteer" and "volunteering" count as different (q 234).
    - IDEA and PLAIN counts are not comparable, because their K differs.

**Fairness checks**
- **Same information:** yes, same seeds, features and extra current.
- **Gold leaks:** none found in features, seeds or settings. S0 was itself tuned on these questions, which slightly favours S0.
- **Unclear points in the rules:** read fairly. The start-time reading for seeds that fire after the readout, or never, touches only 6 of 1,149 cases at K 3.
- **Order of events:** both hashes match. Rules 14:49, `two_step.py` 14:52, `step4.py` last saved 15:15:57, result files 15:18-15:20. A hash list from 15:18:28 equals today's code, and the earlier full trial (15:06) used invented right chunks.
  - Limits: nothing is in git, and a check script using the real right chunks was saved at 15:00. I cannot tell whether it was run before the code was final.

**How firm is the result?** The gain per SNN seed is .0003, .0152 and .0082, so the seed alone moves it as much as the effect. By Step 0's estimate, changes that also lose chunks need about .02-.03 to be seen. The interval still allows +.02. So write "no gain shown", not "no gain". Most IDEA finds (8.3 of 10.7) come from questions without a right chunk among the seeds, so the intended path, one right memory leading to the next, gave only 2.3 per seed.

**Not checked:** the chunk-link lists (read only), most of the drift table, seconds per question, the test suite (I read about the first 330 lines and did not run it), hit@1 and recall@5 (not required by the rule), pooled memory, other lambda values, and PLAIN with lambda 0. RESULT_4.md still holds only the frozen rules, so I judged the interpretations quoted in my task, not a finished text.

**Verdict:** NO GAIN SHOWN is correct under the frozen rule (+.0079 is below .01, and not significant). Fix points 1, 2, 3 and 6 in the "why" file.

My scripts: C:\Users\YarinChen2\AppData\Local\Temp\claude\s\646858609137\scratchpad\rev4
