# Step 3: learn from rewritten questions

## Part A. Fixed before any rewrite, code or search result of Step 3 (24 December 2026)

*Exact copy: `docs/ideas/PRE_3.md`; its hash is in `results/ideas/FROZEN_3.json`.*

**Question.** A question can miss its chunk only because of its wording. If a rewrite of the question finds the chunk, can the SNN link the original words to it, so that it is found later without a rewrite?

**Data.** LoCoMo conversations 0-2, one memory per conversation: 1,451 chunks, 383 questions, 519 right chunks. SNN seeds 1-3, `PYTHONHASHSEED=1`, harness and R = 2 from Step 0. "S0's list" for any text = BM25, dense and SNN, 50 chunks each, merged as today (x1). All counts are made per seed and averaged over the three seeds.

### 1. The rewrites
- Qwen3-8B-AWQ, revision 4da05a8edb55c6046cce958586c33b61da07bb79, temperature 0, one second try (temperature 0.7, seed 1) if the answer is cut off or not a JSON object with the five keys. It sees only the question. All 383 questions, one try, no second prompt.
- Prompt: `results/ideas/step3/prompt.json` (hash in FROZEN_3.json). Five kinds: 1 everyday, 2 statement, 3 first person, 4 broader, 5 keywords. The people in the examples are invented.
- First person starts with "Name:", because stored messages look like that.
- **Automatic check.** A rewrite is dropped if it
  - has a new name: a word with a capital letter that is not in the question (without 's). Not counted: "I" and its short forms, and the first word of a sentence, unless that word is a speaker of these conversations, a month or a weekday;
  - has a new number: digits, or a number word from "two" upward, that is not in the question;
  - is nearly the same as the question: the same words, or a similarity of 0.9 or more (difflib, small letters, no punctuation);
  - is empty.
  Dropped rewrites are not replaced. Counts are reported per kind.
- **Rewrite 5 is never used for learning, for the ceiling or in REWRITE-AT-QUERY.** It is only asked in the second test.

### 2. The two checks by a fresh reviewer
Two separate new sessions. Each gets only `docs/ideas/JUDGE_3.md` and its items; not this file, no answers, no chunks. The items are drawn with seed 3 before the reviewer starts.
- **Leak, a hard limit:** 40 random questions, each with all its kept rewrites. **More than 2 of the 40 questions with a rewrite that contains the answer: stop and tell the user.**
- **Meaning, reported only:** 100 random kept rewrites: same meaning, changed meaning or wrong person.
- Also reported, decides nothing: a count by code of the rewrites that contain a word of the LoCoMo answer that is not in the question. Only the counts are printed.

### 3. Ceiling, before any learning
Groups: in each conversation the questions are shuffled (seed 0) and dealt into 5 groups; questions with the same text go into the same group. A chunk is **missing** if it is right and not in S0's top 20 for the original question. **Collected** for a question = the top 20 of S0 for the original and for rewrites 1-4.

1. **Brought in by a rewrite:** missing chunks that are in the top 20 of at least one of rewrites 1-4. Also as a gain in recall@20 if all of them were found and nothing was lost. **Below 0.02: NO ROOM.**
2. **Also needed by a different question:** how many of the chunks in (1) are also a right chunk of another question.
3. **What learning could use for new questions.** A missing chunk counts if
   - (words) it is a right chunk of a question in another group, that question collected it, and the two questions share a content word; or
   - (associations) the associations of all questions in the other groups, with perfect rewards, put it among the 20 strongest chunks. Strength of chunk c for question q = sum over these questions p of (x_q · x_p)(ȳ_p · y_c), with x and y the question and chunk features of `assoc_layer.py` and ȳ_p the mean over the right chunks that p collected.
   Gain in recall@20 if all of these were found. **Below 0.02: NO ROOM for new questions. Then only the second test is done.**

Reported, decides nothing: how much of (3) only a rewrite makes possible; (1) by kind of rewrite; how many missing chunks S0's own next places would bring if it returned as many chunks as were collected.

**REWRITE-AT-QUERY, no learning.** The merged top 50 of rewrites 1-4 are merged into one list (RRF, equal weights). This list is added to today's three lists: x1 = as a fourth list with weight 1; or R = 2 = the last 2 of the 20 places go to its best chunks that are not there yet. The option is chosen by leaving one conversation out. Same test and words as below. Reported only: all five wordings with equal weight.

### 4. The teacher
- gte_mb, fp32, each chunk alone (A0). For a learning question it scores every collected chunk and the SNN's top 10 for the original (= the judged set) against the original and rewrites 1-4. z = score minus the mean of the judged set, divided by its spread, for each wording.
- A wording **passes** a chunk if z > T_POS and score > FLOOR.
- **+1** if the original passes it or at least two rewrites do. **-1**: chunks in the SNN's top 10 for the original with z < T_NEG for the original, at most 3 per question, lowest first, never a chunk with +1.
- Thresholds are fitted again for every test group, on the other four groups of all three conversations, in the way of `rr_teacher_final.py`: T_POS = best F0.5 of the +1; then FLOOR = best F0.5; then T_NEG = the highest value with at most 1.5% of the -1 on right chunks.
- The judged sets come from today's SNN without learning, so all scores can be made in one Lambda job.

### 5. Learning
- For each test group: start from today's SNN, go once through the questions of the other four groups in one fixed random order (seed 0), ask the original question, then apply the existing R-STDP rule with the rewards. Only the words and features of the original question are used. A rewarded chunk that did not fire gets 0.5.
- **12 settings**, in this order for ties: store {word links, associations} x gain {today's, x3, x10} x merge {x1, R = 2}. Word links: gain 0.1, 0.3, 1.0 with eta 0.5 (`tuning/locomo_learning.json`). Associations: gain 3, 9, 30 with eta 0.5 (the best association-only setting in `tuning/locomo_stream_within.json`).
- First check: with no rewards the lists must equal today's exactly, and for each gain the number of questions whose SNN list and top 20 changed is shown before any recall.

### 6. Systems
| name | what it does |
|---|---|
| S0, S0w | as in the master plan |
| **IDEA** | learns from the original and rewrites 1-4 |
| **NO-REWRITE** | the same learning without any rewrite: judged set, +1 and thresholds use only the original question |
| **PLAIN** | IDEA's +1 pairs, no neurons: the original question's text is added 1, 3 or 10 times to the chunk's BM25 entry. The new BM25 list stands either in BM25's place, with the dense list in the SNN's place, or in the SNN's place. x1 or R = 2, with the reserved places from the new BM25 list. 12 settings |
| **ORACLE** | as IDEA, but +1 for the right chunks in the judged set; -1 as IDEA's, without right chunks |

PLAIN is also shown with nothing learned, so that its learning can be told from its starting point.

### 7. Tests and verdict
- **Main test, new questions:** the fifth group in its original wording, no rewrites. Every question is tested once and was never learned from.
- **Second test, asked again in other words:** after the main test of a group, that group is learned too (same thresholds, still fitted without it); then its questions are asked in the words of rewrite 5. Questions whose rewrite 5 was dropped are left out. S0 is today's system asked with rewrite 5.
- In both: settings chosen by leaving one conversation out, by recall@20; bootstrap, sign flips and verdict words as in the master file. **The verdict of the step is IDEA's in the main test.** The second test gets its own line. If there is no room for new questions, the verdict is NO ROOM and the second test is reported beside it.
- "The rewrites help learning" only if IDEA beats NO-REWRITE by the same test. "The neurons help" only if IDEA beats PLAIN by the same test.
- hit@1 and recall@5 after A0+A3 against the wording that was asked.

**Extra, reported only:** the learning chain (missing, found by a rewrite, +1, link learned, needed by a test question, now in the top 20); wrong +1 on new candidates against 73% in the earlier exploration test; new finds and losses; where the missing chunks are lost; questions with one and with several right chunks; seconds per question. All +1 rewards are saved with their BM25 and dense ranks.

### 8. Machines
Lambda, inside `~/genq_pilot2`: at most 3 jobs, one at a time, 1 GPU, at most 90 minutes each, each written into `results/ideas/step3/RUNS.md` before it starts.
- Job 1: the rewrites, then a first test of gte_mb on 500 saved scores.
- Job 2: the same 500 again, then all teacher scores, and A0 and A3 for the final ranking. **If one of the 500 differs by more than 0.001, no score is used.** The transformers version there (5.24.1) is newer than ours, so this check matters.
- Job 3: only for scores that are still missing.
- Embeddings of the rewrites on the laptop, as questions, with a check of 50 stored questions. No live scoring on the laptop.

### 9. What I expect (guesses)
- Leaks in 0 to 2 of 40 questions; about 80 of 100 rewrites keep the meaning; "broader" is the weakest kind.
- Rewrites bring in 30 to 45 of the 130 missing chunks (gain .06 to .08 if all were kept), but S0's own next places would bring nearly as many. About half of them are also needed by another question.
- REWRITE-AT-QUERY between -.005 and +.015: NO GAIN SHOWN.
- There is some room for new questions, .02 to .05.
- About 65% of the +1 on new candidates are wrong.
- IDEA in the main test between -.01 and +.01: NO GAIN SHOWN. In the second test +.02 to +.05, but PLAIN does as well.

---

## Part A2. Second try: what changes

### Fixed before Lambda job 2 (24 December 2026)

*Exact copy: `docs/ideas/PRE_3_TRY2.md`; its hash is in `results/ideas/FROZEN_3_TRY2.json`.*

The first try stopped at the leak check: 10 of 40 questions had a rewrite that seemed to contain the answer (limit 2). **No search was run with those rewrites.** The user allowed one new try with the changes below. Everything else in `docs/ideas/PRE_3.md` and `results/ideas/step3/CLARIFICATIONS.md` stays as it is. "First person" there now means the second statement.

### 1. Rewrites
- Five kinds: 1 everyday, 2 statement, 3 second statement in other words, 4 broader, 5 keywords. First person is gone.
- Strict rule for all five: no reasons, feelings, uses, examples or new facts. Keywords may only be words from the question or their synonyms.
- The first-person lines are gone from all examples, and the example about feelings is a new one. New examples for a use and for a yes-or-no question were added.
- Prompt: `results/ideas/step3/try2/prompt.json` (hash in the frozen file). Same model, settings and automatic check. All 383 questions, one run, no third prompt.

### 2. Leak check
- A new empty session gets `docs/ideas/JUDGE_3_TRY2.md` and the items, nothing else. The definition of a leak has not changed. The limit is not in that file.
- **80 random questions that were not in the first check** (seed 4), each with all its kept rewrites.
- **PASS: at most 4 of the 80 questions have a rewrite that contains the answer.** The step goes on with all five kinds.
- **FALLBACK:** more than 4, but at most 4 of the 80 have a leak in everyday, statement or second statement. The step goes on with only these three kinds; broader and keywords are not used anywhere, and the "asked again" test is skipped.
- **Otherwise: Step 3 is closed as NOT TESTABLE.**
- The meaning check of 100 random rewrites is repeated by another empty session. It is reported only.

### 3. Memory check
The LLM may have seen LoCoMo. A question is **marked** if one of its kept rewrites (of the kinds in use) has a word of the real LoCoMo answer that is not in the question (counted by code as in the first try; no answer is printed).
- Every main result is also reported without the marked questions: the ceiling, REWRITE-AT-QUERY, the main test and the "asked again" test. The chosen settings stay the same.
- For the two learning tests it is reported in two ways: (a) marked questions are not tested; (b) they are not tested and not learned from either. (b) is only run if IDEA gains at least .01 on all questions.
- **If a system gains at least .01 on all questions but less than .01 in (a) or (b), the gain has disappeared.** Then the result says so clearly, and the word is NOT PASSED, not PASSED or PROMISING.

### 4. Order
Leak check, ceiling and REWRITE-AT-QUERY first. Teacher scores and learning only after that, and only if the ceiling allows it. In the fallback, NO ROOM for new questions ends the step, because there is no second test.

### 5. Machines
Job 2 = the rewrites. Job 3 = the teacher scores. A 4th job only if one of them crashes. The check of gte_mb on 500 saved scores happens in job 3, unless the copy of the model is finished before job 2 ends.

### 6. What I expect (guesses)
- Leaks in 2 to 6 of the 80 questions, mostly broader and keywords.
- About 30 to 45 questions are marked, many of them because a synonym happens to be in the answer.
- Statements without any guess find less than the first rewrites would have: they bring in 20 to 35 of the 130 missing chunks.
- REWRITE-AT-QUERY between -.01 and +.01. The other guesses stay as in PRE_3.md.

---

## Part B. Result (24 December 2026)

**Verdict: HARMFUL by the rule of the master plan, because recall@20 is more than .01 below today's system. The loss itself is not significant (p .057). Safe to say: the idea does not help.**

### 1. What we tried
An LLM wrote every question in five other ways. We searched with the rewrites and let the gte_mb teacher score what they found. The SNN then learned links from the words of the original question to the rewarded chunks. We tested new questions, and the same questions asked again in other words.

### 2. The rewrites
| | first try | second try |
|---|---|---|
| questions with a rewrite that seems to contain the answer | **10 of 40** (limit 2): stopped | **2 of 80** (limit 4): passed, both "unsure" |
| same meaning / changed / wrong person, of 100 | 94 / 6 / 0 | 95 / 5 / 0 |
| dropped by the automatic check, of 1,915 | 5 | 7 |
| questions with a new word of the real answer in a rewrite | 47 of 383 | 21 of 383 (the "marked" questions) |

No search was run with the rewrites of the first try. The cause of its leaks was partly the prompt: "first person" made the LLM fill in reasons and feelings, and one example did the same. The second try was allowed by the user, with rules frozen before the job (`PRE_3_TRY2.md`).

### 3. Ceiling, before any learning (mean of 3 seeds)
| | chunks | gain if all were found |
|---|---|---|
| missing today | 131 | .184 |
| 1. brought into a top 20 by one of rewrites 1-4 | 28 | .044 |
| 2. of these, also needed by a different question | 13 | .017 |
| 3. usable by learning for new questions | 49 | .057 |
| **of (3), only possible because of a rewrite** | **2** | **.003** |
| for comparison: today's system with as many chunks as the rewrites brought, no rewrites | 47 | .071 |

- By the rule the step went on (.044 and .057 are above .02). But the last two rows show the problem: simply taking more chunks from today's own list finds more than the rewrites do, and learning for new questions gets almost nothing from them.
- By kind: everyday words 13, second statement 13, broader 11, statement 9.

**REWRITE-AT-QUERY** (search with the original and rewrites 1-4, no learning): recall@20 **.8039 against .8156**, -.0117 [-.0226, -.0018], p .027. It finds 5 new chunks and loses 11. HARMFUL. All wordings with equal weight are worse still (.783). **It is not a useful feature.**

### 4. The two tests (recall@20, 383 questions)
| system | new questions | against S0 | asked again (rewrite 5) | against S0 |
|---|---|---|---|---|
| S0 | .8156 | - | .8049 | - |
| S0w (x1 chosen) | .8156 | .000 | .8049 | .000 |
| **IDEA** | **.8033** | **-.0123 [-.0251, -.0004], p .057** | **.7963** | **-.0086 [-.0257, +.0083], p .32** |
| NO-REWRITE | .8089 | -.0067 [-.0194, +.0051], p .31 | .8012 | -.0037 [-.0211, +.0134], p .67 |
| PLAIN, no neurons | .8002 | -.0154 [-.0378, +.0057], p .17 | .8081 | +.0031 [-.0207, +.0267], p .80 |
| PLAIN, nothing learned | .7887 | -.0269 [-.0494, -.0059], p .015 | .7889 | -.0160 [-.0389, +.0062], p .17 |
| ORACLE, perfect rewards (not a real system) | .8215 | +.0059 [-.0062, +.0181], p .35 | **.8583** | **+.0534 [+.0367, +.0715], p .0001** |

- **Words:** new questions: IDEA HARMFUL. Asked again: IDEA NO GAIN SHOWN.
- **The rewrites do not help learning:** IDEA minus NO-REWRITE is -.0056 (p .35) and -.0049 (p .28).
- **The neurons do not help here:** IDEA minus PLAIN is +.0031 (p .79) and -.0117 (p .22).
- IDEA, new questions: 9.7 new right chunks and 14.0 lost ones per seed; 13 questions better, 19 worse.
- **The loss comes from one conversation:** conversation 0 falls from .818 to .781, where the strongest word links (gain 1) were chosen. Conversations 1 and 2 rise by .006 and .001. But none of the 12 settings beats today's system; the best has .8147.
- Merge and gain: every gain changed the lists, so this is not a setting without effect.

**Memory check** (without the 21 marked questions): REWRITE-AT-QUERY -.0124, IDEA -.0119 and -.0079, ORACLE +.0056 and +.0542. The same picture. There was no gain that could disappear, so version (b) was not needed.

**Not measured:** hit@1 and recall@5 after the reranking. 4,510 scores are missing and the three Lambda jobs are used. They are only needed for an idea that passes. ORACLE's result "asked again" is therefore only "PASSED so far".

### 5. The learning chain, new questions (mean of 3 seeds)
| point in the chain | right chunks |
|---|---|
| missing for the original question | 131 |
| found by a rewrite | 28 |
| **got +1 from the teacher** | **2.3** |
| link learned | 2.3 |
| also right for a test question | 1.0 |
| missing there today | 0.3 |
| now in its top 20 | 0 |

**The biggest drop is the teacher:** 28 to 2.3. For "asked again" the last steps are 1.7, 0.7 and 0.3.

**Where the 131 missing chunks are after learning** (new questions):
| stage | chunks |
|---|---|
| no link from this question (learning) | 102.7 |
| link learned, but not in the SNN's 50 (ranking) | 11.3 |
| in the SNN's 50, below place 20 (ranking) | 1.3 |
| in the SNN's top 20, lost in the merge | 6.0 |
| now in the top 20 | 9.7 |

**Wrong +1:** on new candidates 18 of 42 (43%), against 73% in the earlier exploration test. But there were very few of them. Over all +1: 32% wrong for IDEA, 28% for NO-REWRITE. (Each question counts once per test group and seed.)

### 6. Ten examples (new questions; place in the merged list for the three seeds, today -> IDEA)
**Worse**
1. "How does Melanie prioritize self-care?" The turn about "me-time each day": 16, 17, 17 -> 34, 35, 35.
2. "What did Melanie and her family do while camping?" Exploring, marshmallows, a hike: 15, 14, 19 -> 30, 29, 28.
3. "When did Melanie go camping in June?" The same turn: 11, 12, 11 -> 23, 21, 20.
4. "What did Caroline research?" "Researching adoption agencies": 15, 9, 15 -> 70, 21, 10.
5. "What is Caroline excited about in the adoption process?" "I'm thrilled to make a family": 19, 21, 18 -> 33, 35, 33.

**Better**
1. "Who supports Caroline when she has a negative experience?" The turn about a bad experience on a hike: 47, 48, 24 -> 4, 4, 3.
2. "Would Caroline be considered religious?" The same turn: 33, 36, 31 -> 3, 4, 3. Another right chunk of this question fell from 11, 15, 8 to 44, 10, 14.
3. "Which cities has Jon visited?" The trip to Rome: 23, 21, 20 -> 15, 13, 14.
4. "What is Jon's favorite style of dance?" "Contemporary is my top pick": 21, 25, 21 -> 18, 25, 19.
5. "What painting did Melanie show to Caroline on October 13, 2023?": 12, 27, 10 -> 19, 15, 15.

### 7. Why it failed
**Facts**
- **The teacher does not recognise what the rewrites find.** About 32 missing right chunks per seed were in front of the teacher. Read against the original question, only about 2 of them stand out enough for a +1. They are "missing" because they look unlike the question, and the teacher reads the same words.
- **Learning gives many more -1 than +1:** 3 against about 0.6 per question. The fitted -1 limit blocks almost nothing, so nearly every question punishes its three lowest chunks.
- **The -1 hits other questions.** Of the 14 right chunks that IDEA lost per seed, about 13 had received a -1 from another question; 1 of these also had a +1. (Counted by the manager with `review/why_manager.py`, not checked by the reviewer.) A chunk that is wrong for one question about Melanie is right for the next one, and both share words such as her name.
- **The rewrites blur the search:** they push out 11 right chunks and bring 5.
- **With perfect rewards the links do work** when the same thing is asked again: +.053, 40 new right chunks and 3 lost. For new questions even perfect rewards give only +.006.

**Guesses**
- A question is not only short of the right words. The missing chunk often holds only a hint, so other words for the question do not come closer to it.
- With fewer or weaker -1, IDEA would probably come close to zero, not above it.

### 8. What would have to change
1. **A teacher that understands hints**, for example an LLM that reads the question and the chunk together. This is the main limit, now seen for the third time.
2. **A softer -1**, only for chunks that are clearly bad, or none at all.
3. **The right use:** facts that are asked again. For new questions there is little to gain even with perfect rewards.

Is it worth trying? More rewrites: no. A better teacher for questions that come back: possibly, because the +.053 shows real room there. That would be a new experiment with its own rules.

### 9. Against my expectations
| guess | result |
|---|---|
| second try: leaks in 2 to 6 of 80 | 2, right |
| rewrites bring in 20 to 35 chunks | 28, right |
| about half also needed by another question | 13 of 28, right |
| REWRITE-AT-QUERY -.01 to +.01 | -.012, a little worse |
| 30 to 45 marked questions | 21, fewer |
| 65% wrong +1 on new candidates | 43%, better, but very few |
| IDEA, new questions, -.01 to +.01 | -.012, just outside |
| **IDEA, asked again, +.02 to +.05** | **-.009, wrong** |

### 10. How the step was run
- Lambda: 3 of 3 jobs, one at a time, about 3, 3 and 5 minutes; the log is in `results/ideas/step3/RUNS.md`. gte_mb gave the same scores there as in our cache (500 pairs, largest difference 0.000005).
- Search time stays the same (SNN about 1 ms per question). The LLM and the teacher worked before the test, not during it.
- All +1 rewards with their BM25, dense and SNN ranks are in `results/ideas/step3/try2/plus_rewards.csv` for Step 5.
- **The reviewers were blind.** Each was a new, empty session that got only text: the two judges got the judging rules without the limits; the final reviewer got the frozen rules, code and results, not our conversation. The final reviewer had no tools, because the computer's safety check blocked a session with its own rights. It wrote its own recount script; the manager read it and ran it: **all numbers agree.**
- Two clock times inside my notes of open points are a few minutes late: CLARIFICATIONS.md says 17:25 and 17:30, the file is from 17:25:55; CLARIFICATIONS_TRY2.md says 17:55, the file is from 17:51:26. By file time both came before the results they concern.

## Part C. The final reviewer's report, unedited

*The recount script and its output: `results/ideas/step3/try2/review/recount.py` and `recount_output.txt`. The report was written before the script was run.*

REPORT

**Serious or worth stating next to the result**
1. I found no error in the code that would change the verdict. I have read the code but run nothing.
2. HARMFUL is a word about size, not proof. IDEA is -.0123 with interval [-.0251, -.0004] but p = .057. The harness gives HARMFUL below -.01 without a significance test. The master file is not in my text, so I can only check this word against `harness.verdict`.
3. The whole loss comes from conversation 0 (.818 to .781), where the setting "gain 1, x1" was chosen. Conversations 1 and 2 rise slightly. With "gain 0.1, x1" everywhere, IDEA is at .8147 against .8156. No IDEA setting beats today, so "no benefit" is safe, but "harms" is less so.
4. The main test could hardly test the idea. Only 2 chunks (.003) for new questions need a rewrite; the other .055 of the ceiling exists without rewrites. This was written down before learning.
5. T_NEG does nothing. It came out at 4.2 to 5.5, so almost every question gives three -1 (2.99) against 0.5 to 0.75 +1. This follows the rules, but "-1" then means "lowest three", not "bad", and may explain part of the loss.
6. Not done: hit@1 and recall@5 after A0+A3, which section 7 asks for. 4,510 scores are missing, and the three jobs are used up. This cannot rescue IDEA, but ORACLE's "PASSED so far" stays open.

**Leaks**
7. Small indirect leak, allowed by the rules: thresholds use right chunks from all three conversations. The left-out conversation therefore slightly affects the rewards, and so the settings chosen for it.
8. Thresholds never use the tested group. Test questions are asked before they are learned. Same-text questions share a group. Real answers are used only to mark questions.
9. The second prompt was written after the first leak check. Its new examples (feeling, use, yes-or-no) copy question types, but the content is invented. The new check used 80 other questions.
10. Today's settings, R = 2 and the learning gains come from earlier tuning, apparently on these same conversations. All results are tuning results.

**Information given to the systems**
11. IDEA: correct. Rewrites 1-4 affect only the judged set and +1; learning uses the original words; keywords appear only in the second test.
12. NO-REWRITE: correct. Its judged set, z values, +1 and thresholds use only the original question.
13. PLAIN: correct. It uses IDEA's +1 only, without the test group in the main test. In BM25's place it has no SNN and starts at .789, so IDEA - PLAIN also measures the missing SNN.

**Smaller points**
14. CLARIFICATIONS_TRY2 point 1 (rewrites or neurons "help" only if also true without marked questions) is not joined in the code. Both answers are "false", so nothing changes.
15. Ceiling point 2 also counts another question with the same text as "another question".

**Hashes and times**
16. All hashes shown for the frozen files match. Second rules 17:38:28, rewrites 17:44:33, ceiling 17:49:59, teacher scores 18:31:09, result 18:36:01. Both code files are older than the ceiling and were not changed later.
17. Clock times inside the texts are unreliable. CLARIFICATIONS.md says "added at 17:30", but the file is from 17:25:55; the second one says 17:55, but is from 17:51:26. By file time, both came before the results they concern.
18. File times can be changed and there is no outside time stamp. FROZEN_3.json and JUDGE_3.md are missing from the time list.
19. Not shown, so not checked: the rewrite and scoring jobs, run_judges.py (empty sessions), step4.split, bench_data, bonus_test, step1_fields.

**Memory check and verdict words**
20. The memory check follows section 3: 21 marked questions, same settings, (a) reported everywhere. IDEA gains .01 in neither test (-.0123, -.0086), so skipping (b) is right. Without marked questions IDEA is at -.0119, so the finding stays.
21. The check is weak by design: it misses synonyms, one-digit numbers and yes/no answers.
22. REWRITE-AT-QUERY: HARMFUL (-.0117, p .027). Second test: NO GAIN SHOWN. "Rewrites help" and "neurons help": both no. All follow from the harness.
23. The task names the saved lists `learn_IDEA_...`, but the code writes `learn2_IDEA_...`. My script accepts both and checks the groups stored inside.

VERDICT BEFORE THE RECOUNT: rules kept in all that decides, no leak that could flatter IDEA; HARMFUL follows from the words, but should be reported as "no gain, loss not significant (p = .057)", with hit@1 open.

The script below has not been run.
