# Step 6: order of events

## Part A. Question count and ceiling check, fixed before any count (24 December 2026)

*Exact copy: `docs/ideas/PRE_6.md`; its hash is in `results/ideas/FROZEN_6.json`. Known before: only Step 0's counts of single cue words (why 15 questions, after 7, before 4, next 0). If there is room, the rules for the test itself are frozen in a second file before the first test run.*

**Data.** LoCoMo conversations 0-2, one memory per conversation, 383 questions, 519 right chunks, 130 missing today. SNN seeds 1-3, `PYTHONHASHSEED=1`, harness of Step 0.

### 1. The word rule
Whole words, capitals ignored. Only the listed words and their simple endings.

| kind | cue words | expected side |
|---|---|---|
| **Why** | why, because, reason(s), what made, what led to, motivate(s/d), inspire(s/d) | earlier |
| **Before** | before, prior to, until, earlier, used to | earlier |
| **After** | after, then, next, since, following, later, result(s/ed), end(s/ed) up | later |
| **None** | everything else, and every question that begins with "When" | links stay off |

If several match: Why first, otherwise the cue that comes first in the question. "Begins with When" is stronger than every cue; how many such questions also hold a cue is reported.

Shown: the number of each kind and 5 examples of each. A fresh reviewer checks 40 questions (default_rng(1)): up to 30 order questions, the rest from None. For each: is the kind right? Does the question really ask about order or a reason?

### 2. Limits
- **Fewer than 30 order questions (After + Before + Why, by the word rule): NOT TESTABLE.** The number that really ask about order, from the reviewer, is shown next to it.
- **Ceiling below 0.02 over all 383 questions:** NOT TESTABLE if it is at least 0.05 within the order questions, otherwise NO ROOM.
- The ceiling check is done in every case, so that the "why" file can say how much room there is.

### 3. Links (as in the step file)
- Within a session: chunk i to each of the next 5 turns.
- Between sessions: chunk i to the first chunk in any later session that shares a name **and** a topic with it. Name: the names of `entities`, cleaned as in Step 4 (dropped if also written small in that conversation), speakers' names included. Topic: one of the 3 topics that the SNN stores for each chunk (today's 16-26 topics).
- Forward = in this direction. Backward = the same links read the other way.

### 4. Ceiling
For every order question and every right chunk that is missing from today's merged top 20 (at least 2 of 3 seeds; counted for the seeds in which it is missing):
- **Reached** = a link in the expected direction leads to it from one of the first 3 chunks of today's merged list. **These are the real first 3 chunks, right or wrong.** No perfect starting point is assumed.
- **Ceiling** = gain in recall@20 if all reached chunks were found and nothing were lost.

Reported, decides nothing:
1. The same within a session and between sessions apart, and for each kind of question.
2. **Wrong starting chunks:** how often one of the first 3 chunks is a right chunk of the question; and, by the reviewer reading them, how often one of them is about the event that the question starts from. The ceiling through such starting chunks only.
3. **Perfect starting chunks:** the ceiling if the starting chunks were the other right chunks of the question (questions with two or more).
4. **Luck:** how many random wrong chunks outside the top 20 are reached in the same way (20 for each missing right chunk, default_rng(1)).
5. All questions apart for one and for two or more right chunks.

### 5. Does the direction carry information?
For all order questions and all right chunks that are not among the first 3 chunks: on which side of the first 3 chunks do they lie? Counted within 5 turns in the same session, through links between sessions, and in the whole conversation (earlier or later). Expected side against opposite side, with a two-sided binomial test. The same for the questions of kind None (as if "later" were expected). If it is about half and half, direction carries no information here.

### 6. If the step ends here
The "why" file, the scoreboard line, and up to three public benchmarks with many before, after and why questions about long conversations (size and licence; nothing is downloaded).

### 7. What I expect (guesses)
- 30 to 45 order questions by the word rule; fewer than 30 that really ask about order.
- 8 to 15 missing right chunks among them, 2 to 5 of them reached: ceiling .005 to .012. NOT TESTABLE or NO ROOM.
- Direction: about half and half, because the first chunks are often just about the same subject.
- Most "why" questions are answered by one chunk that gives the reason itself.

---

## Part B. Result (24 December 2026): the step ends at the ceiling check

Code: `hybrid_memory/ideas/order.py`, `step6.py`, `test_step6.py` (69 tests pass). Numbers: `results/ideas/step6/`. No links were put into the SNN and no recall was measured.

### 1. What we tried
Links with a direction, from what was said earlier to what was said later, used only for questions about order or reasons. Before building it we counted these questions and asked how much such links could bring.

### 2. Verdict: NOT TESTABLE on LoCoMo, borderline with NO ROOM

| | value | limit |
|---|---|---|
| order questions by the word rule | 35 of 383 (Why 23, Before 5, After 7) | 30 |
| of them really about order or a reason (reviewer) | 29, six of them weak | - |
| right chunks missing in these questions | 5 of 37 | - |
| reached by a link from the first 3 chunks | 3 of 5 | - |
| **ceiling over all 383 questions** | **.005** | .02 |
| ceiling within the 35 questions | .057 [0, .129] | .05 |
| **if all 5 missing chunks were found by any means** | **.010** | .02 |

- **Stopping is firm:** even a perfect method for these questions gains only .010.
- **The word is not firm:** .057 is worth two questions. With one reached chunk less it is .044 or lower, which is NO ROOM. Two other fair readings of the links also give .043. The frozen reading counts.
- This says nothing about whether the idea works on data with more such questions.

### 3. Ceiling in parts

| | reached | over 383 | within the group |
|---|---|---|---|
| within a session / between sessions | 2 / 1 | .004 / .001 | .043 / .014 |
| Why / Before / After | 3 of 4 / 0 of 1 / none missing | .005 / 0 / 0 | .087 / 0 / 0 |
| one right chunk (33 questions) / two or more (2) | 1 of 3 / 2 of 2 | .003 / .003 | .030 / .50 |

### 4. Are the starting chunks wrong here too?
**Less than in Step 4.** The real first 3 chunks were used, right or wrong.
- They hold a right chunk in 63% of the order questions, but in at most 1 of the 5 questions that miss one.
- **But they are about the right event** in 33 of 35 questions, and in all 5 with a missing chunk (reviewer, before seeing the right chunks). For a link that is enough: it must start at the event, not at the answer. The ceiling through such chunks only is the same.
- With the other right chunks as starting points the ceiling is .001, because only 2 of the questions have two or more.

### 5. Does the direction carry information?
Not shown, and too few cases to say.
- Within 5 turns the right chunk lies on the expected side 5, 4 and 5 times and on the opposite side 7, 6 and 7 times (three seeds, p about .75).
- **Why** questions lean the *wrong* way: 2 against 6, 2 against 5, 3 against 6. People often name the event first and give the reason after it. The links hold the order of *telling*, not the order of *events*.
- **Luck:** links reach 9 of 15 right cases (3 chunks in three seeds) and about 2% of random chunks. Links in both directions would reach all 5. So this shows that the answer is close by, not that direction helps.

### 6. The five missing chunks

| question | right chunk | what the links do |
|---|---|---|
| Why did Jon decide to start his dance studio? | "Lost my job as a banker yesterday" | reached, 2 to 4 turns earlier |
| Why did Gina decide to start her own clothing store? | "I also lost my job at Door Dash this month" | reached between sessions, but the link rests only on the speakers' names |
| What motivated Maria and John to discuss potential solutions ...? | "My old area was hit by a nasty flood last week" | reached, 2 to 3 turns earlier. **The idea as intended** |
| What inspired Caroline's painting for the art show? | "I painted this after I visited a LGBTQ center" | **wrong side:** the very next turn after "What inspired you?" |
| What did Jean go through before meeting Maria? | "going through a divorce, losing her job" | **wrong side:** the very next turn after "How did she end up in such a situation" |

### 7. Why
**Facts**
- LoCoMo has few such questions, and today's search already finds 32 of their 37 right chunks.
- Most are answered by one chunk: 22 of 35 by a single chunk that says it all; in 8 more the event is named one or two turns away. Only 2 have two or more right chunks by the labels, and for both one of the first 3 chunks already names the job loss.
- The word rule chose a wrong kind in 6 of 35 (for example "before 10 April" is a date), and missed at least one reason question ("What sparked ...").
- For the losses at each stage: no starting chunk was off the subject and none was too far away; two of five were on the wrong side.

**A lead, not a result**
- For ordinary questions (None) the right chunk lies more often just *after* a starting chunk: 58 against 36, 60 against 33, 62 against 34 (p .03, .007, .006, not corrected for the many tests), only in questions with one right chunk. A guess at the reason: the search finds the other speaker's question, and the answer is the next turn. The link tests without direction showed no gain, so this may be small.

### 8. What would have to change
Other data. The idea needs a benchmark with many real order questions. Candidates (read from their own pages; nothing was downloaded):

| benchmark | size | order questions | right chunks labelled? | licence |
|---|---|---|---|---|
| [LongMemEval](https://github.com/xiaowu0162/LongMemEval) | 500 questions, each with about 40 sessions (S) or 500 (M) | temporal reasoning is one kind; its number was not on the pages we could read | **yes**, by turn and by session | MIT (code and [data](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)) |
| [BEAM](https://github.com/mohammadtavakoli78/BEAM) | 100 conversations, 2,000 questions, 100 K to 10 M tokens | event ordering and temporal reasoning are 2 of 10 kinds; numbers not found | not confirmed | code MIT, data CC BY-SA 4.0 |
| [TIME-Dial](https://huggingface.co/datasets/SylvainWei/TIME) | 4,716 questions | 450 Order Compare, 450 Order Reasoning, 450 Timeline | none seen | data CC BY 4.0, code not stated |

- **LongMemEval fits best:** its right turns are labelled, which recall@20 needs, and it is not built on LoCoMo.
- TIME-Dial is built partly on LoCoMo conversations. It could touch our held-out conversations, so it is not clean for us.
- None of the pages mentions "why" questions as a kind of their own.

**Is it worth it now?** Not for this idea alone. If LongMemEval is ever added for other reasons, count its order questions first.

### 9. Against my expectations
Right: 30 to 45 order questions, fewer than 30 real ones (29), ceiling .005. Wrong: I expected 8 to 15 missing chunks (it was 5), and wrong starting chunks (they are mostly about the right event).

### 10. Order of events
Rules frozen 15:36:31, word rule and links written and tested 15:39 to 15:41, first count 15:42. The word rule was not changed after the count. Nothing is in git, so file times are the only proof.

## Part C. The reviewer's report, unedited

*The review was done before Part B was written. The tests, which the reviewer did not run, were run afterwards by the manager: 69 passed.*

**REVIEW OF STEP 6 (question count and ceiling check)**

**Verdict: the numbers are right, and stopping is right. NOT TESTABLE is defensible but borderline, and must be written that way.**

**1. Blind judgements.** Both answer files are filled in and `answers` ran. I had not seen the right chunks, but your task text had already given me the headline numbers.
- The rule was applied without error. By meaning, the kind is right for 34 of the 40 questions, and 24 of the 40 really ask about order or a reason.
- Of all 35 order questions, **29 really ask**, and 6 of those are weak (q81, 113, 143, 145, 304, 366). 29 is just under the limit of 30.
- **6 only hold the word:** q124 ("used to"), q127 ("which song motivates"), q315, q364, q374 ("before" + a date), q354 ("later" that evening).
- One of the first 3 chunks is about the event in **33 of 35** (not q354, q364; weak: q306, q315). For the 5 missing chunks it is 5 of 5 (q306 weak). The ceiling through these chunks only is unchanged: .0052 / .0571.

**2. Recomputed with my own code**

| | claimed | mine | same |
|---|---|---|---|
| Why / Before / After / None | 23 / 5 / 7 / 348 | same, for all 383 questions | yes |
| right chunks, missing | 37, 5 | 37, 5 (q114, 154, 167, 306, 353) | yes |
| links within a session | 1810 / 1560 / 2835 | same | yes |
| links between sessions, 3 seeds | 397-400 / 349-355 / 639-644 | same | yes |
| ceiling over 383, within the 35 | .0052, .0571 | .0052, .0571 | yes |
| within / between sessions (over 383) | .0039 / .0013 | same | yes |
| Why; Before and After (within the kind) | .087; 0 | same | yes |
| one / two or more right chunks (within) | .030 / .50 | same | yes |
| direction, order questions, 5 turns | 5:7, 4:6, 5:7 | same | yes |
| direction, None | 58:36, 60:33, 62:34 | same (p .03, .007, .006) | yes |
| luck | 5 of 300 against 9 of 15 | same with the same draw | yes |
| rows.json: first 3 chunks and places | - | 0 differences | yes |

**3. One chunk or two?** (my reading)
- **22** are answered by one chunk that says it all.
- **8** have the answer in one chunk, but the event is only named 1-2 turns away (q81, 114, 120, 229, 306, 324, 349, 353). In 7 of these 8 the answer comes after the event was mentioned. Only q353 has the cause told earlier.
- **2** need two chunks by the labels (q154, q167), but a chunk in their first 3 already gives the job loss.
- **3** have doubtful labels: q105 (label is on the question, the answer is the next turn), q347 (reason is two turns later), q149 (the hike shows only in a photo two turns earlier). None of the three is missing.
- **Word rule:** wrong kind in 6 of 35. One missed reason question found among None (q297, "What sparked ..."). Wrong side in 7 questions (q97, 114, 120, 209, 306, 307, 349) against 5 on the expected side.

**4. The 5 missing chunks.** No starting chunk was off the subject, and none was too far away.
- q114, q306: the very next turn, but on the **other side**.
- q154, q353: linked, 2-4 turns earlier.
- q167: linked, from the first chunk of session 2 back to session 1.

**5. Problems, most important first**
1. **.0571 is very fragile.** It is 2.0 questions' worth; the limit needs 1.75. Losing any one of the 3 reached chunks gives .044 or less, so NO ROOM. The 95% interval over the 35 questions is 0 to .129. Do not write that there is "much room within the order questions".
2. **Other fair readings change the word.** q167's link rests only on the speakers' names (Gina, Jon); 88% of the links between sessions share nothing else. Without speakers' names: .0429, NO ROOM. With "nearest previous mention" (step file 6.2): also .0429. The frozen file fixed both points beforehand, so its reading counts, but say this.
3. **Better reasons for the verdict:** even if all 5 missing chunks were found by any means, the gain is **.0104** over 383, so these questions can never reach .02. And only 29 really ask.
4. **"Direction carries no information" would be too strong.** With about 12 cases the test can see almost nothing. For Why the right chunk lies more often on the *opposite* side (6:2, 5:2, 6:3). For None "later" does win, also with one vote per question (51:31, 52:28, 53:28; p .035, .010, .007), but only for questions with one right chunk (42:16; two or more 16:20). These p-values are not corrected for the many tests. Likely reason (a guess): the answer follows the other speaker's question; about half of these chunks come directly after a starting chunk. The links hold the order of *telling*, not of *events*.
5. **Luck.** 9 of 15 is 3 chunks counted in 3 seeds; 5 of 300 is 2 different chunks out of 100. The exact chance rate is 2.3%. Links in both directions reach all 5 (chance 5%), so this shows closeness, not direction.

**6. Rule frozen first? Leaks?** Both hashes match. Rules 15:36:31, code 15:39-15:41, counts 15:42. The files are not in git, so file times are the only proof. No right chunks are used in the word rule or the links.

**7. Not checked:** `test_step6.py` (read by nobody here, not run), the pooled memory, the benchmark list, the "why" file (RESULT_6.md still holds only the rules). Of the 348 None questions I judged 10 and searched the rest by pattern only.

**Suggested wording:** "NOT TESTABLE, borderline with NO ROOM: 35 questions, 29 real ones, 5 missing chunks; finding all 5 would give only .010. This says nothing about whether the idea works on data with more such questions."

I changed only `review40.json` and `starts.json`; the command wrote `starts_ceiling.json`. All three are in C:\Users\YarinChen2\OneDrive\Documents\Memory-Unit_LLM_Project\results\ideas\step6\.
