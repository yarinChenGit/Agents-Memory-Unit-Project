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
