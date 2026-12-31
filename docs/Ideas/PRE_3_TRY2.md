# Step 3, second try: what changes

## Fixed before Lambda job 2 (24 December 2026)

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
