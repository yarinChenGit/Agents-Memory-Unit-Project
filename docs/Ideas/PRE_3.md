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
