# Step 4: two-step recall

## Part A. Fixed before any Step 4 code or run (24 December 2026)

*Exact copy: `docs/ideas/PRE_4.md`; its hash is in `results/ideas/FROZEN_4.json`.*

**Question.** If the first chunks that are found send their own names, topics and words back as extra input, does a second search find more right chunks?

**Data.** LoCoMo conversations 0-2, one memory per conversation, 383 questions, 519 right chunks (130 of them missing today). SNN seeds 1-3, `PYTHONHASHSEED=1`, harness and R = 2 from Step 0. Pooled only if the idea passes.

### 1. What the code really has (facts looked up before these rules; no right chunks were used)
- Names: 273 / 212 / 241 per conversation. They include capitalised words from sentence starts ("Good", "Sorry", "What's").
- Topics: 16 / 16 / 26 per conversation, 3 per chunk. **Every topic is in more than 5% of the chunks**, so the step file's 5% rule removes all of them.
- Learned word features: none. They only appear when learning is on, and it is off in today's system.

**So there are two versions. The user decides which one counts, before any result of IDEA or PLAIN exists.**
- **Version A, to the letter:** today's names and topics, 5% rule. In practice names only.
- **Version B, repaired:** names as today; finer topics (one prototype per 5 chunks instead of 25, same code otherwise); and a feature for every content word of a chunk (`content_words`, weight 1), fixed when the chunk is stored. The 5% rule holds for all three.

### 2. Features
- A feature of a chunk: a name (weight 1, single word of a longer name 0.5), a topic (weight = cosine, as stored), in version B also a word (weight 1).
- The question's features are found by the same code. Topics of the question: its 3 nearest.
- Rarity: idf = ln(1 + (M - n + 0.5) / (n + 0.5)), M = chunks of this memory, n = chunks with the feature.
- In B a word that is also a name in the same chunk counts once, as the name.

### 3. Ceiling check, first
For each of the 130 missing right chunks and each seed in which it is missing: the first 3 chunks of today's merged list (x1) are the seeds.
1. Does the right chunk share a feature with a seed that the question does not have, and that is in at most 5% of the chunks?
2. Add exactly one such feature, in the way of section 4 with K = 3 and lambda 0.6 (the strongest setting tested). Does the right chunk reach the merged top 20, with x1 or with 2 reserved places? The best shared feature counts.

- **Ceiling** = gain in recall@20 if all chunks of (2) were found and nothing were lost; a mean over the seeds. It is worked out for A and for B. **A version below 0.02 has NO ROOM. If both are below, the step ends.**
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

**Extra checks, reported only:** wrong seeds (questions whose seeds hold a right chunk against the others); perfect seeds (for every missing right chunk of a question with two or more: up to 3 of its other right chunks as seeds, with the settings already chosen); seconds per question; drift (share of the top 20 that changed; do the new chunks have the same speaker, a name or a topic in common with the question); why it failed (no shared feature, the shared feature too common, wrong seeds); the 10 features that helped most and the 10 that did most harm; and the comparison with last night's chunk links (same questions fixed or others; those were tested in the pooled memory). The version that does not count is not run.

### 7. What I expect (guesses)
- Ceiling: A around 0.02, B 0.04 to 0.07; clearly higher for questions with two or more right chunks. Many wrong chunks could be lifted just as easily.
- IDEA between -0.01 and +0.01: NO GAIN SHOWN. lambda 0.1 or 0.3 is chosen; K = 3 brings in more wrong chunks than right ones.
- PLAIN does about the same.
- Perfect seeds help clearly more than real ones.
