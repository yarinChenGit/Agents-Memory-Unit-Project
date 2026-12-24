# Fair LIMIT test: the same clues, with and without neurons

*Rule written 24 December 2026, before any code or result of this test. Approved by the user. An independent reviewer checked the rule first (`docs/REVIEW_LIMIT_FAIR_RULE.md`); all its required changes are in.*

## Why again

Last night the SNN beat a plain phrase search in the merge (+0.090 recall@2, `docs/NIGHT_EXPERIMENTS_RESULTS.md`). That was not fair: the plain search had no cut-off, counted single words fully and did not see the embedding. This test gives the plain search **exactly the same clues with the same weights**. Only the neurons are removed.

## What the SNN uses on LIMIT today (from `snn_memory.py` and `tuning/limit.json`)

| clue | how the SNN weighs it | the plain search |
|---|---|---|
| phrases and single words from `entities()` | phrase 1.0, its single words 0.5, in the question and in the chunk | the same |
| rare names count more | the SNN's own rarity formula; the question's weights are scaled to sum 1 | the same |
| name part in total | times 0.01 | the same |
| embedding | sparse code of the centred embedding in 65,536 neurons, 1,024 active | **no neurons:** the plain cosine of the same centred embeddings, negative values set to 0 |
| topic clusters | weight 0 | not used |
| learned words | none | none |
| firing threshold | keeps chunks whose input is above 30% of the best chunk's input | the same cut: score above 30% of the best score |
| order and length | strongest input fires first; at most 100; equal input: smaller chunk number | highest score first; at most 100; the same tie rule |

- Rarity: ln(1 + (N - df + 0.5)/(df + 0.5)), used once, on the question side. Names that are not in the memory are dropped before the weights are scaled to sum 1.
- No length scaling and no scaling per group (both are off in today's settings). The embedding gain is 1.0; s takes its place.
- The cut is strict: score / best score > 0.3.
- A question with no known name: the name part is 0 and the score is s x cosine, with the same cut.
- The mean for centring is the mean of all 50,000 chunk embeddings, as in the SNN.

**Weight of the embedding part.** Cosine and neuron overlap have different scales, so one factor s puts the cosine on the scale of the neurons: the least-squares slope through zero of the SNN's embedding input on the cosine (negative values set to 0), over the 200 queries and 2,000 random chunks (fixed seed), separately for each SNN seed. No right answers are used, and s is not tuned. The same 2,000 chunks are used for all queries and seeds. s is computed and saved before any recall. The relation is curved and random chunks are mostly unlike the question, so s is approximate. P with s/3 and with 3s is also reported; it decides nothing. If either would give another row of the decision table, this is said next to the verdict. s is borrowed from the SNN: a real system without neurons would need its own way to set it.

So: `score = 0.01 * names + s * max(0, cosine)`.

**What to expect:** the name part of the SNN is itself a weighted sum, and firing order is the order of that sum. So the name part is the same in both by construction. The only real difference left is neurons against a plain cosine for the embedding part. A tie is nearly built in. With today's settings the embedding part is at most 1/1024 = 0.00098, while a full name match gives several times more. The embedding mostly orders chunks whose names match about equally, and decides alone only when a question has no known name. So a tie confirms that the LIMIT gain is a weighted name match with a cut. It is not a surprise, and not evidence about neurons in general.

## Data and systems

- The **200 tuning queries** of full LIMIT (50,000 documents). No reranker, no live pairs. The 800 report queries are not used.
- BM25 and dense: today's lists. Merge: today's RRF (weights 1, 1 and 2, k = 60).
- **S** = BM25 + dense + SNN (today). **P** = BM25 + dense + plain search with the same clues. SNN seeds 1-3, averaged per query; P is computed once per seed, because s differs.
- **Main measure:** recall@2.

## Decision rule

Comparison 1, S - P in the merge, decides: 95% interval from 5,000 resamples by query, sign-flip p. Comparison 2, SNN alone - plain search alone, is only described, so no correction is needed. Run once; no change after the result; saved to a new file.

| result of comparison 1 (S - P) | conclusion |
|---|---|
| upper end of the interval below +0.02 | **The neurons are not needed for the LIMIT gain, within 2 points.** |
| lower end above 0, p < .05, and upper end +0.02 or more | **The neuron version does better than this plain version** on these queries. Needs a new test on other queries |
| anything else | unclear |

Limits are strict and unrounded. If the first row applies and the lower end is above 0, we say: a real but very small gain. If the interval is entirely below 0, we say: the plain version is better.

The name part is the same sum in both systems, so this test compares only two ways of using the embedding: the sparse neuron code and a plain cosine. Row 1 does not show that neurons are useless elsewhere. Row 2 does not show that neurons are necessary: the neuron code is also a curved function of the cosine, and a plain curved formula might do the same.

## Reported, decides nothing

- **P without the cut**, and **P with names only** (no embedding, with the cut): which clue matters.
- Last night's phrase search and BM25 alone, from the saved results.
- List lengths; how many queries have the same first two chunks and the same whole list; the value of s; ties at place 2; how many queries differ in recall; how many questions have no known name. Names only will have many real ties, so not much should be read into it.

## Limits known in advance

- Today's settings were tuned with the SNN on these same queries. This favours the SNN, above all the 0.3 cut, the 0.01 and the merge weight 2.
- S has 0.988 in the merge, so P can be better by at most about 0.012, while S can be better by much more. If both are near the top, the test cannot tell them apart. 0.02 equals 4 of 200 queries fully lost, or 8 queries losing one of their two right chunks.
- The result covers LIMIT only, where questions name the thing they ask for.

## Checks before the run

- The name part, computed without the SNN class, equals the SNN's name input for all chunks and all 200 queries (relative difference below 1e-9).
- **Swap test:** the plain search's own code, given the SNN's embedding input in place of s x cosine, returns exactly the SNN's list for all 200 queries and seeds 1-3. This proves that only one thing differs.
- The centred embeddings equal the SNN's own (`_norm`), difference below 1e-9.
- S equals the saved lists: today's system (top 2, seed 1), and the SNN and merged lists in `results/night/exp1.json` for seeds 1-3.
- If a check fails, the test stops before any recall of P is computed.
- Only the 200 tuning queries are loaded with right answers.

## Results
*Not run yet.*
