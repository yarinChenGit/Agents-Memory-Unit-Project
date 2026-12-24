*Review of the rule by an independent agent, before any code or result, 24 December 2026, saved word for word by the manager.*

**Verdict on `docs/LIMIT_FAIR_TEST.md`: READY AFTER THE LISTED CHANGES.** The clue table is essentially true to the code, and I found no missing clue. The factor s is fair and uses no gold. What needs fixing is one gap in the decision rule, wording that allows over-claiming, one wrong "known limit", and stronger pre-run checks.

I read the code and ran one small script on invented vectors and text. No recall, no system comparison, no LIMIT data.

## Clue table against the code

| line | true? |
|---|---|
| phrase 1.0, single words 0.5, on both sides | Yes. A shared single word counts 0.5 x 0.5 |
| rarity, sum 1 | Yes. `idf = ln(1 + (N - df + 0.5)/(df + 0.5))`, applied **once, on the question side only**. Names not in the memory are dropped **before** scaling to sum 1. The document does not say either |
| length and group scaling | `ent_norm_power` 0 and `group_norm` false, so neither is used. Not stated |
| names x 0.01 | Yes. The embedding gain is 1.0 (not stated) |
| topics, learned words | Yes, both contribute 0 |
| threshold | Yes, strict: `input / best > 0.3`. It is only a relative cut, so giving it to the plain search is right |
| top 100, ties to the smaller chunk number | Yes |
| question with no known name | Not stated. The score is then the embedding only, and s cancels out |

On invented text, my own name formula equalled the SNN's name input exactly (difference 0), including a question with an unknown name.

## The factor s
- **Fair enough:** one number per seed, no gold, not tuned.
- **But one straight line does not fit well.** Neuron input is curved in the cosine. On invented vectors, input / cosine was:

| cosine | 0.05 | 0.2 | 0.5 | 0.8 |
|---|---|---|---|---|
| ratio (x 1e-4) | 2.4 | 1.3 | 2.0 | 3.2 |

- 2,000 random chunks are mostly low-cosine, so they do not represent the similar chunks. The fitted slope was 1.5 to 2.1e-4, depending on the spread of the cosines. At high cosine that is too small.
- **It probably matters little.** A full name match gives about 0.008, so the cut is near 0.0025. The embedding part can never exceed 1/1024 = 0.00098. So when a name matches fully, a chunk cannot pass the cut on the embedding alone. For chunks with equal names, any s above 0 gives the same order. s matters only for nearly equal names or chunks near the cut. A sensitivity report covers this.

## Required changes

**1. Decision table: close the gap.** An interval such as -0.05 to +0.01 is now "unclear", although it rules out a gain of 2 points. That tilts the rule towards the neurons. Replace the table and the sentence below it with:

> | result of comparison 1 (S - P) | conclusion |
> |---|---|
> | upper end of the interval below +0.02 | **The neurons are not needed for the LIMIT gain, within 2 points.** |
> | lower end above 0, corrected p < .05, and upper end +0.02 or more | **The neuron version does better than this plain version** on these queries. Needs a new test on other queries |
> | anything else | unclear |
>
> Limits are strict and unrounded. If the first row applies and the lower end is above 0, we say: a real but very small gain. If the interval is entirely below 0, we say: the plain version is better.

**2. Say what each result can mean.** Add after the table:

> The name part is the same sum in both systems, so this test compares only two ways of using the embedding: the sparse neuron code and a plain cosine. Row 1 does not show that neurons are useless elsewhere. Row 2 does not show that neurons are necessary: the neuron code is also a curved function of the cosine, and a plain curved formula might do the same.

**3. "What to expect": be more honest.** Replace "A tie is therefore the likely result, and it would be an answer." with:

> A tie is nearly built in. With today's settings the embedding part is at most 1/1024 = 0.00098, while a full name match gives several times more. The embedding mostly orders chunks whose names match about equally, and decides alone only when a question has no known name. So a tie confirms that the LIMIT gain is a weighted name match with a cut. It is not a surprise, and not evidence about neurons in general.

**4. Correct the ceiling limit.** The current line is the wrong way round. A ceiling for S limits how much *P* can win, not how much S can win. Replace the second bullet with:

> S has 0.988 in the merge, so P can be better by at most about 0.012, while S can be better by much more. If both are near the top, the test cannot tell them apart. 0.02 equals 4 of 200 queries fully lost, or 8 queries losing one of their two right chunks.

0.02 is then sensible. It is also the margin of last night's rule.

**5. Complete the clue table.** Add:

> - Rarity: ln(1 + (N - df + 0.5)/(df + 0.5)), used once, on the question side. Names that are not in the memory are dropped before the weights are scaled to sum 1.
> - No length scaling and no scaling per group (both are off in today's settings). The embedding gain is 1.0; s takes its place.
> - The cut is strict: score / best score > 0.3.
> - A question with no known name: the name part is 0 and the score is s x cosine, with the same cut.
> - The mean for centring is the mean of all 50,000 chunk embeddings, as in the SNN.

**6. Factor s: say its weakness and report sensitivity.** Add:

> The same 2,000 chunks are used for all queries and seeds. s is computed and saved before any recall. The relation is curved and random chunks are mostly unlike the question, so s is approximate. P with s/3 and with 3s is also reported; it decides nothing. If either would give another row of the table, this is said next to the verdict.

**7. Stronger checks before the run.** Replace the first two checks with:

> - The name part, computed without the SNN class, equals the SNN's name input for all chunks and all 200 queries (relative difference below 1e-9).
> - **Swap test:** the plain search's own code, given the SNN's embedding input in place of s x cosine, returns exactly the SNN's list for all 200 queries and seeds 1-3. This proves that only one thing differs.
> - The centred embeddings equal the SNN's own (`_norm`), difference below 1e-9.
> - S equals the saved lists: today's system (top 2, seed 1), and the SNN and merged lists in `results/night/exp1.json` for seeds 1-3.
> - If a check fails, the test stops before any recall of P is computed.

## Optional remarks
- **Holm:** only comparison 1 decides, so no correction is needed. Comparison 2 is near the ceiling, so its p will probably be large and Holm would double p for comparison 1. That makes row 2 slightly harder to reach. Cleaner: "Comparison 1 uses its raw p; comparison 2 is descriptive." If you keep Holm, say it is deliberately strict.
- **No differing queries:** the interval becomes [0, 0], which looks too certain. Report the number of differing queries. With 0 of 200, up to about 1.5% of queries could still differ, which stays inside 0.02.
- **Names only will have many real ties,** and the smaller chunk number then decides. Last night's rule used a fixed random order for new lists. Report the ties, and do not read much into that row.
- **Report how many questions have no known name.** Those are the only ones where the embedding decides everything.
- **Say that s is borrowed from the SNN.** A real system without neurons would need its own way to set it.
- **"This favours the SNN" is right.** Name in particular the 0.3 cut, the 0.01 and the merge weight 2.
- **Add "Run once; no change after the result; saved to a new file."**

## Not checked
- The real size of s, the real cosines, and how often names tie on LIMIT. My numbers come from random vectors and five invented sentences.
- Whether the saved seed 1-3 lists can be reproduced today.
- No test code exists yet, so only the rule was reviewed. The code should be checked against the swap test before the run.

I changed nothing in the project. My only file is `C:\Users\YarinChen2\AppData\Local\Temp\claude\s\253206812332\scratchpad\review_rule\sim.py`.
