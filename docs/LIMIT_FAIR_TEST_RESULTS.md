# Fair LIMIT test: results

*24 December 2026. Rule: `docs/LIMIT_FAIR_TEST.md`, final before the code. The test ran once. **200 tuning queries** of full LIMIT (50,000 documents), no reranker. The 800 report queries were not used. Reviewed: result confirmed, wording made more careful by the manager (`docs/REVIEW_LIMIT_FAIR_TEST.md`).*

## Short answer

**"The neurons are not needed for the LIMIT gain, within 2 points."** (the rule's words)

- A plain search with the same clues, weights and cut gives **the same recall on every one of the 200 queries**.
- What helps on LIMIT is a **name match with a cut-off**. Neither needs neurons. Whether the weights matter was not tested.
- The name match alone finds both right chunks for all 200 queries (1.000). Merging it with BM25 and dense *lowers* this to 0.988.
- This was expected: the name part is the same sum in both systems, and the rule said that a tie was nearly built in.

## Systems

Recall@2, mean of SNN seeds 1-3. "Merged" = with BM25 + dense.

| third search | merged | alone |
|---|---|---|
| **S: SNN** (today) | **0.988** | 1.000 |
| **P: plain search, same clues** | **0.988** | 1.000 |

**Reported, decides nothing**

| system | merged | alone |
|---|---|---|
| P with s/3 | 0.988 | 1.000 |
| P with 3s | 0.983 | 1.000 |
| P without the cut | 0.840 | 1.000 |
| P with names only (no embedding) | 0.990 | 1.000 |
| last night's phrase search | 0.898 | 0.990 |
| BM25 + dense, no third search | 0.428 | - |
| BM25 alone | - | 0.933 |
| dense alone (added to explain BM25 + dense; not in the rule) | - | 0.003 |

## Comparisons

| | difference | 95% interval | p | better / worse |
|---|---|---|---|---|
| **1. S - P, merged (decides)** | **0.000** | 0.000 to 0.000 | 1.00 | 0 / 0 |
| 2. S - P, alone (described) | 0.000 | 0.000 to 0.000 | 1.00 | 0 / 0 |

- The interval has no width because no query differs. That does not mean the result is certain: up to about 1.5% of similar queries could still differ.
- With s/3 the difference is 0.000. With 3s it is +0.005 (0.000 to +0.015), from one query. Both give the same row of the decision table.

## Which clue matters?

- **The cut:** without it, the merge falls from 0.988 to 0.840. Weak matches then get votes. So last night's explanation holds for this search: the short list matters in the merge. (Last night's search without weights and without a cut had 0.898. The two differ in several ways, so this says nothing about the weights.)
- **The names:** names alone do as well as the full plain search. The embedding part adds nothing visible here. This version takes no number from the SNN's embedding part and still gets 0.990.
- **Not the embedding:** dense alone finds almost nothing on LIMIT. Added to BM25 at equal weight, it pulls recall down from 0.933 to 0.428. So about 90% of the "gain" over BM25 + dense is repair of that damage, before reranking. Over **BM25 alone**, today's system gains 0.055 (0.988 against 0.933; the reviewer's interval: 0.025 to 0.090).

LIMIT makes this easy: for 195 of the 200 queries, the full name in the question is in exactly 2 documents, and there are 2 right ones per query. The third chunk scores at most 0.51 of the best, so nearly any sensible name score gives the same first two.

## How similar are the two lists? (seeds 1 / 2 / 3)

| | queries of 200 |
|---|---|
| same first two chunks, any order | 200 / 200 / 200 |
| same first two chunks, same order | 166 / 170 / 164 |
| same whole list, same order | 165 / 169 / 163 |
| same whole list, any order | 199 / 199 / 199 |
| merged recall differs | 0 / 0 / 0 |

- List length: exactly 2 chunks for 194 queries in both, and 100 for one query ("Video game music").
- The order of the two right chunks often changes, because only the embedding part separates them. Recall@2 does not see this.
- The merged top 2 differs in one or two queries, depending on the seed ("Video game music" and "Sewing"), but with equal recall.
- Five queries lose one right chunk in both systems: Risk, Video game music, Sewing, Socks, Tumbling.
- Questions without a known name: **none**. So the case where the embedding decides alone was never tested.
- Ties at place 2: none in the SNN or in any plain version.
- s = 0.000194 / 0.000193 / 0.000194.

## What it shows, and what it does not

- **Shows:** on these queries, the LIMIT gain comes from the name match together with the cut. A plain formula gives it too.
- **Does not show** that neurons are useless elsewhere. This test compares only two ways of using the embedding, on data where the embedding hardly matters.
- **Does not show** that the systems are equal on other data. LIMIT questions always name the thing they ask for. Real questions often do not.
- Both systems are close to the top score, so a small difference could hardly be seen.
- The settings (0.01, the 0.3 cut, merge weight 2) were tuned with the SNN on these same queries. The factor s was taken from the SNN: a real system without neurons would need its own way to set it.
- Last night's result (SNN +0.090 over a plain phrase search) stays true for that search. It was not a fair comparison: that search had no cut and counted single words fully.

## Checks

All were passed before any recall was computed:

| check | result |
|---|---|
| name part equals the SNN's, all chunks and queries | difference 0 |
| swap test: plain code with the SNN's embedding input gives the SNN's lists | 0 of 600 lists differ |
| centred embeddings equal the SNN's | largest difference 4e-17 |
| BM25, dense, SNN and merged lists equal the saved ones | 0 differ |

- **One code fix, before any recall was computed on LIMIT.** After the first round of checks, a trial of `run` on invented data crashed: a number could not be saved to the file. One line was changed (a type conversion). All checks were then repeated with the new code and gave identical values. The first round is kept in `check_before_fix.json`.
- **After the run:** separate code rebuilt the merged lists, recall and the decision from the saved lists, and rebuilt all 600 lists of P from the raw data (importing only `entities()`). Everything is the same.
- **Review:** an independent reviewer rebuilt the plain search from the raw documents and got the same lists and recall. The SNN itself was not rebuilt.

Files: `hybrid_memory/limit_fair.py`, `results/limit_fair/result.json` (with lists and values per query), `check.json`, `check_before_fix.json`.
