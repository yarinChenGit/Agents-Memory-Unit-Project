*Report of an independent reviewer agent, 24 December 2026, saved word for word by the manager.*

**Review of the fair LIMIT test: `docs/LIMIT_FAIR_TEST_RESULTS.md`**

**Verdict: the result stands.** I rebuilt the plain search from the raw documents with my own code. All its lists, merges and recall values equal the saved ones. I found no neurons hidden in it, no use of the 800 report queries, and no broken rule. What needs fixing is wording: a few sentences in the results file, and the handbook.

## Findings, most serious first

### Serious: none

### Medium

**1. "Its weights" is not shown (lines 12 and 73).**
- No test changed only the weights.
- Without a cut, the new weighted search (0.840) is even below last night's unweighted one (0.898). The two also differ in other ways, so this proves nothing about the weights either way. The file does not mention the comparison.
- Suggested wording: "comes from the name match together with the cut. Whether the weights matter was not tested."

**2. The "repair" explanation is right, but only before reranking (line 49).** Recall@2:

| | tuning, 200 (recomputed) | report, 800 (from handbook 02 §2) |
|---|---|---|
| today's system - (BM25 + dense) | +0.560 | +0.547 |
| of which repair: BM25 alone - (BM25 + dense) | 0.505 (**90%**) | 0.506 (**about 92%**) |
| of which gain over BM25 alone | 0.055 (10%) | 0.041 (about 8%) |

- My 95% interval for the 0.055 is 0.025 to 0.090: 14 queries better, 2 worse. The results file gives no interval.
- **The cause is the equal-weight merge.** The first dense chunk is almost always wrong, and it takes one of the first two places. In 163 of 200 queries, exactly one of the two right chunks is left in the top 2. At depth 10 the damage is small (tuning 0.948; report 0.931 against 0.947 for BM25).
- **The handbook's headline gain of +0.042 is after gte_mb, and the 90% must not be applied to it.** There, BM25 + dense already has 0.919, close to BM25 alone without a reranker (0.925). So most of that +0.042 does not look like repair. BM25 alone with gte_mb is not in the handbook table, so I cannot give an exact split.

**3. The main lesson is only in the table, not in words.**
- The name match alone finds both right chunks for all 200 queries (1.000). Merging it with BM25 and dense **lowers** this to 0.990 (names only) or 0.988 (today).
- In all five lost queries, the third search alone was right and the merge pushed one right chunk out.

**4. The test is easier than the file says (line 51).**
- For every query, the second chunk scores at least 0.96 of the best, and the third at most 0.51.
- So nearly any sensible scoring of names gives the same first two chunks. The tie says almost nothing about neurons, in either direction. The file says this in part (lines 11 and 74).

### Small

- **Line 42:** add a number. With 0 of 200 queries differing, up to about 1.5% of similar queries could still differ.
- **Line 65:** two queries differ for seeds 1 and 2, but only one or two depending on the seed: the saved counts are 198, 198 and 199 equal. Say "in one or two queries, depending on the seed".
- **Line 77:** add that names only needs no s and nothing else from a neuron, and still gets 0.990. This is the strongest evidence in the file.
- **Line 92:** the checking script is only in a temporary folder, and its output was not saved. My rebuild now supports the claim.
- **Line 93:** out of date after this review.
- **`LIMIT_FAIR_TEST.md`, last line:** still says "Not run yet". Leave it, because changing it breaks the saved hash. Point to the results from the handbook.

## Is the plain search really free of neurons?

**Yes in the scoring, with three things borrowed from the SNN design:**
- `entities()` comes from `snn_memory.py`, but it only reads text.
- **s** is fitted to the SNN's embedding input. It is one number per seed and uses no right answers. With s/3 the recall is the same. With 3s, one query changes.
- The 0.3 cut and the 0.01 were tuned with the SNN on these same queries.

The test run reads saved SNN lists only for S, never for P.

## Do the checks test what they claim?

- **Name check:** yes. It compares every chunk for all 200 queries.
- **Swap test:** yes, for the name part, the cut, the order and the tie rule. It does **not** test the cosine or s, because it replaces them. The centring check and an invented-data test cover part of that. My rebuild covers the cosine on the real data.

## Was the rule followed?

Yes. The times and hashes fit:

| time | event |
|---|---|
| 02:04:51 | final rule |
| 02:06:24 | code file created |
| 02:10:57 | first checks saved |
| 02:11:23 | one-line fix |
| 02:15:55 | checks repeated and saved |
| 02:16:07 | result saved |

- An old copy of the code in the temporary folder has exactly the hash stored in `check_before_fix.json`.
- The only difference is `int(...)` around a tie counter. It cannot change a list or a recall value.
- "Dense alone" was added after the rule, and the file says so.

## My numbers next to the claimed ones (recall@2)

| | claimed | mine |
|---|---|---|
| S merged / alone | 0.988 / 1.000 | 0.9875 / 1.000 (from the saved SNN lists) |
| P merged / alone | 0.988 / 1.000 | 0.9875 / 1.000 |
| P with s/3, with 3s | 0.988, 0.983 | 0.9875, 0.9825 |
| P without the cut | 0.840 | 0.840 |
| P names only | 0.990 | 0.990 |
| BM25, dense, BM25 + dense | 0.933, 0.003, 0.428 | 0.9325, 0.0025, 0.4275 |
| queries where S and P differ in recall | 0 | 0 |
| P lists that differ from the saved, all 5 versions | - | 0 of 3,000 |
| full name in exactly 2 documents | 195 | 195 |
| decision | neurons not needed, within 2 points | the same row |

"Weak matches get votes" (line 47) is also right: without the cut, 60 of the 64 wrong chunks in the merged top 2 have a partial name match (seed 1).

## What may be claimed

**Yes:**
- On the 200 tuning queries, before reranking, a plain name match with a cut does as well as the SNN in the merge, within 2 points.
- Neurons are not needed for this gain.

**No:**
- "Neurons are useless", or "the two are equal on other data".
- "The weights matter."
- "Shown on the 800 report queries" or "shown after gte_mb". Neither was tested.

## Handbook changes

- **02 §2, line 106,** "The SNN's LIMIT gain is real and survives reranking". Keep it, and add: "The gain comes from the name match with a cut. On the 200 tuning queries, before reranking, a plain search without neurons gives the same recall@2 (0.988). Before reranking, about 92% of the gap to BM25 + dense is repair of the harm done by dense; over BM25 alone the gain is 0.041."
- **02 §2, line 107:** "It is phrase matching" is right and now better supported. Link the new test there.
- **02 §16, experiment 1:** add that the fair test was run and gave a tie.
- **00, line 33,** "the SNN clearly helps on LIMIT": add "through name matching, which needs no neurons".
- **04, line 69 and `STATUS.md`, line 20:** both still call the fair test a draft.

## What I could not check

- The value of s, the SNN's own lists and the swap test on real data. They need the SNN, which I was told not to build. The saved SNN lists do equal last night's.
- BM25 and dense lists: I used the saved ones.
- That nobody looked at a result for P before the saved run. I saw no sign of it, but files cannot prove it.

I changed nothing in the project. My script: `C:\Users\YarinChen2\AppData\Local\Temp\claude\s\253206812332\scratchpad\review_fair\rb.py`
