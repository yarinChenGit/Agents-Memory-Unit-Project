# Does the SNN find something BM25 and dense don't?

*24 December 2026. **Tuning questions only** (LoCoMo conversations 0-2, 383 questions, 519 right chunks). Descriptive: no decision rule was fixed before, and many comparisons were made, so p values are only a guide. SNN numbers are means of seeds 1-3 unless noted. "Gold" = a chunk labelled as right.*

*Reviewed the same night: numbers confirmed, wording made more careful by the manager (`docs/REVIEW_SNN_UNIQUE.md`).*

## Short answer

1. **The SNN's help in the merge is an extra vote, not new chunks.** Every gold chunk it brought into the merged top 20 was already in the top 50 of BM25 or dense, nearly always dense (median dense rank 10 to 14). **This is nearly automatic:** with today's merge weights, even a perfect third list that puts every missed chunk first would bring none of them into the top 20. The evidence for "extra vote" is the comparison in section 5, not this zero.
2. **The SNN's own list does hold some extra gold, and it is more than noise.** But it comes from *centring* the embedding (subtracting the mean of the memory), a step the population code does first. Plain centred dense, with no neurons, finds as much.
3. **On these questions, centred dense in place of the SNN gives about the same result.** So does giving dense three times the weight. No difference was found; this does not prove they are equal. SNN minus centred dense: +.007 [-.003, +.017] per conversation, -.001 [-.011, +.009] pooled. SNN minus dense x3: +.003 [-.015, +.022] and -.005 [-.022, +.013]. (The SNN's whole gain is about .045.)

## 1. Recall of each list

| recall | per conv. @20 | @50 | @100 | pooled @20 | @50 | @100 |
|---|---|---|---|---|---|---|
| BM25 | 0.637 | 0.678 | 0.712 | 0.617 | 0.657 | 0.693 |
| dense | 0.789 | 0.879 | 0.930 | 0.768 | 0.869 | 0.921 |
| centred dense | 0.749 | 0.855 | 0.936 | 0.726 | 0.830 | 0.890 |
| SNN | 0.742 | 0.847 | 0.918 | 0.714 | 0.826 | 0.896 |
| union BM25 + dense | 0.857 | 0.900 | 0.941 | 0.834 | 0.886 | 0.930 |
| the same, deeper, **as many chunks as three lists** | 0.865 | 0.909 | 0.948 | 0.843 | 0.899 | 0.936 |
| union of three | 0.885 | 0.926 | 0.961 | 0.858 | 0.904 | 0.944 |
| merged BM25 + dense | 0.770 | 0.877 | 0.900 | 0.750 | 0.849 | 0.886 |
| merged three | 0.816 | 0.897 | 0.925 | 0.793 | 0.866 | 0.897 |

Check: pooled 0.793 and 0.750 match the known values, and all 383 seed-1 top-20 lists equal the saved ones, in both settings.

## 2. Gold that BM25 and dense both miss (top 50)

| | per conversation | pooled |
|---|---|---|
| missed by both | 72 chunks, 51 questions | 80 chunks, 58 questions |
| in the SNN's top 10 (seeds 1 / 2 / 3) | 4 / 3 / 4 | 3 / 2 / 3 |
| in its top 20 | 7 / 8 / 5 | 5 / 4 / 5 |
| in its top 50 | 18 / 18 / 18, in 16-17 questions | 13 / 13 / 13, in 10-12 questions |
| of these, at rank 51-200 in BM25 or dense | 15 / 15 / 16 | 10 / 9 / 10 |
| in the merged top 20 | **0** | **0** |
| rank 1-5 after gte_mb | **0** | **0** |

No gte_mb score was missing for the two real systems.

**Why zero?** In RRF, chunks on two lists usually beat chunks on one. Pooled, the SNN has weight 0.5: its first chunk gets 0.5/61 = 0.0082, less than the *last* chunk of BM25 or dense (1/110 = 0.0091). An SNN-only chunk cannot pass any chunk of the other two lists. Per conversation it happened for 3 of 7,660 places (seed 1), all wrong chunks; for the 72 missed gold chunks it was impossible.

## 3. What the SNN adds to and removes from the merged top 20

| seeds 1 / 2 / 3 | per conversation | pooled |
|---|---|---|
| new gold | 34 / 30 / 35 | 28 / 31 / 30 |
| ... found by neither BM25 nor dense | 0 / 0 / 0 | 0 / 0 / 0 |
| ... reranked to 1-5 (to 1) | 21 (7) / 16 (4) / 22 (6) | 18 (7) / 18 (6) / 21 (6) |
| lost gold | 10 / 14 / 12 | 6 / 8 / 7 |
| ... was at 1-5 (at 1) without the SNN | 5 (2) / 6 (3) / 6 (4) | 4 (2) / 6 (3) / 4 (3) |

| after gte_mb | hit@1 | R@5 | R@10 |
|---|---|---|---|
| per conversation: BM25 + dense | 0.554 | 0.720 | 0.759 |
| per conversation: three | 0.560 | 0.754 | 0.799 |
| pooled: BM25 + dense | 0.543 | 0.705 | 0.738 |
| pooled: three | 0.554 | 0.730 | 0.781 |

## 4. What the SNN-only cases share

Share of gold chunks in each group (SNN-only: average over seeds, so only 18 and 13 chunks).

| | all gold | only BM25 | only dense | missed by both | **SNN only** |
|---|---|---|---|---|---|
| **per conversation**, chunks | 519 | 12 | 133 | 72 | 18 |
| category 1 / 2 / 3 / 4 | .36/.18/.07/.40 | .42/.17/.17/.25 | .53/.07/.11/.30 | .50/.01/.19/.29 | .54/.00/.17/.30 |
| no word shared with the question (speaker names not counted) | .31 | .08 | .71 | .86 | .94 |
| chunk of 12 words or fewer | .02 | .08 | .02 | .03 | .11 |
| photo description | .36 | .33 | .40 | .25 | .19 |
| turn before or after is in BM25's or dense's top 20 | .54 | .50 | .55 | .29 | .44 |
| mean dense similarity | .648 | .562 | .637 | .557 | .569 |
| **pooled**, chunks | 519 | 10 | 136 | 80 | 13 |
| category 1 / 2 / 3 / 4 | .36/.18/.07/.40 | .40/.10/.20/.30 | .52/.07/.10/.32 | .51/.03/.19/.28 | .54/.00/.18/.28 |
| no shared word | .31 | .00 | .67 | .85 | .95 |

- They look like dense's own finds and near-misses: no shared words, many category 1 questions, no "when" questions. Half or more sit just below dense's cut, at ranks 51-100. There is no special type.
- The two visible differences from "missed by both" (short chunks, a neighbour nearby) rest on 2 and 8 chunks.
- **Which neurons?** Per conversation only the population code is on. Pooled, most of the current is population (0.56 against 0.20 entity and 0.07 concept). The population code alone still finds 7, 9 and 10 of the 13.
- **A trap:** alone, the entity group seemed to find 17 missed chunks against 7.9 expected. Most of that is an artefact. Many chunks tie, ties go to the smallest chunk ID, and conversations 0-2 have the smallest IDs. With random ties it is 10.7 against 8.2. In the full SNN the population code should break such ties (not measured).

## 5. Control: information or noise?

**The extra gold is not noise.** Do independent copies agree on the missed gold (top 50)?

| | SNN | noisy dense, same overlap with dense | centred dense | noisy centred dense |
|---|---|---|---|---|
| per conversation, 10 copies: found per copy | 17.8 | 9.9 | 19 | 18.6 |
| ... found by all copies | 8 | 0 | - | 8 |
| pooled, 6 copies: found per copy | 12.8 | 7.3 | 13 | 11.8 |
| ... found by all copies | 6 | 0 | - | 4 |

**It is centring.** Expected = how often *wrong* chunks at a similar rank in the clean list get in, same question.

| SNN: found against expected (± 1 sd) | per conversation | pooled |
|---|---|---|
| given the **dense** rank | 18.0 against 5.5 ± 2.1 | 13.0 against 6.4 ± 2.2 |
| given the **centred dense** rank | 18.0 against 17.4 ± 2.0 | 12.0 against 9.0 ± 1.9 |
| same, population code only | 18.0 against 17.4 ± 2.0 | 10.0 against 10.8 ± 1.9 |

(Pooled, one chunk has no similar-ranked chunk to compare with and is left out, so 12 and not 13.)

Once the centred rank is known, the population code adds nothing visible. Pooled, entity and concept may add 2 or 3 chunks; that is within chance here. The reviewer's finer test gives a hint that entity and concept neurons add a little pooled; it is not a result. Going deeper in dense finds as much: ranks 51-75 hold 13 of the missed chunks per conversation and 14 pooled.

**In the merge.** Recall@20 with another third list. The p value compares with today's system.

| BM25 + dense + ... | per conversation | p | pooled | p |
|---|---|---|---|---|
| nothing | 0.770 | < .001 | 0.750 | < .001 |
| **SNN, tuned weight** (1 / 0.5) | **0.816** | - | **0.793** | - |
| centred dense, same weight | 0.809 | .23 | 0.794 | .84 |
| noisy centred dense, same weight | 0.816 | .90 | 0.797 | .35 |
| noisy dense, same weight | 0.786 | .001 | 0.784 | .20 |
| dense again (weight 2) | 0.791 | .015 | 0.784 | .30 |
| dense again twice (weight 3) | 0.812 | .72 | 0.797 | .63 |
| dense weight 2, and the SNN at weight 1 | 0.818 | .63 | 0.800 | .34 |
| BM25 again (weight 2) | 0.701 | < .001 | 0.657 | < .001 |

After reranking, centred dense at the tuned weight gives hit@1 0.555 (SNN 0.559) per conversation, on the 382 questions with all scores, and 0.556 (SNN 0.554) pooled.

**Conclusion.** The gain is extra votes for what dense half finds. BM25 + dense at equal weight gives BM25 too much say here, and a third list from the same embedding corrects that. Per conversation the SNN's vote is better than an equally noisy copy of dense, and centring is enough to explain it: no extra effect of the neurons was found. Pooled, even that difference is not clear.

*Fairness:* the SNN's weight was tuned on these same questions, and so, in effect, was "weight 3" for dense: the best of three tried.

## 6. Questions where all three miss everything (top 50, seed 1)

27 pooled, 19 per conversation, 28 different ones. All 28 were read. **The classes are one reader's hand judgement.**

| what would find the chunk | questions | examples (question index) |
|---|---|---|
| **a turn just before or after** (the chunk is a reply, "they", "it") | 13 | 83, 87, 104, 137, 147, 193, 194, 195, 207, 222, 224, 225, 236 |
| reasoning or combining facts | 7 | 4, 67, 73, 153, 181, 272, 276 |
| different words for the same thing | 4 | 168, 206, 230, 234 |
| the session date, which is given in the question | 3 | 338, 353, 362 |
| nothing: the label looks wrong | 1 | 241 |

Example: "What are Caroline's plans for the summer?" The right chunk is "Researching adoption agencies...". Only the turn before it says "summer".

## 7. Ideas, ranked

**No idea is promising as something only an SNN can do.** The first three may help the system, but a plain search could probably use the same cue. Counts are upper bounds: right chunks missing from the merged top 20 (seed 1) that carry the cue. Losses are not counted, and nothing was merged or scored for them.

| | 1. Speaker gate | 2. Context trace | 3. Date neurons |
|---|---|---|---|
| mechanism | a chunk fires only if the named speaker **and** the topic are both active (multiply, not add) | at storage, a chunk is also wired to a fading trace of the 1-3 turns before it | each chunk is wired to its session's date; a date in the question opens that session |
| why an SNN might do it | coincidence detection; RRF and BM25 only add | order in time; BM25 and dense treat chunks as separate | the date is in no chunk text |
| reachable, pooled | 28 chunks in 26 questions; 11 of the 60 questions with nothing in the top 20 | 44 in 40; 28 of the 60 | 3 in 3 |
| reachable, per conversation | 21 in 20; 8 of 48 | 35 in 31; 20 of 48 | 4 in 4 |
| control that would unmask it | the same speaker filter on BM25 and dense, no SNN | the same fading sum on the dense vectors, no SNN; also the old neighbour bonus | a plain date filter |
| warning | nearly every question names a speaker, and 97% of its gold is by that speaker, so a simple filter should do as well | close to the dropped links and bonus; the population code is almost linear, so dense should match it | only 9 of 383 questions give a full date |
| cost | recall@20: minutes on the laptop. Reranking: new pairs may have no cached score (not counted) | same | same |

For idea 1, "reachable" means dense rank 20 or better among that speaker's chunks. For idea 2, one of the 3 turns before is in the merged top 20.

**Not worth a test:** reserved places for SNN-only chunks. Its top 10 holds only 2 to 4 of them.

**Suggestion:** in any new experiment, make "centred dense as the third list" and "dense with more weight" standard controls. A gain that does not beat them is not an SNN gain. What BM25 and dense cannot do by design is change with feedback; this study says nothing about learning.

## 8. Limits

- Small numbers (13-18 SNN-only chunks), clustered in few questions; only three conversations.
- The ± in section 5 treats chunks as independent, so it is somewhat too small.
- LIMIT was not studied. There the gain comes from entity neurons, and these conclusions do not apply.
- Nothing was checked on conversations 3-9, and the gain is not the same everywhere: SNN minus BM25 + dense for conversations 0 / 1 / 2 is +.073 / -.038 / +.062 per conversation.

Code: `hybrid_memory/snn_unique.py` (commands at the top; about 4 minutes in all). Numbers: `results/snn_unique/` (`pooled.json`, `per_conversation.json`, `reach_*.json`, `*_gold.csv`, `misses.txt`).
