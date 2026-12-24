*Report of a fourth independent reviewer agent, 24 December 2026, saved word for word by the manager.*

REVIEW of the three night experiments: **the numbers are right, the rules were followed, and I found no leak.** The main problem is wording. In experiment 1 the phrase search did not get the same cue as the SNN, so the pass does not show that the SNN does more than phrase matching.

I used my own code for BM25, dense, centred dense, phrase search, trace, gate, merge and statistics. I used the project's code only for the SNN itself (LoCoMo, seed 1) and for `entities()`. I ran no new system.

## Verdict per claim

| claim | verdict |
|---|---|
| 1. LIMIT: the SNN passes in the merge, not alone | **Numbers confirmed.** By the rule it passes. "More than phrase matching" is **not shown** as a general claim (findings 1, 2) |
| 1b. The gain comes from the short list | **Well supported, but only half the story:** the SNN also gives single words less weight. Not proven without a new test |
| 2. Memory trace: no gain shown | **Confirmed**, both settings. A small gain is still possible |
| 3. Speaker gate helps; the SNN adds nothing of its own | **Confirmed**, both settings. Say "nothing of its own was found" |

## Numbers (mine / claimed)

| experiment 1, recall@2 | mine | claimed |
|---|---|---|
| BM25 + dense | .4275 | .428 |
| + phrase search | .8975 | .898 |
| + SNN | .9875 | .988 |
| phrase alone / SNN alone | .990 / 1.000 | same |
| SNN - phrase, merged | +.090 [+.058, +.128], Holm p < .001, 25 better / 0 worse | +.090 [+.058, +.125], same |
| SNN - phrase, alone | +.010 [.000, +.023], p .25, 3 / 0 | same |

| experiments 2 and 3, recall@20 | pooled, mine | claimed | per conversation, mine | claimed |
|---|---|---|---|---|
| S0 | .793 | .793 | .816 | .816 |
| trace S1 / C1 | .801 / .798 | same | .823 / .829 | same |
| trace S1 - S0 | +.008 [-.010, +.021], p .22 | [-.011, +.022], .22 | +.008 [-.008, +.024], p .17 | same |
| trace S1 - C1 | +.003 [-.020, +.014], p .95 | [-.020, +.013], .94 | -.005 [-.021, +.020], p .95 | [-.020, +.019], .94 |
| gate S1 / C1 | .812 / .819 | same | .834 / .834 | same |
| gate S1 - S0 | +.019 [+.007, +.029], p < .001 | same | +.018 [+.009, +.028], p < .001 | same |
| gate S1 - C1 | -.007 [-.019, -.001], p .082 | [-.018, -.001], .084 | .000 [-.011, +.014], p .94 | [-.011, +.013], .94 |

p is Holm-corrected. All strengths chosen on the halves are the same as claimed.

## Findings

**HIGH**

1. **Experiment 1: the control did not get the same cue** (results file lines 7, 9, 40). The SNN had three things the phrase search did not:
   - **A cut-off.** The SNN returns only chunks above 30% of the best input.
   - **Lower weight for single words.** `entities()` gives a phrase 1.0 and its single words 0.5. The SNN uses this on both sides, so a single word counts 0.25. The phrase search counts it fully (reading f in the docstring). This was written before the results and stated openly, but it makes the control weaker, and the results file does not mention it.
   - **The embedding.** The SNN's population neurons can order chunks that tie on names. The phrase search has no embedding.

   Also, the threshold and the merge weight 2 were tuned for the SNN on these same 200 queries. Line 18 says this in general.

   Fix: change the "Yes in the merge" cell and add these three differences next to the verdict on line 40.

2. **What may be claimed from experiment 1**
   - **Yes:** "On these 200 tuning queries, today's SNN is a better merge partner than a plain BM25 phrase search without cut-off or lower word weights."
   - **No:** "The SNN finds more", "neurons are needed", or "the LIMIT gain is more than phrase matching".
   - The handbook's "It is phrase matching" (02, section 2) should stay.

**MEDIUM**

3. **The short-list explanation has strong support, stronger than the file says** (lines 43-46).
   - **List length at the cut of 100:**

   | list | length |
   |---|---|
   | SNN, each seed | exactly 2 chunks in **194 of 200** queries, 100 in one query |
   | phrase search | 2 chunks in 118, 3 to 20 in 19, 100 in 63 |
   | BM25 | 100 in at least three quarters of the queries, and never fewer |

   - Where the phrase list has 2 chunks (118 queries), both merges score 1.000. All 25 SNN wins are in the other 82.
   - The SNN's own merge fails in 5 queries. In all 5 its list was longer than 2.
   - Confirmed: 37 wrong chunks, all on the phrase list, none on the SNN's, 33 sharing only single words.
   - "Adds **many** weaker ones" (line 14) is not quite right. A few are enough: 27 of the 37 were at places 3 to 5 of the phrase list, and 36 of 37 were also on BM25's list.

4. **The explanation leaves out the word weights, and so does the proposed test (line 149).**
   - By the SNN's formula, a chunk sharing one word of a two-word phrase gets at most about 20% of the best name input. That is always under the 30% cut.
   - With full word weights the same chunk could get 33% or more, so a 30% cut might keep it.
   - A fair test needs phrase search with a cut-off, with and without the lower word weight, and its settings chosen on halves. The reverse would help too: the SNN without its threshold. Rules first, then a fresh run.

5. **The table lacks BM25 alone: 0.933** (my number, from the saved lists). BM25 + dense falls to 0.428 because dense finds almost nothing on LIMIT. So the merge test mostly measures which third list best repairs the harm done by dense. Alone, the two differ in only 3 queries (26, 74, 189):
   - In 26 and 189, three chunks carry the name but only two are labelled right. Their name inputs are equal, so the embedding decides the order.
   - In 74 ("Video game music"), `entities()` sees only "Video".

6. **Experiment 3 depends heavily on LoCoMo's style.**
   - The gate is on for 346 (pooled) and 345 questions. There, 449 of 465 right chunks (97%) are by the named speaker; per conversation 449 of 463.
   - It should not be expected to help where questions say "I" or "you", where only one person matters, or where the named person is talked about by someone else. Lines 137 says "may not hold"; I would say "do not expect it without a test".
   - In the 15 pooled (14 per conversation) gated questions with some right chunk by another speaker, recall did not change (seed 1, g = 0.5). BM25 and dense were not gated and still held those chunks.
   - Gating everything fully is riskier: with all three lists at g = 1, recall falls to .796 pooled and .820 per conversation.

**LOW**

7. **Pooled, the gate gain is not mainly conversation identification.** Line 137 can be sharper.
   - Per conversation, where a name cannot point to a conversation, the gain is the same size (+.018).
   - Pooled (seed 1, g = 0.5), it removed 728 wrong chunks by the other speaker of the same conversation and 167 from other conversations.
   - Chunks from other conversations in the merged top 20 only went from 17.4% to 16.5%.

8. **The gate gain is in every conversation, but it rests on few questions.** S1 - S0 for conversations 0 / 1 / 2:
   - pooled +.024 / +.017 / +.016
   - per conversation +.017 / +.022 / +.017
   - Better / worse is 22 / 1 and 23 / 0. The intervals resample questions, not conversations.

9. **"C1 - S0" is not the effect of the cue alone (lines 66, 101).** C1 also swaps the SNN for centred dense, even in the questions the gate does not touch. Centred dense without a gate had .794 / .809 (`SNN_UNIQUE.md`), so the gate itself adds about +.026 / +.025. Similarly, the trace adds about +.004 / +.020 to centred dense. None of these four was tested.

10. **Old text.** `NIGHT_EXPERIMENTS.md` ends with "Not run yet", and so does the experiments section of the night log. Line 145 ("nobody else has reviewed this") can be updated.

## Checks that passed
- **Rules before code before results:** rules 01:21:00, code 01:24:55, results 01:47:55, 01:48:27 and 01:53:05. The hashes of rules, code and settings saved in all three results match today's files.
- **S0 is today's system:** seed-1 top 20 equal to the saved lists for 383 of 383 questions, both settings.
- **Merges:** every saved merged list, all systems, strengths and seeds, equals my own.
- **Lists:** my LoCoMo lists match the saved ones for every question, allowing one different chunk at the cut. That covers the gate and trace, SNN and control. BM25 (both datasets) and LIMIT phrase search have identical scores. LIMIT dense shares at least 99 of 100 chunks.
- **Same cue in experiments 2 and 3:** yes. Same trace, same named speaker, and each system chose its own strength.
- **Leaks:** none. Lists, trace and gate use no gold and no later turns. Only the 383 and 200 tuning questions appear in the results. The pooled memory holds the *chunks* of conversations 3-9, which is normal.
- **The eleven readings:** fair, except f (finding 1). Reading m causes finding 9.

## Not checked
- The LIMIT SNN lists were not rebuilt (too heavy). I used the saved ones.
- On LoCoMo I rebuilt SNN seed 1 only. Seeds 2 and 3 come from the saved lists.
- hit@1 after gte_mb: I compared the text with the result files but did not recompute it.
- "Each experiment ran once" cannot be proven from files. Times and hashes fit it.
- I did not run the experiment's own `check` tests.
- I did not try a phrase search with a cut-off, as instructed. Finding 4's percentages come from the formula, not from a run.

Nothing was refused, and I wrote nothing in the project.
