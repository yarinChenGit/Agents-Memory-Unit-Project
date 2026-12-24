# Three small experiments: can the SNN do something plain search cannot?

*Rules written 24 December 2026, about 01:20, before any code or result of these experiments existed. Tuning questions only. No live scoring, no held-out questions. All three are reported, whatever they show.*

## Why these three

The study in `docs/SNN_UNIQUE.md` found that on LoCoMo the SNN's gain is an extra vote for chunks dense already has. Subtracting the mean from the embeddings ("centred dense") does about the same without neurons. So each experiment gives the SNN a **new cue** and also gives the **same cue to a plain search**. The SNN adds something of its own only if it beats that control.

## Common to all

- **LoCoMo:** 383 tuning questions (conversations 0-2), two settings: pooled and per conversation. Today's settings from `tuning/locomo.json`, SNN seeds 1-3 averaged per question, 50 results per search, RRF k = 60, today's list weights.
- **Main measure on LoCoMo:** recall@20 of the merged list, before reranking.
- **Strength of a cue** is chosen by recall@20 on one half of the questions and judged on the other, both ways (the halves of the bonus test; tie: the smaller strength). Every system with a strength, controls included, chooses its own in the same way. The bootstrap repeats that choice in each resample.
- **Tests:** paired by question, 5,000 resamples, sign-flip p, Holm over the two settings (experiments 2 and 3) or the two comparisons (experiment 1). "Passes" = 95% interval above 0 and corrected p < .05.
- **No correction across the three experiments.** One pass out of three is a hint that needs a new test, not a finding.
- hit@1 after gte_mb is reported only for questions where every needed score is cached, with the number missing. It decides nothing.
- Equal scores are broken by a fixed random order, not by the chunk number, in every list built new here. The number of ties at the cut is reported.

## Experiment 1: is the LIMIT gain only phrase matching?

- **Data:** the 200 tuning queries of full LIMIT, no reranker. **Main measure:** recall@2.
- **Phrase search (plain):** our BM25 (same k1 and b as today on LIMIT) over the names and phrases found by the SNN's own `entities()` function. No neurons, no tuning.
- **Comparisons:** (1) BM25 + dense + SNN, minus BM25 + dense + phrase search at the SNN's weight. (2) SNN alone, minus phrase search alone.
- **"The SNN adds more than phrase matching on LIMIT"** if comparison 1 passes.
- **"Phrase matching explains it"** if the 95% interval of comparison 1 lies inside -0.02 to +0.02, or lies below 0.
- Otherwise: unclear.

## Experiment 2: a memory trace of the turns before

- **SNN cue:** when a chunk is stored, its address neuron is also wired to a fading trace of the population code of the 3 turns before it in the same session: weights = code(i) + sum over k = 1..3 of L^k * code(i-k). L from 0.25, 0.5, 0.75. Everything else in the SNN stays the same.
- **S0** = today. **S1** = today with the trace SNN instead of the SNN.
- **C1 (control)** = today with the SNN list replaced by centred dense with the same fading sum on the centred embeddings, L chosen in the same way.
- **The cue helps** if S1 - S0 passes. **The SNN adds something of its own** if S1 - S0 **and** S1 - C1 pass in the same setting.

## Experiment 3: a speaker gate

- **SNN cue:** if the question names exactly one of the speakers known in the memory, the input current of every chunk **not** said by that speaker is multiplied by 1 - g. g from 0.25, 0.5, 1. Questions that name no speaker or more than one do not change.
- **S0** = today. **S1** = today with the gated SNN.
- **C1 (control)** = today with the SNN list replaced by centred dense, similarities scaled to 0-1 per question and gated in the same way.
- **The cue helps** if S1 - S0 passes. **The SNN adds something of its own** if S1 - S0 **and** S1 - C1 pass in the same setting.
- **Reported, decides nothing:** all three lists gated; and BM25 + dense both gated, with no third list.
- In the pooled memory a name also points to the conversation, so a gain there may come from that.

## What each outcome would mean

| outcome | meaning |
|---|---|
| S1 beats S0 and C1 | a first sign that the neurons matter. Needs a review and a new test on other questions |
| S1 beats S0, not C1 | the cue is useful; a plain search can use it too |
| S1 does not beat S0 | drop the cue in this form |

## Results
See `docs/NIGHT_EXPERIMENTS_RESULTS.md`. (Only this line was changed after the runs.)
