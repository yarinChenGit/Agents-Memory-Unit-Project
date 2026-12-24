# Results of the three small experiments

*24 December 2026. Rules: `docs/NIGHT_EXPERIMENTS.md`, fixed before the code. Each experiment ran once, and code, rules and grids were not changed after a result. **Tuning questions only.** Nothing was scored live. Reviewed the same night: numbers confirmed, wording made more careful by the manager (`docs/REVIEW_NIGHT_EXPERIMENTS.md`).*

## Short answer

| experiment | does the cue help? | does the SNN beat the plain search with the same cue? |
|---|---|---|
| 1. LIMIT, phrase matching | - | **In the merge it passes its rule** (+0.090), **but the plain search had a weaker cue**. Alone, no difference found (1.000 against 0.990) |
| 2. LoCoMo, trace of the turns before | **Not shown** | **Not shown** |
| 3. LoCoMo, speaker gate | **Yes**, both settings (+0.019 and +0.018) | **Not shown.** Plain search does as well or slightly better |

- On LoCoMo, neither cue showed anything that only the SNN can do.
- On LIMIT, the SNN passes its rule. But the likely reason is simple: **the SNN returns a short list**. Plain phrase search finds nearly the same chunks but adds a few weaker ones, and those spoil the merge. **This does not show that the SNN does more than phrase matching.** A plain search with a cut-off was not tested and may do the same.
- One pass out of three is a hint that needs a new test, not a finding (the rule's own words).

**Read with care**
- Today's SNN settings and weights were tuned on these same questions. That favours today's system and the SNN over the new controls.
- "No difference found" is not proof that two systems are equal.
- S0 = today. S1 = today with the cue in the SNN. C1 = today with a plain search with the same cue in place of the SNN.
- In brackets: 95% interval. p is corrected (Holm) where the rule asks for it; "raw" means not corrected.

## Experiment 1: is the LIMIT gain only phrase matching?

200 tuning queries, full LIMIT, recall@2.

| system | recall@2 |
|---|---|
| BM25 + dense | 0.428 |
| BM25 + dense + phrase search | 0.898 |
| **BM25 + dense + SNN** (today) | **0.988** |
| phrase search alone | 0.990 |
| SNN alone | 1.000 |

| comparison | difference | corrected p | better / worse | passes |
|---|---|---|---|---|
| 1. SNN minus phrase search, in the merge | **+0.090** (+0.058 to +0.125) | < .001 | 25 / 0 | **yes** |
| 2. SNN minus phrase search, alone | +0.010 (0.000 to +0.023) | .25 | 3 / 0 | no |

**Verdict by the rule: "The SNN adds more than phrase matching on LIMIT".** "Phrase matching explains it": no. "Unclear": no.

**The verdict must be read with care: the control did not get the same cue.** The SNN had three things the phrase search did not: a cut-off at 30% of the best input; less weight for single words (0.25 against 1); and the embedding, which orders chunks with equal name matches. What may be said: on these 200 queries today's SNN is a better merge partner than a plain phrase search without cut-off or lower word weights. For comparison, BM25 alone has 0.933 (the reviewer's number); dense finds almost nothing here and pulls the merge down.

**Why? (looked at afterwards, decides nothing)**
- Alone, both searches put the same two chunks first in 197 of 200 queries (seed 1).
- The SNN's threshold cuts its list: in at least three quarters of the queries it returns only 2 chunks. Phrase search returns 100 chunks in at least a quarter of them.
- In the 25 queries where the SNN's merge is better, 37 wrong chunks got into the top 2. **All 37 were on the phrase list, none on the SNN's list.** 33 of them share only single words with the query, not the full phrase (for "Hot Chocolate": "Hot" or "Chocolate").
- So the pass shows that the SNN is a better *partner in the merge*. It does not show that it finds more.

**Other facts**
- Phrase search alone (0.990) is as good as today's full system (0.988): BM25 and dense slightly hurt here.
- All three SNN seeds give the same recall.
- Ties at place 2: none for the SNN; 2 queries for phrase search alone; 44 for BM25 + dense. At place 100 of the phrase list: 59.
- No strength to choose, no reranker, no conversations.

## Experiment 2: a memory trace of the turns before

383 questions, recall@20 of the merged list.

| | pooled | per conversation |
|---|---|---|
| S0, today | 0.793 | 0.816 |
| S1, SNN with the trace | 0.801 | 0.823 |
| C1, centred dense with the trace | 0.798 | 0.829 |
| **S1 - S0** | +0.008 (-0.011 to +0.022), p .22 | +0.008 (-0.008 to +0.024), p .17 |
| better / worse | 17 / 14 | 18 / 12 |
| **S1 - C1** | +0.003 (-0.020 to +0.013), p .94 | -0.005 (-0.020 to +0.019), p .94 |
| C1 - S0 (decides nothing) | +0.006 (-0.011 to +0.029), raw p .57 | +0.013 (-0.015 to +0.030), raw p .17 |

**Verdict by the rule, both settings:** "The cue helps": **no**. "The SNN adds something of its own": **no**. By the outcome table: **"drop the cue in this form"**.

Strength L used on half 1 / half 2 (chosen on the other half):

| | pooled | per conversation |
|---|---|---|
| S1 | 0.5 / 0.5 | 0.25 / 0.25 |
| C1 | 0.75 / 0.5 | 0.5 / 0.5 |

| recall@20 by conversation (150 / 81 / 152 questions) | pooled | per conversation |
|---|---|---|
| S0 | .799 / .724 / .824 | .818 / .721 / .864 |
| S1 | .822 / .737 / .814 | .829 / .737 / .864 |
| C1 | .817 / .738 / .812 | .829 / .750 / .869 |

- Pooled, the trace helped conversations 0 and 1 and hurt conversation 2.
- hit@1 after gte_mb (decides nothing), S0 / S1 / C1: pooled .554 / .560 / .559, no scores missing. Per conversation .558 / .561 / .565 on 370 questions; 13 had a missing score.
- Ties at the cut: none in the new single lists. In the merged lists, 0 to 13 questions per system, strength and seed.

**What it shows:** a gain of this size is within chance. **What it does not show:** that the turns before are useless. Other uses of them, such as in the text itself, were not tested here.

## Experiment 3: a speaker gate

383 questions, recall@20. The gate is on for 346 questions pooled and 345 per conversation.

| | pooled | per conversation |
|---|---|---|
| S0, today | 0.793 | 0.816 |
| S1, SNN with the gate | 0.812 | 0.834 |
| C1, centred dense with the gate | 0.819 | 0.834 |
| **S1 - S0** | **+0.019** (+0.007 to +0.029), p < .001 | **+0.018** (+0.009 to +0.028), p < .001 |
| better / worse | 22 / 1 | 23 / 0 |
| **S1 - C1** | -0.007 (-0.018 to -0.001), p .084 | 0.000 (-0.011 to +0.013), p .94 |
| C1 - S0 (decides nothing) | +0.027 (+0.015 to +0.040), raw p < .001 | +0.018 (+0.001 to +0.033), raw p .017 |

**Verdict by the rule, both settings:** "The cue helps": **yes**. "The SNN adds something of its own": **no**. By the outcome table: **"the cue is useful; a plain search can use it too"**.

**Reported, decides nothing** (raw p, no correction):

| | pooled | minus S0 | per conversation | minus S0 |
|---|---|---|---|---|
| all three lists gated | 0.819 | +0.026 (+0.004 to +0.044), p .006 | 0.831 | +0.016 (+0.003 to +0.029), p .009 |
| BM25 + dense gated, no third list | 0.799 | +0.006 (-0.019 to +0.030), p .62 | 0.791 | -0.024 (-0.054 to -0.003), p .039 |

So the gate does not replace a third list: per conversation, gated BM25 + dense is below today's system.

Strength g used on half 1 / half 2:

| | pooled | per conversation |
|---|---|---|
| S1 | 0.5 / 0.5 | 1 / 0.5 |
| C1 | 0.5 / 0.25 | 0.5 / 0.5 |
| all three gated | 0.25 / 0.25 | 0.25 / 0.5 |
| BM25 + dense gated | 0.25 / 0.25 | 0.25 / 0.25 |

For S1 and C1, g = 0.5 and g = 1 give nearly the same lists: at 0.5 almost every chunk by another speaker is already pushed out.

| recall@20 by conversation (150 / 81 / 152 questions) | pooled | per conversation |
|---|---|---|
| S0 | .799 / .724 / .824 | .818 / .721 / .864 |
| S1 | .823 / .740 / .839 | .835 / .743 / .881 |
| C1 | .833 / .741 / .848 | .837 / .745 / .879 |

- The gain S1 - S0 is there in all three conversations, in both settings (+0.016 to +0.024).
- hit@1 after gte_mb (decides nothing), S0 / S1 / C1: pooled .554 / .560 / .561, none missing. Per conversation .559 / .567 / .563 on 378 questions; 5 missing.
- With all three lists gated: pooled .554 to .580 (none missing); per conversation .561 to .576 on 377 questions (6 missing). No test was made on these.
- With BM25 + dense gated: pooled .554 to .577 (none missing); per conversation .567 to .578 on 365 questions (18 missing).
- Ties at the cut: none in the gated SNN and dense lists. **Many in gated BM25** (170 to 238 questions at place 50), so the last places of that list are partly random. In merged lists: 0 to 11 questions; for BM25 + dense gated, 85 to 105.

**What it shows:** on these questions, a chunk by the named speaker is more likely to be right, and using that improves the shortlist. **What it does not show:** that neurons are needed, or that the final answer improves. On LoCoMo 97% of the right chunks are by the named speaker (`docs/SNN_UNIQUE.md`), so the gain may not hold on other data. Do not expect it on data where questions say "I" or "you". Pooled, a name also points to the conversation, but that is not the main cause: per conversation the gain is as large.

## Checks

- Before the results: tests on small invented cases, and strength 0 gives today's lists.
- During the runs: today's seed-1 lists had to equal the saved ones. They did (LoCoMo top 20, all 383 questions, both settings; LIMIT top 2, all 200).
- After the runs: separate code, sharing nothing with the experiment code, rebuilt the merged lists, recall, strengths, differences, intervals and p from the saved values. The means and strengths agree. Interval ends differ by at most 0.003, because the random draws differ. No verdict changes.
- The saved better / worse count for experiment 2, S1 - C1 per conversation, is 16 / 18; the check gives 15 / 18. One question is an exact tie with a rounding error. It changes nothing.
- An independent reviewer recomputed all main numbers. The explanation in experiment 1 was found after the result, by looking at the lists.

## What would test the open point

On LIMIT, add one more control: phrase search **with a cut-off**, for example keeping only chunks above a share of the best score, as the SNN's threshold does, and with less weight for single words. If it matches the SNN, phrase matching plus a short list explains the gain. It needs its own rule, written first.

Files: `hybrid_memory/night_exp.py` (readings of unclear points at the top), `results/night/exp1.json`, `exp2.json`, `exp3.json` (with values for each question).
