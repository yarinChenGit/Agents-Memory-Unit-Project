*Report of a second independent reviewer agent, 24 December 2026, saved word for word by the manager.*

REVIEW of docs/SNN_UNIQUE.md: **the numbers are right and the main conclusion holds, with softer wording.** The "zero SNN-only chunks" headline is forced by the merge rule, so it says nothing about the SNN.

I wrote my own BM25, dense, centred dense, RRF and statistics. I used the project's `FeatureSNNMemory` for the SNN lists, and did not import `snn_unique.py`. To explain tiny differences I also ran the project's BM25 and `rrf`; the merge numbers below use those.

## Verdict per claim

| claim | verdict |
|---|---|
| The gain goes to chunks BM25 or dense already has | **True, but nearly automatic** (finding 1) |
| No SNN-only gold reaches the merged top 20 | **True, but not evidence about the SNN** (finding 1) |
| Centred dense does about as well | **Supported as "no difference found".** Pooled is fairly tight; per conversation leaves room for a small SNN edge |
| Dense x3 does about as well | **Supported as "no difference found", with wide intervals** |
| Dense x2 and noisy dense do worse | **Per conversation only.** Pooled is not significant (p .30 and .20). The doc's table shows this; your summary to me drops it |
| Drop "population neurons add information" | **Fair, for LoCoMo tuning, untrained SNN.** My stricter test agrees (finding 3) |
| The whole SNN adds nothing beyond centring | **Not shown for pooled** (finding 3) |

## Numbers (mine / claimed)

| recall@20 | per conversation | pooled |
|---|---|---|
| BM25 + dense | .7704 / .770 | .7496 / .750 |
| + SNN, seeds 1-3 | .8156 / .816 (.821, .805, .821) | .7927 / .793 (.793, .794, .791) |
| + centred dense | .8090 / .809 | .7940 / .794 |
| dense x2 | .7905 / .791 | .7842 / .784 |
| dense x3 | .8123 / .812 | .7973 / .797 |

| SNN minus ... (95% interval) | per conversation | pooled |
|---|---|---|
| BM25 + dense | +.045 [+.021, +.071], p .0005 | +.043 [+.022, +.066], p .0001 |
| centred dense | +.007 [-.003, +.017], p .22 | -.001 [-.011, +.009], p .83 |
| dense x2 | +.025 [+.005, +.046], p .016 | +.009 [-.007, +.025], p .31 |
| dense x3 | +.003 [-.015, +.022], p .73 | -.005 [-.022, +.013], p .63 |

| gold counts, seeds 1 / 2 / 3 | per conversation | pooled |
|---|---|---|
| missed by BM25 and dense, top 50 | 72 in 51 questions (same) | 80 in 58 (same) |
| of these, in SNN top 10 | 4/3/4 (same) | 3/2/3 (same) |
| in SNN top 20 | 7/8/5 (same) | 5/4/5 (same) |
| in SNN top 50 | 18/18/18 (same) | 13/13/13 (same) |
| in merged top 20 | 0/0/0 (same) | 0/0/0 (same) |
| new gold in the merge | 35/31/36 (claimed 34/30/35) | 28/31/30 (same) |
| new gold already in BM25's or dense's top 50 | 100% | 100% |

The one-chunk gap comes from BM25 ties: my own BM25 orders equal scores differently.

## Findings

**HIGH**

1. **The zero is forced by the merge (lines 7, 36, 48).**
   - I built a perfect third list that puts every missed gold chunk first. Still **0 of 72** (per conversation) and **0 of 80** (pooled) enter the merged top 20.
   - So any third list would give this zero at these weights. It describes RRF, not the SNN.
   - Line 41 explains this for pooled. For per conversation it says "possible but rare", which is too weak: it happens for 2-3 wrong chunks per seed, but was impossible for all 72 missed gold chunks.
   - Fix: move this into Short answer 1. The evidence for "extra vote" is the section 5 controls, not the zero.

**MEDIUM**

2. **"About the same" needs its intervals (lines 9, 107-117).** The table gives only p values; the intervals are already in the JSON.
   - The gain itself is about .045. Against dense x3 the interval is about ±.018, or 40% of the gain.
   - Against centred dense, per conversation, the SNN could be up to .017 better. With 10 seeds the difference is +.008 [-.001, +.017], p .087. With my BM25 tie order it is +.009, p .083.
   - Line 121, "because of centring and not because of the neurons", should read "centring is enough to explain it; no extra effect of the neurons was found".

3. **Pooled: entity and concept neurons may add something (line 103, "within chance").**
   - I predicted gold from BM25, dense and centred ranks plus dense and centred scores, then added the SNN rank.
   - Population code only: nothing in either setting (z from -0.9 to 1.4). A noisy centred placebo: also nothing.
   - Full pooled SNN: z = 3.7 / 2.6 / 1.9 for seeds 1-3. On a left-out tuning conversation the gain is positive for all three seeds, but every interval includes zero.
   - So it is a hint, not a result. It does not show in the merge against centred dense.

4. **The gain is not the same in each conversation (not in the doc).** SNN minus BM25 + dense for conversations 0 / 1 / 2 (150 / 81 / 152 questions): +.073 / **-.038** / +.062 per conversation, and +.052 / -.011 / +.063 pooled. The intervals resample questions, not conversations, so they do not cover this.

**LOW**

5. **"Expected from the centred rank" is calculated properly, but it is blunt.**
   - Check: centred dense tested against its own rank gives 19 found, 18.6 expected (per conversation) and 12 found, 11.1 expected (pooled). That is close to right.
   - Per conversation is stable for windows of 3 to 20 ranks. Pooled full SNN moves: 9.3 against 6.8 (window 5), 12 against 9.0 (10), 13 against 9.0 (20).
   - With ± 2 chunks it cannot see an effect smaller than about 4.
6. **Weight choice is not driving the result.** I picked the weights on two conversations and tested on the third. SNN merge minus dense only: +.001 [-.014, +.017] per conversation, -.003 [-.019, +.014] pooled. Dense x4 per conversation gives .814, like x3.
7. **Line 121, "the gain is extra votes for what dense half finds":** fair as a description. The SNN also reorders: in the saved results it ranks 19-22 of the 28-35 new gold chunks at least as high as dense does.
8. **Line 164** ("nobody has reviewed this") can now be updated.

**Leaks:** none found. The code asserts 383 questions, all from conversations 0-2. `shortlists.json` and the gte_mb cache also hold other questions, but only tuning rows are used. Pooled memory contains the *chunks* of conversations 3-9, which is normal.

## What the study does not cover
- **hit@1:** shown without intervals or tests, so it supports no claim.
- **LIMIT:** not studied. The handbook puts that gain on entity neurons.
- **Learning:** not studied; the SNN here is untrained.
- **Other merge rules** (reserved places, score-based merging): the zero may not hold there.

## Not checked
- The reranked numbers (section 3, line 119), section 4's shares, the noise-copy tables and section 7's counts: I read the code and compared some with the JSON, but did not recompute them.
- The hand classes in section 6: I looked at only a few. The "summer" example and the q241 label remark look right.
- Gold label quality in general.

Nothing was refused, and I wrote nothing in the project. Scripts are in C:\Users\YarinChen2\AppData\Local\Temp\claude\s\253206812332\scratchpad\review_unique (`build.py`, `an.py`, `ties.py`, `cl.py`, `cl2.py`). `an.py` crashes in its last block (a numerical error in the prediction test); the numbers above it are complete, and `cl2.py` is the working version of that test.
