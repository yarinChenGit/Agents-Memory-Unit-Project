# Scoreboard

Gain = recall@20 against S0 (.8156), per conversation, 383 tuning questions.

| step | idea | verdict | gain | does PLAIN match it? | main reason |
|---|---|---|---|---|---|
| 0 | setup and failure map | done, except hit@1 and recall@5 (Colab refused a GPU twice) | - | - | 130 of 519 right chunks are missing: 54 in no list, 44 lost in the merge (17 of them in the SNN's top 20). R = 2 frozen |
| 4 | two-step recall (run before Step 1) | **NO GAIN SHOWN** | +.008 [-.004, +.020], p .20 | yes (+.005) | 77 of 126 missing chunks share no usable feature with the first chunks, and the words sent back lift wrong chunks too |
| 6 | order of events (moved forward) | **NOT TESTABLE** on LoCoMo, borderline with NO ROOM | ceiling .005 | not tested | only 35 order questions with 5 missing chunks; finding all 5 would give only .010 |
| 1 | several representations per memory | **NOT TESTABLE** with this LLM | not measured | not tested | the LLM's fields failed the quality check twice: 65%, then 85% supported (90% needed). Event is good; cause, result and time are not |
| 1B | original chunk plus its event (new, from the lead of Step 1) | **NOT TESTABLE** with this LLM, missed by one field | not measured | not tested | one quality check: 24 of 27 fields supported (88.9%, 90% needed); 35 of 40 messages right (32 needed). The LLM mixes up who did what |
| 2 | relations between memories | **SKIPPED** (decided by the user; not a failure) | not measured | not tested | it needs the same kind of extraction as Step 1, and Step 0 found only 16 missing chunks that it could help (ceiling .023) |
| 3 | learn from rewritten questions (second try; the first failed the leak check) | **HARMFUL** by the rule, the loss is not significant | -.012 [-.025, -.000], p .057; asked again in other words -.009, p .32 | yes (-.015; asked again +.003) | rewrites find 28 of 131 missing chunks, but the teacher gives only about 2 of them a +1; its many -1 push down chunks that other questions need. Searching with the rewrites is worse too (-.012, p .027) |

## Leads for the final report (not results)

- **Questions with several right chunks** (from Step 4): two-step recall gained +.019 there, interval -.002 to +.041, p .12, 92 questions. Not shown, only a lead. Step 0 also showed that these questions lose the most chunks.
- **The answer often comes in the turn after a chunk that was found** (from Step 6): 58 against 36, 60 against 33, 62 against 34 in the three seeds, only in questions with one right chunk, not corrected for many tests.
- **Only the fields that work** (from Step 1): with the second prompt "event" and "who" were right in 34 of 34 cases. Seen after the fact; whether they help the search was not measured. **Followed up in Step 1B: 24 of 27 on new chunks, just below the limit.**
- **Perfect rewards help when a fact is asked again** (from Step 3): ORACLE +.053 [+.037, +.072], p .0001, with rewrite 5; for new questions only +.006, p .35. An upper limit, not a real system; hit@1 was not measured. The teacher is what is missing.
- **The -1 may do more harm than good** (from Step 3): about 13 of the 14 right chunks lost per seed had a -1 from another question. Counted after the result, not tested.
