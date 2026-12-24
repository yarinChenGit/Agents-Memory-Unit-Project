# Status

*Updated 24 December 2026 by the manager.*

## Running
Nothing.

## Finished
| what | result | questions |
|---|---|---|
| **Held-out check of A0+A3** | **passed in both settings, run once:** hit@1 .561 → .604 per conversation, .554 → .597 pooled (✓). A0+A3 is adopted for LoCoMo by the rule. Reviewed: `docs/REVIEW_HELDOUT.md` | 1,152 held-out |
| **Laptop timing of A0+A3** | **Final: 4.00 s per question on average, within the 5 s limit** (valid retest after 30 quiet minutes). First timing, right after a long job: 5.35 s | 12 tuning |
| **Long learning, five passes** | **no gain by its rule** (pass 5 - pass 1: -.003, p .68). 1,794 live pairs. Reviewed | H_q and conversation 9, exploratory |
| Study: what only the SNN finds | on LoCoMo the SNN acts like an extra vote for dense; centred dense without neurons does about the same. Reviewed | tuning |
| **Fair LIMIT test** | **a plain search with the same clues equals the SNN on all 200 queries (0.988): the neurons are not needed for the LIMIT gain, within 2 points.** Reviewed | LIMIT tuning |
| Three small experiments | speaker gate helps recall@20 (+.019), but a plain search does as well; memory trace: no gain; LIMIT: SNN beats a weaker phrase search. Reviewed | tuning |
| Review of the context work and the timing | numbers confirmed, no leak found; strong caveat on the timing: `docs/REVIEW_CONTEXT_RERANK.md` | - |
| Context formats W1, W2, R3 | none beats A0+A3; dropped | tuning |
| Neighbour bonus with A0+A3 | failed its rule (recall@5 +.017, p .053; hit@1 -.005); dropped | tuning |

## Open
- The speaker gate's effect on the final answer (`docs/PLAN_NEXT_TESTS.md`, draft).
- LongMemEval: the user said wait; nothing downloaded. MemReranker-4B: plan only.
- A0+A3 is adopted, but the default code (`MemoryUnit`, `TextReranker`) does not use it yet. Changing it needs the user's OK.

## Waiting for the user
1. Should A0+A3 with gte_mb be built into the default code?
2. Decisions 2, 4, 6 and 7 at the end of `docs/NIGHT_LOG_2026-12-24.md`.

## Live-scoring budget
- **1,915 used**: 121 before, 1,794 by long learning (its ceiling: 3,500). That experiment is finished.
- **Every other job:** the limit is 300 in total, so live scoring is now refused. The user decides if that should change.

## Do not edit (evidence for the held-out check, which is finished)
`docs/PLAN_HELDOUT.md`, `results/bonus/decision.json`, `hybrid_memory/heldout_check.py`, `hybrid_memory/bonus_test.py`,
`hybrid_memory/context_text.py`, `colab_lists/out/lists_*.npz`, `colab_heldout/manifest.json`
