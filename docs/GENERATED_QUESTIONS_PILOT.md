# Generated questions: pilot

*24 December 2026. Plan and frozen rule: `docs/PLAN_GENERATED_QUESTIONS.md`. Only the writing was tested: no real question was used, nothing was scored, the SNN learned nothing.*

## Result: the check FAILED

| | found | needed |
|---|---|---|
| questions answered by their own chunk | **19 of 30** (63%, 95% interval 46% to 78%) | at least 24 |
| questions that copy a distinctive word | 1 of 30 | at most 3 |

- 7 of the 30 verdicts were unsure. Even if all of them counted as good, it would be 22, so the check fails either way.
- Only 8 of 30 point clearly to their own chunk; 5 of 30 are good on all points.
- By the plan, the prompt may be improved **once**, and 30 new questions are judged. A second fail stops the project.

## Numbers

- Qwen3-8B-AWQ, vLLM 0.35.0, float16, free Colab T4. 60 chunks gave 280 questions: 56 chunks with 5, 4 chunks with none. 4 questions were written again, none dropped.
- **Time:** install 2 min 48 s, model download and loading 3 min 45 s, writing **25 s** (188 tokens per second). The whole run took 7 min 14 s.
- **All 1,451 chunks:** about 10 minutes of writing, 17 with setup (calculated from the pilot).

## Main errors

1. **8 questions are about the previous message, not the chunk.** The chunk is often only a reaction ("Wow, Mel. That must've been breathtaking!").
2. **22 are too vague:** "What activity did Maria do that affected her recently?"
3. Some use undefined words ("the event") or invented content.

Part of this comes from the prompt: one question in its worked example relied on the previous message, and it never showed a reaction that should give NONE.

## One change before the run

A test with a fake LLM showed that numbered lines ("1. DIRECT: ...") were rejected. This was fixed and the code frozen again before the LLM ran. The rule's hash did not change.

Files: `colab_genq/` (code, 60 chunks, `FROZEN.json`), `colab_genq/out/` (`pilot.json`, `sample30.json`, `review30.json`), `hybrid_memory/genq_export.py`. Reviews: `docs/REVIEW_GENERATED_QUESTIONS_PILOT.md` (the 30 questions), `docs/REVIEW_GENERATED_QUESTIONS_RULE.md` (the rule; its proposals are not applied).
