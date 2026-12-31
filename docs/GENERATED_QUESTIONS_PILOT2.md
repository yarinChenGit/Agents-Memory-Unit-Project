# Generated questions: second pilot

*24 December 2026. Plan and frozen rule: `docs/PLAN_GENERATED_QUESTIONS.md` (exact frozen text: `colab_genq/PLAN_frozen_2.md`). Only the writing was tested: no real question was used, nothing was scored, the SNN learned nothing.*

## Result: the check FAILED, so the experiment ends

The rule needs all three, and says that a second fail ends the experiment.

| 30 questions | found | needed | |
|---|---|---|---|
| answered by their own chunk | **28** (first pilot: 19) | at least 24 | passed |
| copy a distinctive word | 1 | at most 3 | passed |
| **vague** | **11** | at most 8 | **failed** |

- 10 of the 11 vague verdicts were sure. If the unsure one were wrong, 10 would still be too many.
- If all 9 unsure "specific" verdicts went against the questions, 19 would be vague.
- 18 of 30 are both answered and specific.
- 30 questions are a rough check: 11 of 30 means a true share of about 22% to 54%.
- The first pilot counted 22 questions as not specific, with a slightly different definition ("points to this chunk rather than to many others"), so the two numbers are not strictly comparable.

## The run

- **Machine: Google Colab, free Tesla T4, run once, 13:00 to 13:06.** All frozen files matched their hashes. Lambda was prepared as a second path but no pilot ran there; its setup job (377924) was cancelled.
- Qwen3-8B-AWQ, vLLM 0.35.0, torch 2.14.0, transformers 5.24.1, Python 3.13.18. Loading 228 s, writing 117 s in two steps.

| 60 chunks | |
|---|---|
| with questions | 38 (122 questions) |
| **without questions** | **22:** 20 all deleted by the LLM in step 2, 1 all dropped by the script, 1 none written |

- 210 questions written in step 1, 144 left after step 2, 22 dropped by the script (11 copied a distinctive word, 9 had a quote that is not in the chunk, 5 duplicates; some for two reasons).
- **The LLM did not sort out reactions well.** It wrote NONE for only 1 of 60 chunks in step 1. In step 2 it deleted most reactions, but also chunks with real content (232: a bad experience on a hike; 1323: saving a family from a fire). Other reactions kept their questions.
- Sample: 10 direct, 10 paraphrased, 10 indirect. Conversation 1 had too few chunks with questions, so the conversations are not balanced (10, 6, 14), as the plan allows.

Files: `colab_genq/out/` (`pilot2.json`, `genq2.log`, `installed_colab.txt`, `sample30_2.json`, `review30_2.json`). Review: `docs/REVIEW_GENERATED_QUESTIONS_PILOT2.md`.
