# Step 0: setup and failure map

## Part A. Fixed before any run (24 December 2026)

*Exact copy: `docs/ideas/PRE_0.md`; its hash is in `results/ideas/FROZEN_0.json`.*

**Data.** LoCoMo conversations 0-2, 383 questions, 519 right chunks. Per conversation is the main setting, pooled the second. SNN seeds 1-3; measures are averaged over the seeds for each question first. `PYTHONHASHSEED=1`.

**S0.** BM25 + dense + SNN, 50 chunks each, settings of `tuning/locomo.json`, RRF, top 20. These settings were chosen on the same 383 questions, so S0 may look slightly too good.

**Stop rule.** For every question, seed and setting the rebuilt merged top 20 must equal `colab_lists/out` in content and order, and mean recall@20 must round to .816 (per conversation) and .793 (pooled). If not, stop.

**Merge options.**
- x1: today's weights. x2: the SNN's weight doubled (pooled: 0.5 becomes 1.0). x2 is only reported.
- Reserved places R: take the merged top 20 at x1. Walk down the SNN's own list and collect the first R chunks that are not in that top 20. They replace the last places, in SNN order. If the SNN has only r < R such chunks, only the last r places change.

**Choice of R.** Per conversation, S0, all 383 questions, three seeds. Cost = mean recall@20 at x1 minus mean recall@20 with R. Take the largest R of 1, 2, 3, 5 with a cost of at most 0.005 (not rounded). If none qualifies, stop and ask the user. The pooled cost is reported and decides nothing.

**Planted chunks.** For every seed and every right chunk that is missing from S0's top 20: move it to place 1, 3 or 5 of the SNN's list (the others keep their order, the list stays 50 long), merge again, and see if it is in the final top 20. Share that gets through for x1, x2 and each R. This uses gold labels on purpose; it is a ceiling check.

**Tests.** Difference per question, 10,000 bootstrap draws over questions for the 95% interval, two-sided sign-flip test with 10,000 draws, fixed seeds.

**Leaving one conversation out.** Settings are chosen by mean recall@20 over the questions of two conversations and tested on the third. Ties go to the setting listed first; settings are listed from closest to today's system to farthest.

**Testing the harness.** (a) A copy of S0 as the idea: gain exactly 0, no finds, no losses. (b) 20 questions, drawn with seed 0 from those with a missing right chunk in seed 1: one missing right chunk is put first in the merged list. The gain must equal the value calculated by hand, its interval must be above 0 and p < .05.

**Smallest visible gain.** Simulation with the 383 questions and their real numbers of right chunks. A system finds one more right chunk in some questions that have a missing one, and loses one in a share of 0, 1, 2 or 4% of the questions that have one to lose. For each loss share: the smallest mean gain in recall@20 that the sign-flip test finds (p < .05) in 80% of 1,000 simulated runs.

**Final ranking.** gte_mb, A0+A3, on S0's top 20 per conversation: hit@1 and recall@5. The missing scores come from one Colab session, accepted only if 500 cached scores are reproduced within 0.001.

**Failure map.** One row per question and right chunk, per conversation. Ranks for each seed, "below 50" where a list ends. "Missing" = not in the top 20 in at least 2 of 3 seeds. "Lost in the merge" = missing, although it is in the SNN's top 20 (same seeds). Reasons: the rules of `embed_diag.py`, applied to each right chunk; the wrong chunk they compare with is the first wrong chunk of the merged list (seed 1). The next rule that also matches is shown as the second reason.

**List length.** The top 20 before reranking with 100 chunks per search (MemoryUnit's default) against 50, on the tuning questions, both settings, three seeds. Reported only.

**What I expect** (guesses): x1 lets through under 10% of the chunks planted first, and x2 many more; R = 1 or 2 is chosen; the smallest visible gain is 0.015-0.02; the largest group of missing chunks is low in all three lists, not lost in the merge; 100 instead of 50 changes the top 20 in some questions but hardly moves recall@20.

**How the idea with the most room is picked.** For each idea: the number of missing right chunks of the kind it aims at, from the map (reason, question type, cue words, lost in the merge), as named in the table of the master file. This is a count, not a promise. The later step files are not read for it.
