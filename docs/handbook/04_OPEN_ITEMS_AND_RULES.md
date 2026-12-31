# Open items, rules and disagreements

## 1. Working rules (read before running anything)

| rule | source |
|---|---|
| **New files only.** Never change, move or delete existing files or results | `docs/RECAP_2026-12-15.md` §6 |
| **No commits.** The user commits | same |
| **One heavy job at a time** on the laptop | same |
| **Ask first**, with a time estimate, before anything over 30 minutes and before **any** Colab run | same, and the user's handbook brief |
| **At most 300 live-scored pairs in total**, across all runs, counted from after the 15 December confirmation. Enforced by `hybrid_memory/live_budget.py`. Stop and ask before going over; never reset the count. **One exception, approved by the user on 24 December:** the long-learning experiment (`stream_long.py`) may bring the total to 3,500 (first approved as 1,200, raised the same day). The user applied the change by hand (`docs/long_stream_limit.patch`). **Final count: 1,794 pairs used by that experiment; the shared count is 1,915.** So live scoring for every other job is now refused until the user decides otherwise. Every other job keeps 300, so it is refused once the shared count reaches 300 | same; user, 24 December |
| Colab versions are pinned: `transformers==4.57.6`, `huggingface-hub==0.36.2`, `tokenizers==0.22.2` | same, §2 |
| Score in fp32 only; fp16 and int8 changed rankings | `docs/RERANKER_CHOICE.md` §4–5 |
| An answering reranker must take ≤ 5 s per question on **both** LoCoMo and LIMIT, on the laptop | same, §4 |
| **Tune only on tuning questions:** LoCoMo conversations 0–2 and the 200 LIMIT tuning queries. Report on the rest | `docs/HYBRID_RESULTS.md` §2 |
| Gold labels never teach the real system. Oracle runs must be labelled as an upper bound | `PROMPT_2…md` §3.5 (git HEAD) |
| ✓ only if the 95% interval excludes 0 **and** p < .05 | `docs/GTE_RESULTS.md`, introduction |
| Measure a short pilot before giving a time estimate | `PROMPT_2…md` §6 |
| Keep the laptop awake for long runs: `powercfg /change standby-timeout-ac 0`, or `keep_awake.ps1` | `docs/HYBRID_RESULTS.md` §11 |

"New files only" means: to change behaviour, add a new module that wraps the old one, as `plastic_snn.py` does.

## 2. Known issues

1. **The live-scoring budget covers `LiveCache` only** (all stream runs). It is a total across runs and models, counted in `results/live_budget.json` (`live_budget.py`, added 23 December). **Three gaps, still open:**
   - The MiniLM code in `rerank.py` (`BenchReranker`, used by the old benchmarks, and `TextReranker`, used by `MemoryUnit`) scores on the laptop without counting.
   - `ContextReranker`, the new default of `MemoryUnit`, scores gte_mb pairs without counting: up to 40 per question, more with learning on.
   - `rr_speed.py` (the speed test) calls the scorer directly and is not counted either.

   Before the budget existed:
   - The confirmation alone scored 1,760 pairs (checked: sum over `logs/stream_confirm.log`).
   - The miss log holds 3,224 gte_mb pairs over all runs so far, tuning included (checked). `live_gte_mb.npz` holds 3,190 pairs.

   Since then, teacher exploration (23 December) has used 121 of the 300 pairs; both counts above are 121 higher now.
2. **`MemoryUnit` is up to date since 24 December** (gte_mb, A0+A3, new teacher rule, learning off). Still open:
   - It uses the plain SNN, not `PlasticSNN`, so only word learning is available.
   - `ingest_file` sets no date or session, so chunks from files are reranked with A0 alone.
   - The speed through `MemoryUnit` is 2.46 s per question on LoCoMo (`docs/UNIT_SPEED.md`); LIMIT, learning with the real model and other SNN seeds were not tested.
   - `reward_params` written for the old rule raise an error with gte_mb and learning on.
3. **Three old files were removed on purpose** (`PROMPT_2_build_the_hybrid_SNN_memory.md`, `TPAM_SNN_project_summary.pdf`, `promet1.pdf`). No code reads them, and `README.md` no longer lists them.
4. **Work up to the held-out check is committed** (`b9d3131`, 24 December). The new default code and the generated-questions work are not (`git status`).
5. **The word group ignores η on LoCoMo**, because `group_norm` divides it by its own maximum. Tuning η for (b) there is pointless (checked: identical rows in `logs/stream_tune_within.log`).
6. **The teacher gives mostly −1 on LoCoMo:** about 9 for every correct +1 (`docs/RERANKER_CHOICE.md` §10).
7. **OneDrive can lock files.** The first timing run died with a `PermissionError` while saving (`logs/stream_time.log`).
8. **Session dates come from `data/locomo/locomo10.json`**, which is now in the project. `context_text.py` stops if it does not match `work/chunks.json` turn by turn.
9. **`assoc_layer.py` depends on Python's random hash order.** It numbers words while looping over a set, so runs with associations can differ slightly from one process to the next. Set `PYTHONHASHSEED` before Python starts, as `stream_long.py` now requires. The code itself is not fixed. Older stream runs used an unknown seed.
10. **`bm25.py` can break ties differently on different machines.** It cuts equal scores at rank 50 with `argpartition`; this is the likely cause, not proven. Lists built on Colab differed from the laptop's in the top 30 for 33 of 383 questions pooled and 99 of 383 per conversation. Build BM25 and dense lists on the laptop only.
11. **The held-out code does not check the speed rule.** `heldout_check.py decide` never reads `speed.json`, and the freeze leaves out the cached A0 scores and some code (`docs/REVIEW_CONTEXT_RERANK.md`). Condition 4 must be checked by hand. (Done for the run of 24 December; the reviewer found no harm from the gaps.)
12. **Two test questions have exact copies in the learning stream:** H_q questions 1095 and 1132 equal stream questions 1127 and 1107. This affects every stream experiment (02 §5–8, §14, §15). Removing them did not change the decision of §15; the older ones were not recomputed.
13. **The exception to the live limit is still open** in `live_budget.py`: 1,585 pairs are left for `long_stream`, although that experiment is finished.
14. **The slide deck contains wrong numbers** (§5, rows 3–5). Correct them before reusing the slides.

## 3. Next steps

Shown to the supervisors (`docs/RECAP_2026-12-15.md` §5; slide 8):

1. **More benchmarks**, especially long conversations and agent memory.
2. **Find what the others miss.** Focus the SNN's learning on right chunks that BM25 and dense rank low.
3. **Stronger learning, re-tuned inside a conversation.** A first round of this is already done (02 §7–8).

**Finished on 23 December: teacher exploration.** The teacher also graded cached chunks at ranks 21–100 of each search. No gain with gte_mb as teacher (02 §14). The variant with random chunks was not run.

Under discussion, **not started** (`RECAP` §6):
- **Team teacher** (mean of gte_mb and yuanbao06). Its tuning scores are cached; stream pairs would need a Colab run.

The supervisors' feedback is not recorded: the recap says "[to be added]".

## 4. Open questions

| question | why it matters | source |
|---|---|---|
| How much would a better teacher help? | the oracle's gain is ✓, the real teacher's is not | 02 §8 |
| Can learning transfer to an unseen conversation at all? | no sign of it in the confirmation, even with the oracle. The pilot has one isolated ✓: weak start, (e), oracle, fused R@10 +0.017, p .047, among many tests | 02 §8; `pilot_summary.json`, `weak\|e\|oracle` |
| Is the LIMIT gain more than phrase matching? | **answered on 24 December, tuning queries: no.** A plain search with the same clues and cut gives the same recall. Not tested on the report queries | `SYSTEM_WALKTHROUGH.md` §9; 02 §16 |
| Would simply turning dense down on LIMIT do the same? | BM25 + dense uses equal weights | `proggres.md` §6 |
| Would embedding "[date] speaker (replying to …): text" fix dense failures? | date questions are 18.4% of them, neighbouring-turn context 10.8% | `EMBEDDER_EXPLAINED.md` §B3, §B6 |
| Would a population code from several embeddings beat one? | a way to bring in new information | `SYSTEM_WALKTHROUGH.md` §9 |
| Do the learning results hold for other SNN seeds? | only seed 1 was run | `STREAM_RESULTS.md`, title |
| How does the teacher do on LIMIT report queries? | 40,836 pairs are not scored; needs Colab | `RERANKER_CHOICE.md` §11 |
| Does better retrieval give better LLM answers? | never measured | `HYBRID_RESULTS.md` §10 |
| How would TPAM do with gte_mb? | the TPAM rows are MiniLM-era | 02 §11 |

## 5. Disagreements between documents

"Used" = what this handbook follows.

### Errors in current documents
| # | topic | one source says | another says | used |
|---|---|---|---|---|
| 1 | Settings behind the +0.048 re-tune | `RECAP` §4: c η 0.5, g_A 3; d a_max 2 | `tuning/locomo_stream_within.json` and `confirm_summary.json`: c η 1.0, g_A 1.0; d η 0.2, a_max 4. The recap's values are the best (c) and the best (d) **alone** | JSON. **Fixed in `RECAP` on 23 December** |
| 2 | Number of settings tried | `RECAP` §4: 27 | `results/stream/tuning_within_log.json`: 26 rows: 24 with learning, 2 without | 26 rows. **Fixed in `RECAP` on 23 December** |
| 3 | "SNN starting blank, gte" on the unseen conversation | slide 7: +5.9 ✓ and +1.9 | `pilot_summary.json`, `STREAM_RESULTS.md`: +0.049 ✓ and +0.017 (p .13) | JSON |
| 4 | "Population code, gte" | slide 7: +4.2 / +4.0 / −0.5 / +1.0 | those are the numbers of condition (e), associations **plus** adapter. (d) alone: +4.3 ✓ / +3.8 (no ✓) / −0.5 / +0.8 | JSON; it is (e) |
| 5 | `pre` in the learning rule | slide 5: 1.0 for a name, 0.5 for a plain word; example with η 0.1 | `snn_memory.py`: `pre` = 1 / number of content words; η is 0.5 and 0.1 is the word **gain**. 1.0 / 0.5 are entity storage weights | code |
| 6 | Name of the presentation | `RECAP`: `docs/presentation_2026-12-15.pdf` | the folder has `docs/Hybrid spiking memory for LLM agents.pdf` | the existing file |
| 7 | Unseen conversation after the re-tune | `RECAP` §4: every learning condition flat or slightly negative | true for fused R@20; hit@1 is 0 to +0.006, none significant (`confirm_summary.json`) | JSON |
| 8 | Confirmation conditions | `RECAP` §4 shows three | the JSON has five. Left out: (e) ×1, and (c) ×2, whose fused R@30 gain is ✓ | JSON |
| 9 | "−1 on evidence 0.5%" | `RECAP` §2 gives it without a dataset | LoCoMo only. On LIMIT 1 of 3 (`teacher_final.json`) | JSON |
| 10 | "SNN all groups" = "population only" per conversation, and the ✓ rule | `RECAP` §3: open checks | `GTE_RESULTS.md`, introduction: both resolved (the gains are 0; the rule is adopted) | `GTE_RESULTS.md` |
| 11 | Stronger re-tune inside a conversation | slide 8 and `RECAP` §5: a next step | `RECAP` §4: a first round is done and confirmed | done once; more is open |
| 12 | Live-scoring cap | `PLAN` addendum (and the code until 23 December): 300 per run | `RECAP` §6: 300 in total | 300 in total |

### Older documents overtaken by newer results
| # | topic | older | newer (used) |
|---|---|---|---|
| 13 | Does the SNN help on LoCoMo after reranking? | `HYBRID_RESULTS.md`, `BENCHMARKS_EXPLAINED.md`, `proggres.md`: no | `GTE_RESULTS.md`: recall yes per conversation; hit@1 a tie |
| 14 | Does reranking hurt LIMIT? | same documents: yes, 0.966 → 0.726 | only with MiniLM; gte_mb 0.961, not significant |
| 15 | Does any reranking help on LIMIT? | `RERANKER_CHOICE.md` §8 (tuning questions): never | report questions: recall@10 +0.006 ✓; recall@2 no |
| 16 | LoCoMo hit@1 with MiniLM | `README.md`: "ties the standard hybrid" | `locomo_perq_tests.json`: significantly **worse** then (−0.011, p .005; pooled −0.009, p .029) |
| 17 | Teacher | `RERANKER_CHOICE.md` §6, then §9 (team) | its §10: z-scored gte_mb alone |
| 18 | Size of the pilot | `PLAN` §6.3: 5 orders × 3 seeds, all conditions from two starts | `STREAM_RESULTS.md`: 5 orders × 1 seed; other starts only for (e) |
| 19 | Rerank depth in the stream | `PLAN` §6.2: top 30 | `PLAN` addendum and `stream_eval.py`: top 20 |
| 20 | Old MiniLM score on LIMIT tuning queries | `RERANKER_CHOICE.md` §6 compares with 0.823 (depth 30) | the old LIMIT depth was 100, which gave 0.782 (same file, §3c). Both are right; name the depth |

### Naming traps, not errors
| # | topic | detail |
|---|---|---|
| 21 | Conversation numbers | older docs and the memory names `conv1`–`conv10` count from 1; code, `RECAP`, `PLAN` and `STREAM_RESULTS.md` count from 0 (05) |
| 22 | Learning scores in tuning | `tuning/locomo_learning.json` shows 0.845 → 0.848, the walkthrough §6 shows 0.835 → 0.841. No conflict: the JSON value equals the mean of the two halves A′ and B′ in `logs/learning_tune_locomo.log` |
| 23 | Number of tests | `CLAUDE.md` and `HYBRID_RESULTS.md` say 14. That was before `tests/test_plastic.py`; then 25, with `tests/test_live_budget.py`; now 45, with `tests/test_default_rerank.py` (one of them runs the real model and only when asked) |
