# Results

*Status 23 December 2026. Unless a table says otherwise, its numbers were **checked** against the result file named under it. "p" is the sign-flip permutation p. **✓ = the 95% interval excludes 0 and p < .05.** "Proposed" = BM25 + dense + SNN, merged by RRF.*

## 0. What is current

| result | status | source |
|---|---|---|
| Benchmarks with gte_mb@20 (§1–3) | **current** | `results/gte_mb/`, `docs/GTE_RESULTS.md` |
| Retrieval without a reranker (§1–3) | **current** (unchanged since 2 December) | same, and `results/*_results.json` |
| Answering model and teacher (§4) | **current** | `results/reranker_choice/` |
| Stream learning (§5–8) | **current**; confirmation in §8, teacher exploration in §14, five passes in §15 | `results/stream/` |
| Teacher exploration (§14) | **current**; no gain with the real teacher | `results/stream/explore_summary.json` |
| Reranking the top 20 with context (§13) | **confirmed on held-out questions (24 December): A0+A3 is adopted for LoCoMo**; the comparison of formats is on tuning questions | `results/heldout/`, `results/context_rerank/` |
| Practice questions written by an LLM (§17) | **first pilot failed its check** (24 December); no retrieval result exists | `docs/GENERATED_QUESTIONS_PILOT.md` |
| θ experiments (§9) | valid, exploration only | `results/theta_0.2/`, `results/theta_0.4/` |
| Every "+ rerank" row with MiniLM (§10) | **superseded** | `docs/HYBRID_RESULTS.md`, `HYBRID_TABLES.md`, `proggres.md` |
| A/B learning with the MiniLM reward (§10) | **superseded** by the stream experiments | `results/*_learning*.json` |
| TPAM results (§11) | history; a reference only | `work/locomo_results_new_*.json` |

## 1. LoCoMo

1,152 report questions (conversations 3–9, 0-based). SNN rows are means of 3 seeds.

### Per conversation (one memory per conversation)
| method | hit@1 | recall@5 | recall@10 |
|---|---|---|---|
| BM25 | 0.319 | 0.480 | 0.547 |
| dense | 0.365 | 0.568 | 0.661 |
| SNN alone (= population code here) | 0.312 | 0.508 | 0.616 |
| BM25 + dense | 0.364 | 0.547 | 0.636 |
| proposed | 0.363 | 0.551 | 0.656 |
| BM25 + dense, gte_mb@20 | 0.556 | 0.692 | 0.733 |
| **proposed, gte_mb@20** | **0.561** | **0.710** | **0.756** |

### Pooled (one memory, 5,882 turns)
| method | hit@1 | recall@5 | recall@10 |
|---|---|---|---|
| BM25 | 0.310 | 0.459 | 0.524 |
| dense | 0.359 | 0.550 | 0.642 |
| SNN alone | 0.302 | 0.484 | 0.584 |
| BM25 + dense | 0.358 | 0.533 | 0.640 |
| proposed | 0.360 | 0.543 | 0.645 |
| BM25 + dense, gte_mb@20 | 0.559 | 0.692 | 0.731 |
| **proposed, gte_mb@20** | **0.554** | **0.696** | **0.737** |

Source: `results/gte_mb/locomo_results.json`, `report`; also `docs/GTE_RESULTS.md`, "locomo: report questions".

### Proposed − (BM25 + dense), both with gte_mb@20
| setting | hit@1 | recall@5 | recall@10 |
|---|---|---|---|
| per conversation | +0.006 [−0.004, +0.016], p .29 | **+0.018 [+0.006, +0.031], p .004 ✓** | **+0.023 [+0.010, +0.037], p .001 ✓** |
| pooled | −0.005 [−0.015, +0.004], p .29 | +0.004 [−0.007, +0.014], p .48 | +0.005 [−0.006, +0.017], p .35 |

### Proposed with gte_mb@20 − proposed with the old MiniLM@30
| setting | hit@1 | recall@5 | recall@10 |
|---|---|---|---|
| per conversation | +0.041, p < .001 ✓ | +0.041, p < .001 ✓ | +0.024, p < .001 ✓ |
| pooled | +0.035, p .002 ✓ | +0.031, p < .001 ✓ | +0.010, p .14 |

Source for both tables: `results/gte_mb/tests.json`, `locomo`.

### Proposed − (BM25 + dense), no reranker
| setting | hit@1 | recall@5 | recall@10 |
|---|---|---|---|
| per conversation | −0.001, p .97 | +0.004, p .53 | **+0.020, p .004 ✓** |
| pooled | +0.003, p .73 | +0.010, p .063 | +0.005, p .33 |

Source: `results/locomo_perq_tests.json`, `report` rows.

**Reading.** The SNN adds recall when each conversation has its own memory. It does not change which chunk comes first. In the pooled memory it adds nothing measurable.

Results for each single conversation are not tabulated in any doc. The rows are in `results/gte_mb/locomo_perq.csv`.

## 2. Full LIMIT

50,000 documents, 800 report queries, exactly 2 right documents each.

| method | recall@2 | recall@10 | recall@100 |
|---|---|---|---|
| BM25 | 0.925 | 0.947 | 0.963 |
| dense | 0.005 | 0.016 | 0.034 |
| BM25 + dense | 0.419 | 0.931 | 0.958 |
| SNN alone, all groups | 0.995 | 0.995 | 0.996 |
| SNN entity group only | 0.996 | 0.996 | 0.996 |
| **SNN population group only** | **0.004** | 0.010 | 0.032 |
| proposed, no reranker | 0.966 | 0.988 | 0.999 |
| proposed, MiniLM@100 (old) | 0.726 | 0.929 | 0.999 |
| proposed, MiniLM@20 | 0.773 | 0.966 | 0.996 |
| BM25 + dense, gte_mb@20 | 0.919 | 0.945 | 0.946 |
| **proposed, gte_mb@20** | **0.961** | **0.993** | 0.996 |
| SNN alone, gte_mb@20 | 0.975 | 0.994 | 0.996 |

Source: `results/gte_mb/limit_results.json`, `report`.

| comparison | recall@2 | recall@10 |
|---|---|---|
| proposed − (BM25 + dense), both gte_mb@20 | **+0.042 [+0.028, +0.056], p < .001 ✓** | **+0.048 [+0.034, +0.064], p < .001 ✓** |
| proposed: gte_mb@20 − no reranker | −0.005 [−0.014, +0.003], p .26 | +0.006 [+0.001, +0.011], p .023 ✓ |
| proposed: gte_mb@20 − MiniLM@100 | +0.235, p < .001 ✓ | +0.065, p < .001 ✓ |
| … part from the shorter list (MiniLM 100 → 20) | +0.047, p < .001 ✓ | +0.037, p < .001 ✓ |
| … part from the model (at depth 20) | +0.188, p < .001 ✓ | +0.027, p < .001 ✓ |

Source: `results/gte_mb/tests.json`, `limit`.

**Reading.**
- The SNN's LIMIT gain is real and survives reranking. **It comes from a name match with a cut-off and needs no neurons:** on the 200 tuning queries, before reranking, a plain search with the same clues gives the same recall@2 (0.988; §16).
- Before reranking, about 92% of the gap to BM25 + dense is repair of the harm done by dense; over BM25 alone the gain is 0.041. This share does not apply to the +0.042 after gte_mb.
- **It is phrase matching.** LIMIT's items are capitalised names, so entity neurons match "Joshua Trees" as one unit. The population code, which sees only the embedding, does not beat dense: recall@2 a tie near zero (−0.001, p .76), recall@10 significantly worse (−0.006, p .013; `results/limit_perq_tests.json`). **Do not claim that the SNN escapes the embedding limit.**
- The best LIMIT score measured is the SNN alone without a reranker.
- Recall@100 after a depth-20 rerank is limited by the cut, so small drops there mean nothing.

## 3. limit_small

46 documents, 800 report queries. Only recall@2 is informative.

| method | recall@2 |
|---|---|
| BM25 | 0.991 |
| dense | 0.166 |
| BM25 + dense | 0.477 |
| SNN alone, all groups / entity only | 0.999 / 0.999 |
| SNN population only | 0.145 |
| proposed, no reranker | 0.993 |
| proposed, MiniLM@100 (old) | 0.981 |
| BM25 + dense, gte_mb@20 | 0.995 |
| **proposed, gte_mb@20** | **0.995** |

- Proposed vs BM25 + dense with gte_mb@20: a tie (p 1.0).
- gte_mb@20 vs old MiniLM@100: +0.014, p .001 ✓.
- Population only vs dense: −0.020, p .007, so the code is significantly **worse** than the embedding it comes from.

Sources: `results/gte_mb/limit_small_results.json`, `tests.json` (`limit_small`); last line `results/limit_small_perq_tests.json`.

**Reproduction.** The rerun reproduced all 106,470 old MiniLM rows exactly (`docs/GTE_RESULTS.md`, "Reproduction check"; copied, not recomputed).

## 4. Reranker and teacher choice

All choices used **tuning questions only** (LoCoMo conversations 0–2, 383 questions; 200 LIMIT queries).

### Answering model
| model | LoCoMo per conv. hit@1 | LoCoMo pooled hit@1 | LIMIT recall@2 | seconds per question, LoCoMo / LIMIT | ≤ 5 s on both |
|---|---|---|---|---|---|
| MiniLM-L6 @30 | 0.538 | 0.540 | 0.823 | 0.14 / 0.32 | yes |
| **gte_mb @20 (chosen)** | **0.564** | **0.556** | **0.980** | **1.13 / 3.45** | **yes** |
| gte_mb @30 | 0.564 | 0.559 | 0.980 | 1.69 / 5.18 | no |
| yuanbao06 @30 | 0.611 | 0.595 | 0.970 | 13.0 / 26.2 | no |

Source: `results/reranker_choice/analysis.json`, `answering`; times from `docs/RERANKER_CHOICE.md` §4. All eight models are in its §3.

- On tuning questions gte_mb beat MiniLM significantly only on LIMIT (+0.157, p < .001). LoCoMo was not significant (+0.026, p .22). The larger report set (§1) later showed a significant LoCoMo gain. (Tuning tests: `docs/RERANKER_CHOICE.md` §3d, copied.)
- yuanbao06@30 is better on LoCoMo (+0.047 per conversation, p .020) but far too slow (same section, copied).

### Teacher: how often its rewards are wrong
| question set | teacher | +1 per question | wrong +1 | −1 per question | wrong −1 |
|---|---|---|---|---|---|
| LoCoMo report, 1,152 | **gte_mb rule** | 0.44 | **21.0%** | 3.00 | 0.5% |
| LoCoMo report, 1,152 | old MiniLM rule | 1.86 | 65.1% | 2.19 | 0.6% |
| LIMIT tuning reporting half, 100 | **gte_mb rule** | 1.76 | **3.4%** | 0.03 | 1 of 3 |
| LIMIT tuning reporting half, 100 | old MiniLM rule | 2.44 | 35.7% | 0.02 | 0 of 2 |

Source: `results/reranker_choice/teacher_errors.json`.

- Precision of +1 on the tuning reporting halves: 0.730 LoCoMo, 0.966 LIMIT (`teacher_final.json`).
- LoCoMo has unlabelled relevant turns, so its "wrong" rates are upper bounds.
- Two-model team teacher vs z-scored gte_mb alone: +0.017 [−0.012, +0.046], so it was rejected (`teacher_zsingle_diagnostic.json`).
- The rule has not been measured on LIMIT report queries: 40,836 pair scores are missing (`teacher_errors.json`, `limit report`).

## 5. Stream learning: the pilot (14–15 December)

**Setup.** Pooled LoCoMo memory. 848 questions of conversations 3–8 arrive one by one; each is scored before it is learned from. Test sets that are never learned from: **H_q** (149 questions, same conversations) and **conversation 9** (155 questions, unseen conversation). 5 orders, SNN seed 1, 130 runs.

No learning, tuned start (`docs/STREAM_RESULTS.md`, copied):

| test set | hit@1 | recall@10 | fused R@30 | SNN R@10 |
|---|---|---|---|---|
| H_q | 0.523 | 0.729 | 0.798 | 0.596 |
| conversation 9 | 0.561 | 0.747 | 0.825 | 0.592 |

Change against no learning on **H_q**:

| condition | teacher | SNN R@10 | fused R@30 | hit@1 |
|---|---|---|---|---|
| (b) word R-STDP | gte3 | **+0.030, p .003 ✓** | +0.001 | −0.001 |
| (b) word R-STDP | oracle | **+0.047, p < .001 ✓** | −0.007 | −0.003 |
| (b) word R-STDP | minilm | +0.011, p .15 | +0.002 | +0.003 |
| (c) associations | gte3 | 0.000 | 0.000 | 0.000 |
| (d) adapter | gte3 | **+0.043, p .013 ✓** | −0.011 | −0.005 |
| (e) = c + d | gte3 | **+0.042, p .009 ✓** | −0.010 | −0.005 |
| (f) dense control | gte3 | 0.000 | −0.010 | +0.012 |
| (e), blank start | gte3 | **+0.065, p .001 ✓** | −0.013 | −0.001 |

On H_q nothing in the fused R@30 or hit@1 columns is significant.

The blank rows are compared with their own no-learning run, which has a lower SNN R@10 on H_q: 0.570 against 0.596 for the tuned start (`docs/STREAM_RESULTS.md`, H_q table). So +0.065 is not directly comparable with the rows above it.

Change on **conversation 9**:

| condition | teacher | SNN R@10 | hit@1 |
|---|---|---|---|
| (b) | gte3 | 0.000 | 0.000 |
| (d) | gte3 | +0.038, p .055 | +0.008, p .50 |
| (e) | gte3 | **+0.040, p .041 ✓** | +0.010, p .50 |
| (e), blank start | gte3 | **+0.049, p .019 ✓** | +0.017, p .13 |

Source: `results/stream/pilot_summary.json`.

**Retention:** the first 150 stream questions, asked again after learning from them. Mean change; no significance is reported in the doc.

| condition | teacher | SNN R@10 | fused R@30 | hit@1 |
|---|---|---|---|---|
| (b) | gte3 | +0.072 | +0.007 | +0.004 |
| (b) | oracle | +0.173 | +0.016 | +0.008 |
| (d) | gte3 | +0.031 | +0.003 | +0.008 |
| (e) | gte3 | +0.036 | +0.004 | +0.008 |

Source: `docs/STREAM_RESULTS.md`, "Retention" (copied). Even on questions it has already learned from, the final answer barely moves.

**Reading.**
- The SNN learns, but the final answer does not improve.
- (c) was effectively off: its largest weight was about 0.03. (d) sat at its size cap of 1 (`docs/STREAM_RESULTS.md`, last table, order 1; copied). The first tuning found no setting that helped (`tuning/locomo_stream.json`, `beats_no_learning`: false for c and d).
- During the stream the gte teacher's +1 were wrong about 21% of the time, MiniLM's about 65% (recomputed from `results/stream/runs/`).

## 6. The check: why the answer did not improve

For every gold chunk that learning newly brought into the SNN's top 10: was it already in the fused list without learning?

| test set | new gold chunks | already in fused top 20 | already in fused top 30 |
|---|---|---|---|
| H_q | 557 | 538 (**96.6%**) | 557 (100%) |
| conversation 9 | 373 | 352 (**94.4%**) | 373 (100%) |

Source: `results/stream/check_new_gold.json`, summed over conditions and orders. Ambiguous cases are left out: 191 of 639 on H_q, 166 of 539 on conversation 9. A case is one question in one run, not one chunk.

**The total hides one exception.** For (b) with the oracle on H_q only 45 of 59 (76%) were already in the top 20. That run supplies 14 of the 19 H_q chunks outside it; with gte3, (b) had 29 of 31 (94%). So word R-STDP with perfect rewards did find some new chunks, though fused R@30 still did not rise (same file, `by_condition`).

**Reading.** The SNN re-finds what BM25 and dense already deliver. It can only help if it finds what they miss.

## 7. The within-conversation re-tune

Tuning data only: conversations 0–2, 326 questions to learn from, 57 held out, 3 orders, teacher gte3.

| setting | fused R@20 | hit@1 |
|---|---|---|
| no learning | 0.803 | 0.561 |
| no learning, SNN weight ×2 | 0.794 | 0.544 |
| best (c) alone: η 0.5, g_A 3 | 0.822 | 0.596 |
| best (d) alone: η 0.2, a_max 2 | 0.806 | 0.585 |
| (b), word gain 0.1 | 0.797 | 0.579 |
| **(e): c η 1.0 g_A 1.0 + d η 0.2 a_max 4.0, SNN weight ×2** | **0.851** | 0.585 |

Source: `tuning/locomo_stream_within.json`, `logs/stream_tune_within.log`.

The +0.048 is the best of 26 tested rows on 57 questions: 24 with learning and 2 without. Several rows are identical (η for (b); a_max 4 and 8 for (d)), and SNN weight ×2 with learning was tried only on the best (e). §8 shows that most of it was selection luck.

## 8. The confirmation (teacher exploration followed: §14)

Test sets never used for learning or tuning, 5 orders, settings from §7. They are the pilot's test sets, so they had been looked at once before. "New gold" = gold chunks per run that are in the learned SNN's top 10 but were in neither the no-learning SNN top 10 nor the no-learning fused top 20.

**H_q** (no learning: fused R@20 0.751, fused R@30 0.798, hit@1 0.523):

| condition | teacher | fused R@20 | fused R@30 | hit@1 | SNN R@10 | new gold per run |
|---|---|---|---|---|---|---|
| no learning, SNN ×2 | – | −0.000 | 0.000 | 0.000 | 0.000 | 0 |
| (e) ×1 | gte3 | +0.007, p .50 | −0.000 | +0.007, p .63 | +0.082 ✓ | 9.6 |
| (e) ×2 | gte3 | +0.010, p .34 | +0.019, p .15 | +0.005, p 1.0 | +0.084 ✓ | 10.4 |
| **(e) ×2** | **oracle** | **+0.030, p .0005 ✓** | **+0.030, p .001 ✓** | +0.013, p .061 | +0.067 ✓ | 12.0 |
| (c) alone ×2 | gte3 | +0.012, p .15 | **+0.018, p .029 ✓** | +0.007, p 1.0 | +0.032, p .21 | 7.4 |

**Conversation 9:**

| condition | teacher | fused R@20 | hit@1 | SNN R@10 | new gold per run |
|---|---|---|---|---|---|
| no learning, SNN ×2 | – | −0.006 | 0.000 | 0.000 | 0 |
| (e) ×1 | gte3 | −0.007 | +0.004 | −0.008 | 0.2 |
| (e) ×2 | gte3 | −0.015 | +0.001 | −0.010 | 0 |
| (e) ×2 | oracle | −0.013 | +0.006 | −0.014 | 0 |
| (c) alone ×2 | gte3 | −0.001 | 0.000 | +0.001 | 0.4 |

Nothing on conversation 9 is significant. Source: `results/stream/confirm_summary.json`.

**Reading.**
- With perfect rewards, learning brings new right chunks into the list the reranker sees. So the mechanism can work on known conversations.
- With the real teacher the gain is about a third and not significant.
- hit@1 does not move significantly in any condition.
- There is no transfer to an unseen conversation. With these stronger settings even the pilot's SNN-only gain there is gone.

**Against the success criteria** (`docs/PLAN_STREAM_LEARNING.md` §10; main one: fused R@30 ≥ +0.02 with p < .05 and the real teacher): not met. The oracle run meets that number, which points to the plan's "partial success". This is the handbook's reading; the other criteria (growth over the stream, final recall@10, beating the control) were not evaluated for the confirmation.

## 9. The θ experiments (3 December, exploration only)

| θ | effect against the tuned θ |
|---|---|
| 0.2 | LIMIT worse: fused recall@2 −0.0075 full (p .002), −0.014 limit_small (p < .001). LoCoMo: no change |
| 0.4 | LoCoMo per conversation: fused recall@5 +0.003 (p .009). LIMIT: no significant change |

After the (MiniLM) reranker almost nothing remains. The tuned θ was kept. Source: `results/theta_0.2/theta_tests.json`, `results/theta_0.4/theta_tests.json`; reading in `docs/THETA_EXPERIMENTS.md`, "Summary over the three θ values".

## 10. Superseded: the MiniLM era (2–3 December)

Keep only for comparison.

| old statement | old numbers | now |
|---|---|---|
| The reranker hurts LIMIT | proposed recall@2 0.966 → 0.726 | true for MiniLM only; gte_mb gives 0.961 |
| Proposed is worse than BM25 + dense on LoCoMo hit@1 | per conversation 0.521 vs 0.532 (p .005); pooled 0.518 vs 0.527 (p .029) | a tie with gte_mb |
| The SNN adds nothing on LoCoMo after reranking | recall@10 0.732 vs 0.738 | per conversation it now adds recall ✓ |
| The teacher is wrong 67% (LoCoMo) and 40% (LIMIT) of the time | +1 on non-evidence, measured while learning | 21% on LoCoMo; 3.4% on LIMIT tuning questions |

Sources: `results/locomo_results.json`, `limit_results.json`, `locomo_perq_tests.json`, `locomo_learning.json`, `limit_learning.json`.

**The old learning experiment** (feedback on half A, test on half B; recall@10, LoCoMo pooled; `results/locomo_learning.json`):

| reward | half | SNN alone | fused | after MiniLM |
|---|---|---|---|---|
| MiniLM | A, learned from | 0.624 → 0.673 | 0.672 → 0.677 | 0.764 → 0.761 |
| MiniLM | B, unseen | 0.584 → 0.585 | 0.645 → 0.645 | 0.727 → 0.727 |
| oracle | A, learned from | 0.624 → 0.797 | 0.672 → 0.711 | 0.764 → 0.774 |
| oracle | B, unseen | 0.584 → 0.585 | 0.645 → 0.646 | 0.727 → 0.727 |

Lesson, still valid: word R-STDP memorises. Here B is made of other conversations, so it could hardly help there. With untuned settings on limit_small it did harm: SNN recall@2 on unseen questions 1.000 → 0.802 (`results/limit_small_learning_untuned_wg1_eta0.5.json`).

## 11. TPAM reference (before December)

Best TPAM pipeline (8,000 neurons, TF-IDF, MiniLM@30, 5 seeds), on the same 1,152 questions:

| setting | hit@1 | recall@5 | recall@10 |
|---|---|---|---|
| per conversation, with neighbour links | 0.530 | 0.681 | 0.746 |
| pooled, no links | 0.510 | 0.641 | 0.687 |

Source: `work/locomo_results_new_rerank_1024d_ridge3_link0.3_pooled-ridge100-link0_seeds5.json`, `heldout_convs`. TPAM has **not** been rerun with gte_mb, so it cannot be compared fairly with §1.

## 12. What has not been measured

- Answer quality of an LLM that uses the memory, and tokens saved.
- Any benchmark besides LoCoMo and LIMIT.
- Stream learning on LIMIT or with one memory per conversation, or with more than one SNN seed.
- Spiking hardware; the SNN is computed analytically and checked against a step-by-step simulation.
- LoCoMo questions cluster by conversation while the tests treat them as independent, so intervals are somewhat too narrow (`docs/HYBRID_RESULTS.md` §10).

## 13. Reranking the merged top 20 with context (23 December, tuning questions only)

383 tuning questions (conversations 0–2), pooled memory, gte_mb, cached scores. **Not a held-out result.**

**Where the right chunk is after reranking the chunk alone (A0):** first in 213 questions, in the top 20 but not first in 110, not in the top 20 in 60.

A1 = with the session date, A2 = with the previous turn, A3 = with both. "+" = mean of the two z-scores over the question's 20 chunks, equal weights, nothing tuned.

| score | hit@1 | gain over A0 | p | recall@5 | gain over A0 | p |
|---|---|---|---|---|---|---|
| A0, chunk alone | 0.556 | – | – | 0.731 | – | – |
| A1 | 0.585 | +0.029 [+0.003, +0.055] | .054 | 0.736 | +0.005 [−0.009, +0.020] | .55 |
| A2 | 0.572 | +0.016 [−0.026, +0.057] | .55 | 0.754 | +0.023 [+0.007, +0.042] ✓ | .006 |
| A3 | 0.580 | +0.023 [−0.021, +0.070] | .37 | 0.753 | +0.022 [+0.003, +0.043] ✓ | .031 |
| A0+A1 | 0.577 | +0.021 [0.000, +0.042] | .079 | 0.739 | +0.009 [−0.003, +0.022] | .19 |
| A0+A2 | 0.601 | +0.044 [+0.018, +0.071] ✓ | .001 | 0.755 | +0.024 [+0.010, +0.042] ✓ | .002 |
| **A0+A3** | **0.616** | **+0.060 [+0.034, +0.089] ✓** | < .001 | **0.761** | **+0.030 [+0.013, +0.050] ✓** | .001 |

- Context instead of the plain chunk fixes many questions and breaks almost as many (A3: 46 and 37). Added to it, it breaks few (A0+A3: 26 and 3).
- A0+A3 is the best of six options on these questions, so its gain is probably somewhat too high. The held-out check gave a smaller gain, +0.043 (below).
- This is not a contradiction to Phase A (`docs/CONTEXT_TEACHER.md`): there, context did not help the *teacher* find right chunks at ranks 21–100.
- In 47 of the 110 "not first" questions the winner is within 2 turns of a right chunk. In 20 questions read by hand, 5 winners also looked correct but are not labelled (one reader's judgement, not in a result file).

Source: `results/context_rerank/step1.json` (`python -m hybrid_memory.context_rerank step1`). Plan and decision rule for the next formats: `docs/PLAN_CONTEXT_RERANK.md`.

### New context formats W1, W2, R3: dropped (24 December, tuning questions only)

Every format starts with the session date. W1 = 1 turn before and after, W2 = 2 turns before and after, R3 = the 3 chunks most related by SNN features. Colab T4, fp32, 22,980 pairs.

| score | hit@1 | gain over A0 | gain over A0+A3 | recall@5 | gain over A0 |
|---|---|---|---|---|---|
| **A0+A3** | **0.616** | **+0.060 [+0.034, +0.089] ✓** | – | 0.761 | +0.030 [+0.013, +0.050] ✓ |
| A0+W1 | 0.606 | +0.050 [+0.023, +0.078] ✓ | −0.010 [−0.029, +0.008] | 0.763 | +0.032 [+0.016, +0.051] ✓ |
| A0+W2 | 0.606 | +0.050 [+0.023, +0.076] ✓ | −0.010 [−0.031, +0.010] | 0.769 | +0.038 [+0.022, +0.057] ✓ |
| A0+R3 | 0.582 | +0.026 [0.000, +0.052], p .088 | −0.034 [−0.057, −0.010] | 0.739 | +0.008 [−0.012, +0.029] |

- **None beats A0+A3 on hit@1 (condition 2 of the rule fixed beforehand), so all three are dropped.** A0+A3 stays the best context format.
- Used without A0, all three are worse than the plain chunk on hit@1 (0.556): W1 0.480, W2 0.428, R3 0.465.
- The laptop speed of A0+A3 was measured later: first 5.35 s per question on average, then 4.00 s in the final retest on a rested laptop (below).

Source: `results/context_rerank/decision.json` (`python -m hybrid_memory.context_rerank_analysis`).

### Neighbour bonus with A0+A3: dropped (24 December, tuning questions only)

| | A0+A3 | A0+A3 + bonus | gain |
|---|---|---|---|
| hit@1 | 0.616 | 0.611 | −0.005 [−0.016, +0.013], p .68 |
| recall@5 | 0.761 | 0.778 | +0.017 [+0.001, +0.037], p .053 |
| recall@10 | 0.786 | 0.799 | +0.014 [−0.002, +0.038], p .15 |

- **It fails the rule fixed beforehand:** recall@5 needed p < .05, and hit@1 had to be no lower.
- **Final winner on the tuning questions: A0+A3 without the bonus.** It passed its held-out check (end of this section).

Source: `results/bonus/decision.json` (`python -m hybrid_memory.bonus_test decide`).

### Held-out check of A0+A3: passed in both settings (24 December, 1,152 questions, conversations 3–9)

One run, with the rule frozen before (`docs/PLAN_HELDOUT.md`). Mean of SNN seeds 1–3; 95% intervals from 5,000 resamples by question.

| setting | measure | A0 | **A0+A3** | gain | p |
|---|---|---|---|---|---|
| per conversation | hit@1 | 0.561 | **0.604** | +0.043 [+0.028, +0.058] ✓ | < .001 |
| | recall@5 | 0.710 | 0.733 | +0.023 [+0.014, +0.031] ✓ | < .001 |
| | recall@10 | 0.756 | 0.767 | +0.011 [+0.006, +0.016] ✓ | < .001 |
| pooled | hit@1 | 0.554 | **0.597** | +0.043 [+0.028, +0.058] ✓ | < .001 |
| | recall@5 | 0.696 | 0.712 | +0.016 [+0.009, +0.024] ✓ | < .001 |
| | recall@10 | 0.737 | 0.743 | +0.006 [+0.002, +0.011] ✓ | .008 |

- **All four conditions pass in both settings, so by the rule A0+A3 replaces A0 for LoCoMo-type memories.** It was built into `MemoryUnit` the same day: the same top 10 as this run on 50 of 50 sampled questions, in both settings (`tests/test_default_rerank.py`).
- **hit@1, same change in all 3 seeds:** 63 questions fixed and 16 broken per conversation; 61 and 16 pooled. Another 17 and 11 questions change in only one or two seeds.
- hit@1 rises in each of the 7 conversations.
- **Speed condition:** passed on the approved retest (4.00 s); the first timing had failed (5.35 s). Always report both.
- **Does not show:** anything about LIMIT or other data; better generated answers; any credit for the SNN (it is in both arms). The questions had been used before to report A0. They are now used up for this idea.

Sources: `results/heldout/decision.json`, `colab_heldout/out/`; recomputed independently: `docs/REVIEW_HELDOUT.md`.

### Laptop speed of A0+A3: final result 4.00 s, within the limit (24 December, 12 tuning questions)

| seconds per question, reranking only | A0 average | **A0+A3 average** | A0+A3 slowest | A0+A3 over 5 s |
|---|---|---|---|---|
| first timing, about 2 minutes after a long job | 1.90 | **5.35** | 6.73 | 8 of 12 |
| **retest, after 30 quiet minutes (final)** | 1.44 | **4.00** [3.52, 4.54] | 5.88 | 2 of 12 |

- **The retest is valid and passes** (limit: 5 s on average). The old 100-pair test gave 1.05 s against 1.13 s before, inside the range of ±20%. Conditions and the one-retest rule were fixed by the user after the first timing and before the retest (`docs/PLAN_RETIMING.md`).
- **It holds for a rested laptop.** After long heavy work the same questions took 5.35 s. In the retest the last three questions were also the slowest (4.6 to 5.9 s). They were slow in the first timing too, so part of that is their length.
- The time does not include the three searches.

Source: `results/context_rerank/speed_retest.json` (`hybrid_memory/context_retime.py`).

**Details of the first timing** (480 pairs):

| seconds per question, reranking only | average | median | slowest |
|---|---|---|---|
| A0, today | 1.90 | 1.97 | 2.40 |
| **A0+A3** | **5.35** | 5.85 | 6.73 |

- It failed the limit of 5 s on average. The retest above replaces this result.
- **The result is close and depends on the state of the laptop.** The 95% interval over questions is 4.6 to 6.1 s. The first 2 questions averaged 3.5 s, the other 10 5.7 s. Heat after a long job is a possible cause, but it was not measured.
- **The older times (02 §4) are too low for real use.** They came from short runs with better batches. A0 took 1.90 s here against 1.13 s there. The reviewer estimates that gte_mb alone could also pass 5 s on LIMIT on a slowed laptop (5.1 to 5.7 s). This is an estimate, not a measurement.

Source: `results/context_rerank/speed.json` (`hybrid_memory/context_speed.py`). An independent review recomputed the numbers of this section up to here and found no leak: `docs/REVIEW_CONTEXT_RERANK.md`.

### SNN chunk links: dropped (23 December, tuning questions only)

When a chunk fires, linked chunks get extra current. Recall@20 of the merged list, 383 questions; gains are against today's system.

| system | recall@20 | gain | p |
|---|---|---|---|
| today's system (BM25 + dense + SNN) | 0.793 | – | – |
| + SNN links to neighbouring turns | 0.793 | −0.001 [−0.013, +0.010] | 1.0 |
| + SNN links to related chunks | 0.788 | −0.005 [−0.021, +0.003] | .43 |
| + neighbour bonus on the merged list (control, no SNN links) | 0.811 | +0.018 [+0.001, +0.041] | .064 |
| BM25 + dense, no SNN | 0.750 | −0.044 | < .001 |
| **BM25 + dense + neighbour bonus, no SNN** | **0.794** | +0.001 [−0.035, +0.024] | .95 |

- **Both SNN link types failed the rule fixed beforehand and are dropped.**
- **BM25 + dense + neighbour bonus (0.794) matches today's system (0.793) on LoCoMo tuning questions.** No difference was found, but the interval is wide, so this does not prove they are equal. It compares recall@20 before reranking, not hit@1, and says nothing about LIMIT.
- The bonus on the merged list is not ✓ (p .064). With A0+A3 as the reranker it failed its rule (24 December, above).

Source: `results/links/link_test.json` (`python -m hybrid_memory.link_test`).

## 14. Teacher exploration (23 December)

**Question:** does learning improve if the teacher also grades chunks outside the merged list? Same stream, test sets, 5 orders and settings as (e) ×2 in §8. These test sets had been looked at before.

- **a** = (e) ×2 with gte3, as in §8. No exploration.
- **b** = a, plus +1 for explored chunks that pass the same rule. Explored = ranks 21–100 of BM25, dense and the learned SNN, cached scores only.
- **d** = oracle rewards on exactly the chunks b can see.
- **c** (20 random chunks per question) was **not run**.

Gains over no learning. **H_q:**

| condition | fused R@20 | fused R@30 | hit@1 | SNN R@10 | new gold per run |
|---|---|---|---|---|---|
| a, no exploration | +0.010, p .34 | +0.019, p .15 | +0.005, p 1.0 | +0.084 ✓ | 10.4 |
| **b, exploration, real teacher** | +0.011, p .27 | +0.016, p .26 | +0.004, p 1.0 | +0.088 ✓ | 9.8 |
| d, exploration, oracle | **+0.025, p .004 ✓** | **+0.030, p .005 ✓** | +0.008, p .50 | +0.061, p .029 ✓ | 11.6 |

**Conversation 9:** nothing is significant. Fused R@20: a −0.015, b −0.012, d −0.015. hit@1: +0.001, +0.004, +0.003.

**b against a, the effect of exploring:** H_q fused R@20 +0.001 [−0.003, +0.005], p .88; hit@1 −0.001 [−0.004, 0.000], p 1.0. Nothing is significant on either set.

**Why** (sums over 5 orders):
- The explored chunks contained 1,166 right chunks. The teacher gave 113 extra +1, of which 83 were wrong. So it found 30 of the 1,166 (2.6%), and 27% of its extra +1 were correct.
- About 6% of the chunks to explore had no cached score and were skipped.

**Reading.**
- Exploration with gte_mb as teacher does not help. It rarely recognises the right chunks at these ranks.
- Perfect rewards on the same chunks give a significant fused gain on known conversations, so the teacher's judgement is a main limit. But d against a is not itself significant (R@20 +0.015 [−0.000, +0.032], p .075), and hit@1 does not move significantly even with d.

Cost: 121 live pairs. Source: `results/stream/explore_summary.json`, `logs/stream_explore.log` (`hybrid_memory/stream_explore.py`).

## 15. Long learning: five passes instead of one (24 December, exploratory)

**Question:** does the SNN keep improving if the 848-question stream is shown five times? Settings of (e) ×2 with exploration (§14), 3 orders, SNN seed 1. The test sets had been looked at before.

**Decision by the rule fixed beforehand: longer learning does not help.** gte_mb teacher, H_q, fused R@20:

| comparison | difference | p |
|---|---|---|
| pass 5 − pass 1 | −0.003 [−0.014, +0.006] | .68 |
| pass 5 − no learning | +0.008 [−0.009, +0.028] | .42 |

| H_q | no learning | gte_mb, pass 1 → 5 | oracle, pass 1 → 5 | gte_mb with adapter cap 16, pass 1 → 5 |
|---|---|---|---|---|
| fused R@20 | .751 | .762 → .759 | .774 ✓ → .776 | .757 → .770 |
| hit@1 | .523 | .526 → .530 | .528 → .539 | .526 → .539 |
| SNN R@10 | .596 | .680 ✓ → .668 ✓ | .659 ✓ → .532 | .682 ✓ → .661 ✓ |

- hit@1 does not change significantly in any condition.
- **With perfect rewards no gain from more passes was shown either** (interval −0.017 to +0.023), and the SNN's own list gets worse (−0.127 [−0.176, −0.082] ✓ from pass 1 to 5). The loss is mostly on questions whose right chunks are never rewarded in the stream (.691 without learning, .452 after pass 5). Over-learning is the likely cause, not proven.
- Adapter cap 16 makes the SNN's list on the unseen conversation 9 worse (−0.092 [−0.131, −0.058] ✓).
- The learning steps get smaller with each pass because of a built-in brake. Whether the brake causes the flat result was not tested.
- Only 8 of 149 questions changed between pass 1 and 5, so only a large effect could show.
- Intervals cover the questions only, not orders or seeds. Many comparisons were made without correction.

**Cost:** 1,794 live pairs, under a limit of 3,500 in total that the user approved for this experiment only.

Source: `results/stream/long/summary.json`, `docs/LONG_STREAM.md` (`hybrid_memory/stream_long.py`). Independent review: `docs/REVIEW_LONG_STREAM.md`.

## 16. What does the SNN add? (24 December, tuning questions only)

**LoCoMo, untrained SNN (descriptive).** Merged recall@20 with a different third list next to BM25 + dense:

| third list | per conversation | pooled |
|---|---|---|
| none | .770 | .750 |
| SNN, today | .816 | .793 |
| centred dense (embedding minus the memory's mean), no neurons | .809 | .794 |
| dense counted three times | .812 | .797 |

- The SNN's gain is real here, but **a plain list from the same embedding does about as well.** SNN minus centred dense: +.007 [−.003, +.017] and −.001 [−.011, +.009]. No difference found is not proof of equality.
- The gain is not the same everywhere: +.073, −.038 and +.062 for conversations 0, 1, 2 (per conversation).
- **Any new SNN idea on LoCoMo should be compared with centred dense.**

**Three small experiments, rules written first, each with a plain-search control:**

| experiment | result | verdict |
|---|---|---|
| 1. LIMIT: SNN against plain phrase search, in the merge, recall@2 | .988 against .898, +.090 [+.058, +.125] ✓; alone 1.000 against .990, not significant | passes its rule, **but the control had a weaker cue** (no cut-off, full weight for single words). It does not show more than phrase matching; §2 stands |
| 2. Memory trace of the 3 turns before, recall@20 | +.008 in both settings, p .22 and .17 | no gain shown; dropped in this form |
| 3. Speaker gate: push down chunks by other speakers, recall@20 | pooled +.019 [+.007, +.029] ✓, per conversation +.018 [+.009, +.028] ✓ | the cue helps, **but the same gate on centred dense does as well** (−.007 and .000) |

- On LoCoMo nothing was found that only the SNN can do.

**The fair LIMIT test (24 December, 200 tuning queries, no reranker).** The plain search got exactly the SNN's clues: same phrases, words, weights and 30% cut, and a plain cosine instead of the neuron code. The rule was checked by a reviewer before any code.

| recall@2 | merged with BM25 + dense | alone |
|---|---|---|
| SNN | 0.988 | 1.000 |
| plain search, same clues, no neurons | 0.988 | 1.000 |

- **By the rule: the neurons are not needed for the LIMIT gain, within 2 points.** Not one query differs in recall.
- A tie was nearly built in, because the SNN's name part is itself a weighted sum. So this says little about neurons on other tasks.
- Plain search without the cut: 0.840. Names only: 0.990. BM25 alone: 0.933. BM25 + dense: 0.428.
- Not tested on the report queries, nor after gte_mb. Sources: `docs/LIMIT_FAIR_TEST_RESULTS.md`, `results/limit_fair/`, `docs/REVIEW_LIMIT_FAIR_TEST.md`.

- The gate leans on LoCoMo's style: 97% of the right chunks are by the named speaker. The effect on the final answer was not tested.

Sources: `docs/SNN_UNIQUE.md`, `docs/NIGHT_EXPERIMENTS_RESULTS.md`, `results/snn_unique/`, `results/night/`. Reviews: `docs/REVIEW_SNN_UNIQUE.md`, `docs/REVIEW_NIGHT_EXPERIMENTS.md`.

## 17. Practice questions written by an LLM (24 December): first pilot failed

**Idea.** An open LLM (Qwen3-8B-AWQ, on Colab) writes about 5 questions for each stored chunk. The SNN practises on them; a control only adds them to BM25 and dense. The LLM never sees LoCoMo's real questions. The rule was fixed first: `docs/PLAN_GENERATED_QUESTIONS.md`.

**First pilot: 60 chunks, 280 questions. A separate reviewer judged 30 of them.**

| check | found | needed | |
|---|---|---|---|
| answered by their own chunk | 19 of 30 (95% interval 46% to 78%) | at least 24 | **failed** |
| copy a distinctive word | 1 of 30 | at most 3 | passed |

- 7 verdicts were unsure. Counting all of them as good gives 22, so the check fails either way.
- 8 of the 11 unanswered questions asked about the previous message, because the chunk was only a reaction. 22 of 30 did not point clearly to their own chunk.
- Part of the cause was the prompt: one of its own examples relied on the previous message.
- Time: 25 s of writing for 60 chunks, 7 min 14 s with setup.
- **This says nothing about retrieval.** No real question was used, nothing was scored, the SNN learned nothing.

By the rule the prompt may be improved once. Version 2 of the prompt and rule was frozen before a second pilot (`colab_genq/FROZEN_2.json`); a second fail ends the experiment. **The second pilot ran on 24 December (Colab) and failed too:** 28 of 30 were answered by their chunk, but 11 were vague and at most 8 were allowed. The experiment ends (`docs/GENERATED_QUESTIONS_PILOT2.md`).

Sources: `docs/GENERATED_QUESTIONS_PILOT.md`, `docs/REVIEW_GENERATED_QUESTIONS_PILOT.md`, `colab_genq/out/`.
