# Benchmark rerun with gte_mb (answering reranker, depth 20)

Source: `hybrid_memory/rr_benchmark.py` → `results/gte_mb/<dataset>_results.json`, `_perq.csv`.
Each method's shortlist is reranked three ways:
- **minilm6@old:** MiniLM-L6 at the old depth (LoCoMo 30, LIMIT 100), as in the earlier results;
- **minilm6@20:** MiniLM-L6 at depth 20, which isolates the effect of the shorter list;
- **gte_mb@20:** the chosen model.

Retrieval is unchanged: tuned settings, SNN seeds 1–3 (SNN rows are seed means).
Tests come from `hybrid_compare` (paired bootstrap 95% interval, sign-flip p, McNemar) on **report questions only**.
**✓ = significant:** the 95% bootstrap interval excludes 0 **and** the sign-flip p < .05. If the two disagree, there is no ✓.

**Note: on LoCoMo per conversation, "SNN all groups" equals "SNN population only". This is a real effect, not a bug.**
- **Why:** the per-conversation tuned settings give entity and concept a gain of 0 (pooled uses .25 and .15). The word group's plastic synapses start empty and only gain weight through R-STDP, so before any learning population is the only group that fires.
- **The numbers:** 4,597 of 4,605 per-conversation top-10 lists are identical, and the same is true in the old `results/locomo_perq.csv`. Pooled: only 13 of 4,605 are identical.
- **The 8 differing lists:** the ablation rows use θ = 1e-3 (full firing order) instead of the tuned θ = 0.3. No metric changes at three decimals.

## Answers (report questions only)

**1. Does gte_mb fix the LIMIT drop? Largely yes.**
- **Full LIMIT, proposed system, R@2:**

  | ranking | R@2 |
  |---|---|
  | no rerank | .966 |
  | MiniLM@100 (old) | .726 |
  | MiniLM@20 | .773 |
  | gte_mb@20 | **.961** |

- **What it means:**
  - gte_mb@20 is not significantly different from no rerank (−.005, p .26), and R@10 is slightly better (+.006, p .02).
  - Of the +.235 gain over the old setup, **+.047 comes from the shorter list** (MiniLM 100 → 20, p < .001) and **+.188 from the model** (MiniLM → gte_mb at depth 20, p < .001). So about 80% of the fix is the model.
- **limit_small:** the drop was small (.993 → .981). gte_mb@20 reaches .995, +.014 over old MiniLM (p .001), and is equal to no rerank.

**2. Does the proposed system beat BM25+dense on LoCoMo after reranking? Not on hit@1. Yes on recall, per conversation only.**

| comparison (proposed − BM25+dense, both gte_mb@20) | hit@1 | R@5 | R@10 |
|---|---|---|---|
| per conversation | +.006, p .29 | **+.018, p .004** | **+.023, p .001** |
| pooled | −.005, p .29 | +.004, p .48 | +.005, p .35 |

- **Change from before:** with MiniLM, the proposed system was significantly worse on per-conversation hit@1 (−.011, p .005). With gte_mb that deficit is gone.
- **Gain over the old setup:** gte_mb@20 raises the proposed system's hit@1 by +.041 per conversation and +.035 pooled over MiniLM@30 (both p ≤ .002). On LoCoMo, the shorter list alone costs a little recall (MiniLM 30 → 20: R@10 −.009 / −.018), and the model more than makes up for it.

**3. Full LIMIT, proposed vs BM25+dense, both gte_mb@20:** R@2 **+.042** (p < .001), R@10 +.048. The SNN's advantage on LIMIT now survives reranking clearly.

**Caveats.**
- **recall@100 after a depth-20 rerank** can only count the 20 reranked chunks, so the small "drops" in recall@100 are an artifact of the cut. On full LIMIT this shows as −.003, interval [−.007, −.000], p .12. That is not marked ✓: the bootstrap and permutation tests disagree at the edge.
- **Weak retrievers lose with a depth-20 cut** where their gold sits below rank 20: dense and population-only on limit_small, .981 → .715 / .655. This doesn't affect the fused systems.

## Reproduction check

The `minilm6@old` rows reproduce the old `results/<dataset>_perq.csv` rerank rows exactly:

| dataset | old rerank rows | new minilm6@old rows | identical |
|---|---|---|---|
| locomo | 64,470 | 64,470 | 64,470 (100.0%) |
| limit_small | 21,000 | 21,000 | 21,000 (100.0%) |
| limit | 21,000 | 21,000 | 21,000 (100.0%) |

## locomo: report questions

### per_conversation

| method | hit@1 | recall@5 | recall@10 |
|---|---|---|---|
| BM25 + dense (RRF) | 0.364 | 0.547 | 0.636 |
| BM25 + dense (RRF) + rerank minilm6@30 | 0.532 | 0.672 | 0.738 |
| BM25 + dense (RRF) + rerank minilm6@20 | 0.526 | 0.649 | 0.705 |
| **BM25 + dense (RRF) + rerank gte_mb@20** | 0.556 | 0.692 | 0.733 |
| BM25 + dense + SNN (RRF) | 0.363 | 0.551 | 0.656 |
| BM25 + dense + SNN (RRF) + rerank minilm6@30 | 0.521 | 0.669 | 0.732 |
| BM25 + dense + SNN (RRF) + rerank minilm6@20 | 0.518 | 0.660 | 0.723 |
| **BM25 + dense + SNN (RRF) + rerank gte_mb@20** | 0.561 | 0.710 | 0.756 |
| BM25 | 0.319 | 0.480 | 0.547 |
| BM25 + rerank minilm6@30 | 0.501 | 0.577 | 0.608 |
| BM25 + rerank minilm6@20 | 0.490 | 0.564 | 0.589 |
| BM25 + rerank gte_mb@20 | 0.512 | 0.583 | 0.597 |
| dense | 0.365 | 0.568 | 0.661 |
| dense + rerank minilm6@30 | 0.512 | 0.654 | 0.714 |
| dense + rerank minilm6@20 | 0.507 | 0.640 | 0.696 |
| dense + rerank gte_mb@20 | 0.549 | 0.685 | 0.724 |
| SNN all groups | 0.312 | 0.508 | 0.616 |
| SNN all groups + rerank minilm6@30 | 0.492 | 0.629 | 0.688 |
| SNN all groups + rerank minilm6@20 | 0.482 | 0.613 | 0.667 |
| SNN all groups + rerank gte_mb@20 | 0.524 | 0.659 | 0.694 |
| SNN population only | 0.312 | 0.508 | 0.616 |
| SNN population only + rerank minilm6@30 | 0.492 | 0.629 | 0.688 |
| SNN population only + rerank minilm6@20 | 0.482 | 0.613 | 0.667 |
| SNN population only + rerank gte_mb@20 | 0.524 | 0.659 | 0.694 |

### pooled

| method | hit@1 | recall@5 | recall@10 |
|---|---|---|---|
| BM25 + dense (RRF) | 0.358 | 0.533 | 0.640 |
| BM25 + dense (RRF) + rerank minilm6@30 | 0.527 | 0.667 | 0.731 |
| BM25 + dense (RRF) + rerank minilm6@20 | 0.523 | 0.651 | 0.707 |
| **BM25 + dense (RRF) + rerank gte_mb@20** | 0.559 | 0.692 | 0.731 |
| BM25 + dense + SNN (RRF) | 0.360 | 0.543 | 0.645 |
| BM25 + dense + SNN (RRF) + rerank minilm6@30 | 0.518 | 0.665 | 0.727 |
| BM25 + dense + SNN (RRF) + rerank minilm6@20 | 0.515 | 0.651 | 0.709 |
| **BM25 + dense + SNN (RRF) + rerank gte_mb@20** | 0.554 | 0.696 | 0.737 |
| BM25 | 0.310 | 0.459 | 0.524 |
| BM25 + rerank minilm6@30 | 0.487 | 0.558 | 0.587 |
| BM25 + rerank minilm6@20 | 0.482 | 0.544 | 0.570 |
| BM25 + rerank gte_mb@20 | 0.501 | 0.562 | 0.576 |
| dense | 0.359 | 0.550 | 0.642 |
| dense + rerank minilm6@30 | 0.506 | 0.648 | 0.703 |
| dense + rerank minilm6@20 | 0.497 | 0.630 | 0.685 |
| dense + rerank gte_mb@20 | 0.541 | 0.670 | 0.708 |
| SNN all groups | 0.302 | 0.484 | 0.584 |
| SNN all groups + rerank minilm6@30 | 0.485 | 0.610 | 0.662 |
| SNN all groups + rerank minilm6@20 | 0.478 | 0.593 | 0.640 |
| SNN all groups + rerank gte_mb@20 | 0.512 | 0.630 | 0.658 |
| SNN population only | 0.298 | 0.499 | 0.593 |
| SNN population only + rerank minilm6@30 | 0.488 | 0.617 | 0.669 |
| SNN population only + rerank minilm6@20 | 0.479 | 0.600 | 0.649 |
| SNN population only + rerank gte_mb@20 | 0.519 | 0.640 | 0.668 |

### locomo: paired tests (report questions)

| comparison | setting | metric | A | B | A − B | 95% interval | p |
|---|---|---|---|---|---|---|---|
| proposed vs BM25+dense, both gte_mb@20 | per_conversation | hit@1 | 0.561 | 0.556 | +0.006 | [-0.004, +0.016] | 0.292 |
| proposed vs BM25+dense, both gte_mb@20 | per_conversation | recall@5 | 0.710 | 0.692 | +0.018 ✓ | [+0.006, +0.031] | 0.004 |
| proposed vs BM25+dense, both gte_mb@20 | per_conversation | recall@10 | 0.756 | 0.733 | +0.023 ✓ | [+0.010, +0.037] | 0.001 |
| proposed vs BM25+dense, both gte_mb@20 | pooled | hit@1 | 0.554 | 0.559 | -0.005 | [-0.015, +0.004] | 0.285 |
| proposed vs BM25+dense, both gte_mb@20 | pooled | recall@5 | 0.696 | 0.692 | +0.004 | [-0.007, +0.014] | 0.483 |
| proposed vs BM25+dense, both gte_mb@20 | pooled | recall@10 | 0.737 | 0.731 | +0.005 | [-0.006, +0.017] | 0.353 |
| proposed: gte_mb@20 vs old MiniLM@30 | per_conversation | hit@1 | 0.561 | 0.521 | +0.041 ✓ | [+0.019, +0.062] | 0.000 |
| proposed: gte_mb@20 vs old MiniLM@30 | per_conversation | recall@5 | 0.710 | 0.669 | +0.041 ✓ | [+0.025, +0.056] | 0.000 |
| proposed: gte_mb@20 vs old MiniLM@30 | per_conversation | recall@10 | 0.756 | 0.732 | +0.024 ✓ | [+0.011, +0.038] | 0.000 |
| proposed: gte_mb@20 vs old MiniLM@30 | pooled | hit@1 | 0.554 | 0.518 | +0.035 ✓ | [+0.014, +0.056] | 0.002 |
| proposed: gte_mb@20 vs old MiniLM@30 | pooled | recall@5 | 0.696 | 0.665 | +0.031 ✓ | [+0.016, +0.046] | 0.000 |
| proposed: gte_mb@20 vs old MiniLM@30 | pooled | recall@10 | 0.737 | 0.727 | +0.010 | [-0.003, +0.023] | 0.144 |
| proposed: depth effect (MiniLM 20 vs 30) | per_conversation | hit@1 | 0.518 | 0.521 | -0.003 | [-0.008, +0.002] | 0.322 |
| proposed: depth effect (MiniLM 20 vs 30) | per_conversation | recall@5 | 0.660 | 0.669 | -0.010 ✓ | [-0.016, -0.004] | 0.002 |
| proposed: depth effect (MiniLM 20 vs 30) | per_conversation | recall@10 | 0.723 | 0.732 | -0.009 ✓ | [-0.017, -0.000] | 0.048 |
| proposed: depth effect (MiniLM 20 vs 30) | pooled | hit@1 | 0.515 | 0.518 | -0.003 | [-0.010, +0.003] | 0.339 |
| proposed: depth effect (MiniLM 20 vs 30) | pooled | recall@5 | 0.651 | 0.665 | -0.014 ✓ | [-0.021, -0.007] | 0.000 |
| proposed: depth effect (MiniLM 20 vs 30) | pooled | recall@10 | 0.709 | 0.727 | -0.018 ✓ | [-0.027, -0.009] | 0.000 |
| proposed: model effect at depth 20 | per_conversation | hit@1 | 0.561 | 0.518 | +0.043 ✓ | [+0.023, +0.065] | 0.000 |
| proposed: model effect at depth 20 | per_conversation | recall@5 | 0.710 | 0.660 | +0.050 ✓ | [+0.036, +0.065] | 0.000 |
| proposed: model effect at depth 20 | per_conversation | recall@10 | 0.756 | 0.723 | +0.033 ✓ | [+0.022, +0.044] | 0.000 |
| proposed: model effect at depth 20 | pooled | hit@1 | 0.554 | 0.515 | +0.039 ✓ | [+0.018, +0.058] | 0.000 |
| proposed: model effect at depth 20 | pooled | recall@5 | 0.696 | 0.651 | +0.044 ✓ | [+0.031, +0.058] | 0.000 |
| proposed: model effect at depth 20 | pooled | recall@10 | 0.737 | 0.709 | +0.028 ✓ | [+0.019, +0.037] | 0.000 |
| proposed: gte_mb@20 vs no rerank | per_conversation | hit@1 | 0.561 | 0.363 | +0.198 ✓ | [+0.172, +0.225] | 0.000 |
| proposed: gte_mb@20 vs no rerank | per_conversation | recall@5 | 0.710 | 0.551 | +0.159 ✓ | [+0.140, +0.180] | 0.000 |
| proposed: gte_mb@20 vs no rerank | per_conversation | recall@10 | 0.756 | 0.656 | +0.100 ✓ | [+0.085, +0.116] | 0.000 |
| proposed: gte_mb@20 vs no rerank | pooled | hit@1 | 0.554 | 0.360 | +0.193 ✓ | [+0.167, +0.219] | 0.000 |
| proposed: gte_mb@20 vs no rerank | pooled | recall@5 | 0.696 | 0.543 | +0.153 ✓ | [+0.133, +0.174] | 0.000 |
| proposed: gte_mb@20 vs no rerank | pooled | recall@10 | 0.737 | 0.645 | +0.091 ✓ | [+0.076, +0.107] | 0.000 |
| BM25+dense: gte_mb@20 vs old MiniLM | per_conversation | hit@1 | 0.556 | 0.532 | +0.023 ✓ | [+0.002, +0.044] | 0.042 |
| BM25+dense: gte_mb@20 vs old MiniLM | per_conversation | recall@5 | 0.692 | 0.672 | +0.019 ✓ | [+0.002, +0.036] | 0.023 |
| BM25+dense: gte_mb@20 vs old MiniLM | per_conversation | recall@10 | 0.733 | 0.738 | -0.005 | [-0.020, +0.011] | 0.553 |
| BM25+dense: gte_mb@20 vs old MiniLM | pooled | hit@1 | 0.559 | 0.527 | +0.032 ✓ | [+0.010, +0.053] | 0.005 |
| BM25+dense: gte_mb@20 vs old MiniLM | pooled | recall@5 | 0.692 | 0.667 | +0.025 ✓ | [+0.009, +0.041] | 0.004 |
| BM25+dense: gte_mb@20 vs old MiniLM | pooled | recall@10 | 0.731 | 0.731 | -0.000 | [-0.014, +0.014] | 0.990 |

## limit_small: report questions

### limit

| method | recall@2 | recall@10 | recall@100 |
|---|---|---|---|
| BM25 + dense (RRF) | 0.477 | 0.899 | 1.000 |
| BM25 + dense (RRF) + rerank minilm6@100 | 0.981 | 1.000 | 1.000 |
| BM25 + dense (RRF) + rerank minilm6@20 | 0.983 | 1.000 | 1.000 |
| **BM25 + dense (RRF) + rerank gte_mb@20** | 0.995 | 1.000 | 1.000 |
| BM25 + dense + SNN (RRF) | 0.993 | 0.999 | 1.000 |
| BM25 + dense + SNN (RRF) + rerank minilm6@100 | 0.981 | 1.000 | 1.000 |
| BM25 + dense + SNN (RRF) + rerank minilm6@20 | 0.983 | 1.000 | 1.000 |
| **BM25 + dense + SNN (RRF) + rerank gte_mb@20** | 0.995 | 1.000 | 1.000 |
| BM25 | 0.991 | 1.000 | 1.000 |
| BM25 + rerank minilm6@100 | 0.981 | 1.000 | 1.000 |
| BM25 + rerank minilm6@20 | 0.984 | 1.000 | 1.000 |
| BM25 + rerank gte_mb@20 | 0.998 | 1.000 | 1.000 |
| dense | 0.166 | 0.487 | 1.000 |
| dense + rerank minilm6@100 | 0.981 | 1.000 | 1.000 |
| dense + rerank minilm6@20 | 0.713 | 0.718 | 0.718 |
| dense + rerank gte_mb@20 | 0.715 | 0.718 | 0.718 |
| SNN all groups | 0.999 | 0.999 | 1.000 |
| SNN all groups + rerank minilm6@100 | 0.996 | 1.000 | 1.000 |
| SNN all groups + rerank minilm6@20 | 0.995 | 0.999 | 0.999 |
| SNN all groups + rerank gte_mb@20 | 0.999 | 0.999 | 0.999 |
| SNN population only | 0.145 | 0.432 | 1.000 |
| SNN population only + rerank minilm6@100 | 0.981 | 1.000 | 1.000 |
| SNN population only + rerank minilm6@20 | 0.652 | 0.656 | 0.656 |
| SNN population only + rerank gte_mb@20 | 0.655 | 0.656 | 0.656 |

### limit_small: paired tests (report questions)

| comparison | setting | metric | A | B | A − B | 95% interval | p |
|---|---|---|---|---|---|---|---|
| proposed vs BM25+dense, both gte_mb@20 | limit | recall@2 | 0.995 | 0.995 | -0.000 | [-0.001, +0.000] | 1.000 |
| proposed vs BM25+dense, both gte_mb@20 | limit | recall@10 | 1.000 | 1.000 | -0.000 | [-0.001, +0.000] | 1.000 |
| proposed vs BM25+dense, both gte_mb@20 | limit | recall@100 | 1.000 | 1.000 | -0.000 | [-0.001, +0.000] | 1.000 |
| proposed: gte_mb@20 vs old MiniLM@100 | limit | recall@2 | 0.995 | 0.981 | +0.014 ✓ | [+0.006, +0.022] | 0.001 |
| proposed: gte_mb@20 vs old MiniLM@100 | limit | recall@10 | 1.000 | 1.000 | -0.000 | [-0.001, +0.000] | 1.000 |
| proposed: gte_mb@20 vs old MiniLM@100 | limit | recall@100 | 1.000 | 1.000 | -0.000 | [-0.001, +0.000] | 1.000 |
| proposed: depth effect (MiniLM 20 vs 100) | limit | recall@2 | 0.983 | 0.981 | +0.002 | [-0.000, +0.005] | 0.124 |
| proposed: depth effect (MiniLM 20 vs 100) | limit | recall@10 | 1.000 | 1.000 | -0.000 | [-0.001, +0.000] | 1.000 |
| proposed: depth effect (MiniLM 20 vs 100) | limit | recall@100 | 1.000 | 1.000 | -0.000 | [-0.001, +0.000] | 1.000 |
| proposed: model effect at depth 20 | limit | recall@2 | 0.995 | 0.983 | +0.012 ✓ | [+0.004, +0.019] | 0.003 |
| proposed: model effect at depth 20 | limit | recall@10 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 |
| proposed: model effect at depth 20 | limit | recall@100 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 |
| proposed: gte_mb@20 vs no rerank | limit | recall@2 | 0.995 | 0.993 | +0.001 | [-0.004, +0.007] | 0.831 |
| proposed: gte_mb@20 vs no rerank | limit | recall@10 | 1.000 | 0.999 | +0.000 | [+0.000, +0.001] | 1.000 |
| proposed: gte_mb@20 vs no rerank | limit | recall@100 | 1.000 | 1.000 | -0.000 | [-0.001, +0.000] | 1.000 |
| BM25+dense: gte_mb@20 vs old MiniLM | limit | recall@2 | 0.995 | 0.981 | +0.014 ✓ | [+0.006, +0.022] | 0.001 |
| BM25+dense: gte_mb@20 vs old MiniLM | limit | recall@10 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 |
| BM25+dense: gte_mb@20 vs old MiniLM | limit | recall@100 | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | 1.000 |

## limit: report questions

### limit

| method | recall@2 | recall@10 | recall@100 |
|---|---|---|---|
| BM25 + dense (RRF) | 0.419 | 0.931 | 0.958 |
| BM25 + dense (RRF) + rerank minilm6@100 | 0.720 | 0.914 | 0.958 |
| BM25 + dense (RRF) + rerank minilm6@20 | 0.762 | 0.932 | 0.946 |
| **BM25 + dense (RRF) + rerank gte_mb@20** | 0.919 | 0.945 | 0.946 |
| BM25 + dense + SNN (RRF) | 0.966 | 0.988 | 0.999 |
| BM25 + dense + SNN (RRF) + rerank minilm6@100 | 0.726 | 0.929 | 0.999 |
| BM25 + dense + SNN (RRF) + rerank minilm6@20 | 0.773 | 0.966 | 0.996 |
| **BM25 + dense + SNN (RRF) + rerank gte_mb@20** | 0.961 | 0.993 | 0.996 |
| BM25 | 0.925 | 0.947 | 0.963 |
| BM25 + rerank minilm6@100 | 0.875 | 0.946 | 0.963 |
| BM25 + rerank minilm6@20 | 0.890 | 0.944 | 0.949 |
| BM25 + rerank gte_mb@20 | 0.929 | 0.948 | 0.949 |
| dense | 0.005 | 0.016 | 0.034 |
| dense + rerank minilm6@100 | 0.032 | 0.034 | 0.034 |
| dense + rerank minilm6@20 | 0.018 | 0.019 | 0.019 |
| dense + rerank gte_mb@20 | 0.019 | 0.019 | 0.019 |
| SNN all groups | 0.995 | 0.995 | 0.996 |
| SNN all groups + rerank minilm6@100 | 0.964 | 0.987 | 0.996 |
| SNN all groups + rerank minilm6@20 | 0.964 | 0.990 | 0.996 |
| SNN all groups + rerank gte_mb@20 | 0.975 | 0.994 | 0.996 |
| SNN population only | 0.004 | 0.010 | 0.032 |
| SNN population only + rerank minilm6@100 | 0.030 | 0.032 | 0.032 |
| SNN population only + rerank minilm6@20 | 0.014 | 0.014 | 0.014 |
| SNN population only + rerank gte_mb@20 | 0.014 | 0.014 | 0.014 |

### limit: paired tests (report questions)

| comparison | setting | metric | A | B | A − B | 95% interval | p |
|---|---|---|---|---|---|---|---|
| proposed vs BM25+dense, both gte_mb@20 | limit | recall@2 | 0.961 | 0.919 | +0.042 ✓ | [+0.028, +0.056] | 0.000 |
| proposed vs BM25+dense, both gte_mb@20 | limit | recall@10 | 0.993 | 0.945 | +0.048 ✓ | [+0.034, +0.064] | 0.000 |
| proposed vs BM25+dense, both gte_mb@20 | limit | recall@100 | 0.996 | 0.946 | +0.050 ✓ | [+0.035, +0.065] | 0.000 |
| proposed: gte_mb@20 vs old MiniLM@100 | limit | recall@2 | 0.961 | 0.726 | +0.235 ✓ | [+0.208, +0.262] | 0.000 |
| proposed: gte_mb@20 vs old MiniLM@100 | limit | recall@10 | 0.993 | 0.929 | +0.065 ✓ | [+0.049, +0.081] | 0.000 |
| proposed: gte_mb@20 vs old MiniLM@100 | limit | recall@100 | 0.996 | 0.999 | -0.003 | [-0.007, -0.000] | 0.120 |
| proposed: depth effect (MiniLM 20 vs 100) | limit | recall@2 | 0.773 | 0.726 | +0.047 ✓ | [+0.036, +0.058] | 0.000 |
| proposed: depth effect (MiniLM 20 vs 100) | limit | recall@10 | 0.966 | 0.929 | +0.037 ✓ | [+0.026, +0.049] | 0.000 |
| proposed: depth effect (MiniLM 20 vs 100) | limit | recall@100 | 0.996 | 0.999 | -0.003 | [-0.007, -0.000] | 0.120 |
| proposed: model effect at depth 20 | limit | recall@2 | 0.961 | 0.773 | +0.188 ✓ | [+0.164, +0.213] | 0.000 |
| proposed: model effect at depth 20 | limit | recall@10 | 0.993 | 0.966 | +0.027 ✓ | [+0.018, +0.037] | 0.000 |
| proposed: model effect at depth 20 | limit | recall@100 | 0.996 | 0.996 | +0.000 | [+0.000, +0.000] | 1.000 |
| proposed: gte_mb@20 vs no rerank | limit | recall@2 | 0.961 | 0.966 | -0.005 | [-0.014, +0.003] | 0.260 |
| proposed: gte_mb@20 vs no rerank | limit | recall@10 | 0.993 | 0.988 | +0.006 ✓ | [+0.001, +0.011] | 0.023 |
| proposed: gte_mb@20 vs no rerank | limit | recall@100 | 0.996 | 0.999 | -0.003 | [-0.007, -0.000] | 0.120 |
| BM25+dense: gte_mb@20 vs old MiniLM | limit | recall@2 | 0.919 | 0.720 | +0.199 ✓ | [+0.174, +0.224] | 0.000 |
| BM25+dense: gte_mb@20 vs old MiniLM | limit | recall@10 | 0.945 | 0.914 | +0.031 ✓ | [+0.018, +0.045] | 0.000 |
| BM25+dense: gte_mb@20 vs old MiniLM | limit | recall@100 | 0.946 | 0.958 | -0.011 ✓ | [-0.018, -0.006] | 0.000 |
