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
