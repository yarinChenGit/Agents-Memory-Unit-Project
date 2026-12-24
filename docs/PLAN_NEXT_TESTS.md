# Two follow-up tests: drafts, not approved, not run

*Written 24 December 2026 by the manager, after tonight's results were known. The user must approve or change the rules first.*

## Test A: is the LIMIT gain phrase matching plus a short list?

**Replaced by `docs/LIMIT_FAIR_TEST.md`** (approved by the user on 24 December, stricter: exactly the same clues).

**Why:** in the merge the SNN beat a plain phrase search by +0.090 recall@2. But that phrase search had no cut-off and counted single words fully; the SNN keeps only chunks above 30% of the best input and counts a single word at a quarter (`docs/REVIEW_NIGHT_EXPERIMENTS.md`).

- **Data:** the 200 LIMIT tuning queries. No reranker, no live pairs, about 5 minutes on the laptop.
- **Controls:** phrase search with a cut-off at a share of its best score (0.2, 0.3, 0.5), (1) with full word weights, (2) with single words at 0.25. Cut-off chosen on one half, judged on the other.
- **Also reported:** the SNN without its threshold; BM25 alone.
- **Draft rule:** if the 95% interval of SNN minus control 2 in the merge lies inside -0.02 to +0.02, the LIMIT gain is phrase matching with a short list, and no neurons are needed for it. If the SNN is better (interval above 0, p < .05), look further. Otherwise unclear.
- The system is near its ceiling on these queries, so a small real difference cannot be seen.

## Test B: does the speaker gate help the final answer?

**Why:** the gate raised recall@20 by +0.019 pooled and +0.018 per conversation on tuning questions. A plain search can use it equally well. Recall@20 is not the final answer.

- **Step 1, tuning questions, cached scores:** hit@1 and recall@5 after gte_mb, today against all three lists gated. Few scores are missing (none pooled, 6 questions per conversation).
- **Draft rule:** go on only if hit@1 gains with a 95% interval above 0 and p < .05 after correction for the two settings. The means are already known (pooled .554 to .580, per conversation .561 to .576), so a pass here is weak evidence.
- **Step 2, only with separate approval:** one check on questions not used for tuning.
- **Limit:** on LoCoMo 97% of the right chunks of such questions are by the named speaker. The gate should not be expected to help on data where questions say "I" or "you".
- This improves the system. It does not show that the SNN adds something of its own.
