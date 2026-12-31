# Time of one whole question through MemoryUnit

*24 December 2026, laptop, CPU. `hybrid_memory/unit_speed.py`, result `results/context_rerank/unit_speed.json`. 480 real pairs, approved by the user outside the live-scoring budget.*

12 tuning questions, pooled LoCoMo memory (5,882 chunks), default settings, learning off:

| seconds per question | average | slowest |
|---|---|---|
| **whole question** | **2.46** | **2.81** |
| embedding the question (BGE-large) | 0.09 | 0.09 |
| the three searches | 0.004 | 0.004 |
| reranking (gte_mb, A0+A3) | 2.36 | 2.71 |
| rest | 0.001 | 0.001 |

- Within the 5 s limit, for all 12 questions. Reranking takes 96% of the time.
- Top 10 equal to the saved results for 12 of 12 questions.
- Loading the models and building the memory are not included.
- **Faster than the earlier 4.00 s for the same questions (reranking only). The reason was not tested.** One known difference: `MemoryUnit` scores A0 and A3 in one call, sorted by length; the earlier test used two calls. The state of the laptop also matters (5.35 s right after heavy work). So 2.46 s holds for a short run on a rested laptop.
- LIMIT (50,000 documents) was not timed.
