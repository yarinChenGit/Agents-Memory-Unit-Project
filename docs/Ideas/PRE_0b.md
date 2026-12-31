# Two extra checks after Step 0: rules fixed before the runs (24 December 2026)

Asked for by the user. No model is loaded and nothing is scored. Code: `hybrid_memory/ideas/extra0.py`.

## A. Chunk links again, with the 2 reserved places
- Same as `hybrid_memory/link_test.py`: pooled memory, 383 tuning questions, SNN seed 1, 20 senders, 50 chunks per search, strength g from 0.1 / 0.2 / 0.4 chosen on one half of the questions and judged on the other, 5,000 resamples that repeat the choice.
- Only change: the SNN's list is merged at x1 and its 2 highest chunks outside the merged top 20 take the last 2 places.
- Rows: links to neighbouring turns, links to related chunks. For fairness also the neighbour bonus on the merged list (no SNN links) with the same 2 reserved places.
- **Same rule as before:** a link type passes if the 95% interval of its gain over today's system is above 0 and no fewer questions have a right chunk in the top 20.
- **Did the merge hide the links?** Compare with today's system that also has the 2 reserved places. Yes only if that interval is above 0.
- Stop if today's rows do not equal `results/links/link_test.json`.

## B. LIMIT with 50 instead of 100 chunks per search
- 200 tuning queries of full LIMIT, tuned settings, SNN seeds 1-3, reranking of the top 20 with gte_mb from saved scores only. The 800 report queries are not used to choose a default.
- The full SNN lists were not saved, so they are rebuilt. Stop if the merged top 20 with 100 does not equal `results/night/exp1.json` for all queries and seeds.
- **"Worse" = the mean over the seeds is lower, by any amount, in one of: recall@2 after gte_mb, recall@2 merged, recall@20 merged.** Then the default stays 100.
- Missing scores: shown as a number, with the lowest and highest possible recall@2 after gte_mb. If the lowest possible value is below that of 100, the default stays 100.
- recall@10 and recall@100 are reported and decide nothing (`MemoryUnit` reranks 20).
