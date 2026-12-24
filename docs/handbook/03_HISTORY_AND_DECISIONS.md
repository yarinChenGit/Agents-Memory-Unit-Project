# History and decisions

*Dates are 2026. Numbers from the TPAM phase come from `TPAM_SNN_project_summary.pdf` (git HEAD; cited as TPAM §n) and were copied, not rechecked. Other numbers are explained in 02.*

## 1. Timeline

| when | what happened | source |
|---|---|---|
| before 2 Dec | **TPAM phase.** An associative memory after Frady & Sommer (2019), applied to LoCoMo | TPAM §1–8 |
| 2 Dec | TPAM hits a ceiling. The brief for a new design is written (prompt 2) | TPAM §7, §11; `PROMPT_2…md` |
| 2–3 Dec | **Hybrid built and benchmarked:** BM25 + dense + SNN, RRF, MiniLM reranker, word R-STDP | `docs/HYBRID_RESULTS.md` |
| 3 Dec | θ explored (0.2, 0.4); embedder and benchmarks explained; progress report | `docs/THETA_EXPERIMENTS.md`, `EMBEDDER_EXPLAINED.md`, `BENCHMARKS_EXPLAINED.md`, `proggres.md` |
| 3 Dec | Three commits, one per θ experiment (0.3, 0.2, 0.4). **Last commits so far** | `git log` |
| 13–14 Dec | Reranker comparison: gte_mb chosen as answering model and teacher | `docs/RERANKER_CHOICE.md`, `RECAP` §2 |
| 14 Dec | Stream-learning plan and its addendum | `docs/PLAN_STREAM_LEARNING.md` |
| 14–15 Dec | Benchmarks rerun with gte_mb; stream pilot | `docs/GTE_RESULTS.md`, `STREAM_RESULTS.md` |
| 15 Dec | Check, re-tune and confirmation; presentation to the supervisors | `docs/RECAP_2026-12-15.md` §4–5 |
| 23 Dec | Recap and slides placed in `docs/`; this handbook | file dates |
| 23 Dec | Teacher exploration run: no gain with the real teacher | 02 §14; `results/stream/explore_summary.json` |
| 24 Dec | Context formats W1, W2, R3 scored on Colab: none beats A0+A3 | 02 §13; `results/context_rerank/decision.json` |
| 24 Dec | Neighbour bonus with A0+A3 fails its rule. Held-out check of A0+A3 prepared, not run | 02 §13; `docs/PLAN_HELDOUT.md` |
| 24 Dec | Laptop timing of A0+A3: 5.35 s per question on average, over the 5 s limit. One retest on a rested laptop, conditions fixed first: 4.00 s, valid and final | 02 §13; `docs/REVIEW_CONTEXT_RERANK.md` |
| 24 Dec | **Held-out check of A0+A3, run once: passed in both settings (hit@1 +0.043). A0+A3 replaces A0 for LoCoMo-type memories** | 02 §13; `docs/REVIEW_HELDOUT.md` |
| 24 Dec | Long learning, five passes: no gain by its rule | 02 §15; `docs/LONG_STREAM.md` |
| 24 Dec | What the SNN adds: a study and three small experiments with plain-search controls | 02 §16 |
| 24 Dec | Fair LIMIT test: a plain search with the same clues equals the SNN on all 200 tuning queries | 02 §16; `docs/LIMIT_FAIR_TEST_RESULTS.md` |
| 24 Dec | **gte_mb with A0+A3 built into `MemoryUnit` as the default;** learning off by default, MiniLM kept as an option | 01 §2; `tests/test_default_rerank.py` |
| 24 Dec | Practice questions written by an LLM: the first pilot fails its check (19 of 30 answered by their chunk, 24 needed). Prompt improved once, rule frozen again | 02 §17; `docs/GENERATED_QUESTIONS_PILOT.md` |

Exact days inside 13–15 December are inferred from file dates.

## 2. The TPAM phase

TPAM (threshold phasor associative memory) gave each chunk a random sparse key. A linear index turned a question's embedding into a cue, and an attractor cleaned it up.

LoCoMo recall@10 per conversation, without a reranker (TPAM §5):

| step | TPAM | cosine search |
|---|---|---|
| first version (USE-lite embeddings) | 0.294 | 0.374 |
| BGE-small embeddings | 0.466 | 0.585 |
| single-run readout | 0.520 | 0.585 |
| 8,000 neurons | 0.529 | 0.585 |
| BGE-large embeddings | 0.580 | 0.673 |
| ridge tuned on text (0.3 → 3) | 0.664 | 0.673 |
| links between neighbouring turns | 0.693 | 0.673 |

**Why it was left behind** (TPAM §7, §11):
- In the pooled memory, even with unlimited neurons, the index reached recall@10 0.644 against 0.649 for cosine. The 64,000-neuron network was already at about 98% of that.
- The cause is structural: the only input is one embedding and the index is linear in it, so it cannot know more than the embedding does.
- It had no clean pointer back to the source and could not learn without refitting.

**What survived:** BGE-large, RRF with k = 60, reranking, the split "tune on the first three conversations, report on the rest", and the statistics.

## 3. Key decisions

### Design of the hybrid (2–3 December)
| decision | reason | evidence |
|---|---|---|
| SNN with feature neurons and one address neuron per chunk | bring in information that is not in the single embedding | `PROMPT_2…md` §1–2 |
| SNN stores IDs only; text in a pointer table | trace every hit to file and bytes; detect changed files | `PROMPT_2…md` §3.1 |
| Three searches merged by RRF | they fail on different questions | BM25 0.925 vs dense 0.005 on LIMIT, the reverse order on LoCoMo (02 §1–2) |
| Normalise currents by the maximum; relative θ | with the draft's absolute θ almost every neuron fired in the first millisecond | `docs/HYBRID_RESULTS.md` §4, row 5 |
| `group_norm`, chosen per dataset | the population input was about 1/64 of the entity input | same, row 7; `SYSTEM_WALKTHROUGH.md` §5 |
| Settings per dataset, on tuning questions only | no tuning on reported questions | `tuning/*.json` |
| `pop_k` capped at 1,024 | larger codes are no longer sparse; LoCoMo still preferred the edge | `SYSTEM_WALKTHROUGH.md` §5–6 |
| Keep the tuned θ | θ 0.2 hurts LIMIT, θ 0.4 changes almost nothing; choosing it on report questions would be cheating | `docs/THETA_EXPERIMENTS.md`, summary |

### Reranker and teacher (13–14 December)
| decision | reason | evidence |
|---|---|---|
| Replace MiniLM-L6 | poor teacher (67% / 40% wrong +1) and it hurt LIMIT (0.966 → 0.726) | `docs/HYBRID_RESULTS.md` §6, §8 |
| Speed rule: answering model ≤ 5 s per question on **both** datasets, on the laptop | the memory must be usable | `docs/RERANKER_CHOICE.md` §4 |
| **gte_mb at depth 20** for answering | best LoCoMo hit@1 among the models that pass; LIMIT 0.980 | same, §3, §6 |
| Depth 20, not 30 | 30 takes 5.18 s on LIMIT and gains nothing | same, §6 |
| fp32 everywhere | fp16 changed the order in 3–6 of 12 check questions | same, §5 |
| Separate roles for teacher and answering model | the teacher needs precise rewards, the answer needs good order | same, §9 |
| Teacher = **z-scored gte_mb alone** | z-scoring gives almost all the gain; the team adds +0.017 [−0.012, +0.046] | same, §9–10 |
| Raw floor 1.90 for +1 | on LIMIT, false +1 with no right chunk present fall from 0.38 to 0.07 per question | same, §10 |
| Own −1 threshold, at most 3 per question | with a shared threshold about 9.5 of the SNN's 10 picks got −1 | same, §9 caveat 2 |

### Learning (14–15 December)
| decision | reason | evidence |
|---|---|---|
| Stream protocol: score first, then learn | measures what an agent would experience | `docs/PLAN_STREAM_LEARNING.md` §6 |
| Two test sets: H_q and conversation 9 | separate "new questions" from "new conversation" | same, §6.1 |
| Mechanisms (c) and (d) | word R-STDP cannot generalise | same, §0, §2–3 |
| Control (f), adapter on dense | shows whether a gain is really the SNN's | same, §3.4 |
| 5 orders × 1 seed instead of 5 × 3 | time | addendum; `docs/STREAM_RESULTS.md` |
| Check where new gold already was | explains learning without a better answer | 96.6% already in the top 20 (02 §6) |
| Re-tune **inside** conversations | the first tuning crossed conversations, where nothing helped, so it picked the weakest settings | `tuning/locomo_stream.json` |
| Confirm on untouched sets | the re-tune picked the best of 26 rows on 57 questions | +0.048 became +0.010 (02 §7–8) |
| Total live-scoring budget of 300 pairs | the confirmation scored about 1,760 pairs because the cap was per run | `RECAP` §6; `logs/stream_confirm.log` |

## 4. Tried and dropped

| idea | why it was dropped | source |
|---|---|---|
| Many small TPAM memories instead of one pooled | recall@10 0.385 vs 0.425, with ten times the neurons | TPAM §8 |
| More TPAM neurons | stopped at 96–98% of the index ceiling | TPAM §8 |
| Neighbour links on plain cosine | made cosine worse (0.647 vs 0.673) | TPAM §5 |
| TPAM as the memory | cannot beat the embedding | TPAM §11 |
| Beating the embedding limit with a sparse spiking code | population-only never beats dense: on full LIMIT a tie at recall@2 and worse at recall@10; worse on limit_small and LoCoMo | `docs/HYBRID_RESULTS.md` §5, §7 |
| Entity and concept neurons on LoCoMo per conversation | tuning set both gains to 0; adding them hurt | `SYSTEM_WALKTHROUGH.md` §6 |
| Online movement of concept clusters | moves clusters away from synapses already fixed | `docs/HYBRID_RESULTS.md` §4, row 4 |
| Learning on LIMIT | the system is at the ceiling on the tuning queries; tuning chose "off" | `tuning/limit_learning.json` |
| Word R-STDP with draft settings | damaged unseen questions (1.000 → 0.802) | `docs/HYBRID_RESULTS.md` §8 |
| 0.6B rerankers (qwen06, yuanbao06) for answering | about 9 s on LIMIT even at depth 10 | `docs/RERANKER_CHOICE.md` §4 |
| int8 and ONNX speed-ups | int8 broke the scores (correlation 0.51 / 0.75); ONNX was slower | same |
| Qwen3-Reranker-4B | never run; stopped while loading | same, §7 |
| Two-model team teacher | no significant gain. **Kept as an upgrade path** | same, §10 |
| Teacher cap 1 instead of 3 | no clear difference in the pilot | `docs/STREAM_RESULTS.md`, final checkpoint tables |
| Adaptive SNN weight (e_w) | no significant gain in the final answer | same |
| SNN weight ×2 without learning | changes nothing | 02 §8 |
| Teacher exploration with gte_mb (23 December) | no gain over the same learning without it (fused recall@20 +0.001, p .88); 83 of its 113 extra +1 were wrong. Oracle rewards on the same chunks do help the fused list, so a better teacher could reopen it | 02 §14 |
| Memory trace: wiring a chunk also to the 3 turns before it (24 December, LoCoMo tuning questions) | recall@20 +0.008, not significant in either setting | 02 §16 |
| Showing the learning stream five times (24 December) | no gain shown in the merged list over one pass (−0.003, p .68), nor with perfect rewards | 02 §15 |
| Reranking with turns on both sides (W1, W2) or SNN-related chunks (R3) (24 December, LoCoMo tuning questions) | none beats A0+A3 on hit@1 (−0.010, −0.010, −0.034), a condition fixed beforehand | 02 §13 |
| Neighbour bonus on the merged list with A0+A3 (24 December, LoCoMo tuning questions) | recall@5 +0.017 but p .053, hit@1 −0.005; the rule needed p < .05 and no loss | 02 §13 |
| SNN chunk-to-chunk links (23 December, LoCoMo tuning questions) | neither neighbour links (−0.001) nor related-chunk links (−0.005) raised the merged recall@20; the same neighbour bonus on the merged list did better | 02 §13 |

Planned but never tried: a rank-32 adapter and confidence-scaled rewards (`tuning/locomo_stream.json`, `fixed`).

## 5. Lessons that keep coming back

1. **Tuning gains shrink on untouched questions.** It happened on pooled LoCoMo (+0.020 on tuning, a tie on report questions; `docs/HYBRID_RESULTS.md` §7) and again with the re-tune.
2. **A third search helps only if it finds what the other two miss.**
3. **One vector cannot return more than it holds.** New information must come from the text or from more embeddings.
4. **Teacher quality matters.** The oracle's gain in the fused list is about three times the real teacher's.
5. **Extra weak votes hurt RRF.** A short, precise SNN list is better than a long one.
