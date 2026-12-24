# Plan: LongMemEval as second conversation benchmark

*24 December 2026. **Plan only: nothing was downloaded or run.** Web facts carry a source number (section 10). "Est." = estimate. The rules below become fixed when the user approves them, before any score exists.*

## 1. Recommendation

- Use **LongMemEval-S, cleaned version**: one chunk per turn, one memory per question.
- Move the LoCoMo per-conversation settings over **unchanged**. No re-tuning.
- Compare the proposed system with BM25 + dense, and also with a **control that gives dense double weight**.
- Start with two cheap checks that can stop the plan: the control on LoCoMo (no download), then 70 tuning questions.

**Why the control matters.** With the LoCoMo per-conversation settings, the entity and concept gains are 0. The SNN is then only a sparse code of the same BGE embedding that dense uses. A gain over BM25 + dense could simply mean "dense deserves more weight". Without the control, a positive result does not answer the main question.

## 2. The dataset

| fact | value | source |
|---|---|---|
| questions | 500, of which 30 are abstention (no answer exists) | [1][2] |
| types | multi-session 133, temporal 133, knowledge-update 78, single-session-user 70, -assistant 56, -preference 30 | [5], third party |
| S | about 40 sessions by the README, about 50 by the paper, 47.7 measured by others; about 115k tokens per question | [1][2][6] |
| M | about 500 sessions, 1.5M tokens per question | [2] |
| Oracle | evidence sessions only | [2] |
| S, turns | 487 per question on average; 199,509 turns in 19,195 distinct sessions, 198M characters | [7][8], third party |
| evidence labels | sessions: `answer_session_ids`; turns: `has_answer: true` | [2] |
| cleaned release | September 2025; removes history sessions that interfered with the answers; replaces the original | [2][3] |
| file sizes | Oracle 15.4 MB, S 277 MB, M 2.74 GB | [4] |
| licence | MIT. Filler comes partly from ShareGPT and UltraChat; their own terms were not checked | [2][3][1] |

**Official retrieval scoring** [9][10]: k = 1, 3, 5, 10, 30, 50; recall_any, recall_all, NDCG. It stores **user turns only** and skips abstention questions and questions with no user-side evidence. One outside run was left with 419 questions [11].

**Published numbers.** None matches our setup (turn level, both speakers, S-cleaned, reranked).

| source | level | result |
|---|---|---|
| paper, Table 9 [1] | round, R@5 / R@10 | BM25 .472 / .538; Contriever .589 / .747; Stella .660 / .784. S or M is not stated in the part read |
| outside study, 150 questions of S [12] | probably session, R@1 / R@5 | BM25 .589 / .948; BM25 + dense (RRF) .594 / .956. Its fusion test was not significant (+.007 R@1, p .43) |
| outside project, S-cleaned [5] | session, any@5 | BM25 .862; BM25 + vectors .952 |

**Warning:** session-level scores on S are near the ceiling. We therefore score **turns**.

### Why this version, and why not another set

| option | for | against |
|---|---|---|
| **LongMemEval-S cleaned** | turn labels; memory size like LoCoMo (369-689 turns); MIT; user-assistant chats, closer to an agent | 470 usable questions; known label errors [13] |
| LongMemEval-M | harder | about 10 times the sessions per question: far too much embedding for a first test |
| Oracle | tiny | no real haystack; format checks only |
| BEAM [14][15] | 100 chats, 2,000 questions, up to 10M tokens; CC BY-SA 4.0 | paper describes source message IDs, but the data card did not confirm them; no retrieval scores. **Good second step** |
| MemBench [16][17] | evidence dialogues, Recall@10 reported; MIT | synthetic; many short histories (about 600-10,000 tokens) |
| ConvoMem [18] | 75,336 questions, evidence messages | CC BY-NC; 27.5 GB; its own paper argues that small histories do not need retrieval |
| LoCoMo-Plus, LoCoMo-Conv [19] | cheap | same conversations as LoCoMo, so not an independent test |

## 3. Mapping to our format

| item | choice |
|---|---|
| chunk | one turn, **both speakers**, as `"User: ..."` / `"Assistant: ..."`. Same unit as LoCoMo and as the labels. A round would mix evidence and non-evidence |
| `dia_id` | `<session_id>:<turn>` |
| gold | turns with `has_answer: true` |
| memory | one per question, only its own haystack. A session listed twice in one haystack is stored once |
| shared text | identical sessions are embedded once and reused |
| dates | kept in the metadata, not in the text, as on LoCoMo |
| long turns | about 990 characters on average (LoCoMo 146). BGE and gte_mb cut at 512 tokens; BM25 reads everything. Report how many turns, and how many gold turns, are cut |

**One memory per question means:**
- About 470 small SNNs instead of 10. Vectors are shared, but **sparse codes are not**: each SNN centres on the mean of its own memory.
- A memory of 487 turns gets 19 concept clusters (chunks / 25, minimum 16). With the transferred gain of 0 they have no effect.
- Use local IDs 0..n-1 inside each memory. `FeatureSNNMemory` creates neurons up to the largest ID, so global IDs would allocate about 200,000 per memory.
- Feedback learning has nothing to build on (one question per memory). This benchmark tests **retrieval only**.

## 4. Costs (all estimates)

| step | amount | laptop | Colab T4 |
|---|---|---|---|
| embed the 70 tuning memories | at most 34,000 turns | 6-16 h | 10-20 min (guess) |
| embed everything | 199,509 turns + 500 questions | **33-91 h: not sensible** | 1-2 h (guess) |
| BM25, dense, SNN with 3 seeds | 470 memories | 25-40 min | laptop only (tied scores) |
| gte_mb pairs, tuning | 70 x 30 = 2,100 | 10-17 min | about 1 min |
| gte_mb pairs, report | 400 x 30 = 12,000 | 1-1.6 h | 3-6 min |
| disk | vectors 0.8 GB, twice with `embed_resumable`; text, tables and download about 1 GB | about 3 GB | |

**Basis:**
- *Embedding, laptop:* 2.8 texts/s normally and 1.0 when slowed, on LIMIT texts of 598 characters (`SYSTEM_WALKTHROUGH.md`; `work_limit/emb_partial_*.json`), scaled by length to 1.7 and 0.6. Cutting at 512 tokens may make it faster.
- *Embedding, T4:* the project has **no measured speed**. A 5-minute pilot must replace the guess.
- *SNN:* 1-4 s per LoCoMo conversation for 3 seeds (`logs/results_locomo.log`).
- *Pairs per question:* the two systems share most of their lists. On LoCoMo the union is 13.8 chunks at depth 10 with 3 seeds, so about 28 at depth 20, plus the control.
- *Reranking, laptop:* 5.8 pairs/s on LIMIT, scaled to 3.5. The upper times include the 1.4-1.7 times slowdown (handbook 02 §13).
- *Reranking, T4:* 87 pairs/s, scaled down for length.

**Speed-rule risk:** 20 long turns take about 5.7 s per question, or 8-10 s on a slowed laptop. That is above the 5 s limit. The rule names only LoCoMo and LIMIT, so the user must decide whether it applies here.

## 5. Split, fixed in advance

1. Leave out the 30 `_abs` questions, then questions with no gold turn. Publish the list before any scoring.
2. Within each type, sort by `question_id` and shuffle with `numpy.random.default_rng(20261224)`. Go through the types in alphabetical order with one generator.
3. **Tuning = 15% of each type, rounded (about 70). Report = the rest (about 400).**
4. If two questions share an evidence session, they go to the same side.

Abstention questions have no right chunk. They get one descriptive table: is the best gte_mb score lower than for answerable questions? It plays no part in the decision.

## 6. Settings and systems

**Primary: transfer.** All values come from `tuning/locomo.json`, `per_conversation`. Reasons: the memories are about the same size, 70 questions are too few to tune on, and tuning gains have shrunk before (handbook 03 §5). Re-tuning would be a separate, later, exploratory plan.

| name | lists merged by RRF (top 50 each) | reranker |
|---|---|---|
| **B** baseline | BM25 1, dense 1 | gte_mb, top 20 |
| **P** proposed | BM25 1, dense 1, SNN 1 (seeds 1-3, averaged) | same |
| **C** control | BM25 1, dense **2** | same |

## 7. Measures and decision rule

- **Primary measure:** turn-level **recall@10 after reranking**, report questions. On LoCoMo this is where the SNN helped (+0.023).
- **Test:** paired by question; bootstrap 95% interval and sign-flip p. If questions share evidence sessions, resample them as groups.

| result | condition | meaning for the main question |
|---|---|---|
| **Positive** | P - B **and** P - C both have an interval above 0 and p < .05, and hit@1 of P is at most 0.01 below B | the SNN adds something on a second dataset that extra dense weight does not |
| **Only more dense** | P - B passes, P - C does not | no evidence for the SNN itself; dense x2 is the simpler explanation |
| **Negative** | P - B does not pass and its interval ends below +0.03 | a gain of 3 points or more is unlikely; the LoCoMo gain did not carry over |
| **Unclear** | anything else | report as unclear; do not add tests until something passes |

Both comparisons must pass, so no correction for multiple tests is needed.

**Secondary, no decision:** hit@1; recall@5; recall@20 before reranking; results per type; each search alone; the number of gold turns in the SNN's top 10 that are in neither BM25's nor dense's top 20; official scoring without reranking (user turns only, any / all / NDCG).

**Power.** Using the LoCoMo spread of P - B (0.233 per question) and 400 questions:

| | value |
|---|---|
| half-width of the 95% interval | about 0.023 |
| smallest gain found with 80% chance | **about 0.033** |
| chance of finding a gain as small as LoCoMo's (0.023) | **about 50%**, and lower for passing both comparisons |

So an unclear result is quite possible. Results per type (25-113 questions) can only be descriptive.

## 8. Cheap first steps that can stop the plan

| gate | what | stop if |
|---|---|---|
| **0** (minutes, no download) | C against P on the 383 LoCoMo **tuning** questions, recall@20 before reranking, per conversation | C is at least as good as P: ask the user before going on, because the SNN's LoCoMo gain is then probably dense weight |
| **1** (minutes, after download) | count turns, gold turns, cut turns, duplicates, evidence sessions without a gold turn | fewer than 90% of the 470 questions have a gold turn, or the format differs from section 2 |
| **2** (70 tuning questions) | recall@20 of B before reranking; P - B and P - C | B is at 0.97 or more (no room left), or P - B is 0 or less: ask the user |

Gate 2 can stop wrongly: with a true gain of 0.02 it does so in roughly 1 of 4 cases. That is why it asks instead of deciding alone.

## 9. Risks, work and approvals

| risk or trap | protection |
|---|---|
| Session IDs reveal the answer: evidence IDs contain "answer" [9] | IDs never enter any text or feature; test for this |
| `has_answer`, `answer`, `question_type` leak into retrieval | the loader puts them in a separate gold file |
| Report questions seen too early | the runner refuses them until gate 2 is recorded |
| Same filler on both sides of the split | harmless without learning or tuning; report the overlap |
| Known label errors [13] | do not fix by hand; list them, keep the scores |
| `bm25.py` cuts tied scores differently per machine | build lists on the laptop only; the new runner sorts fully, ties by local ID |
| Python hash order | set `PYTHONHASHSEED=0` |
| Different library versions | pin transformers 4.57.6, huggingface-hub 0.36.2, tokenizers 0.22.2; record dataset and BGE revisions and file hashes |
| fp16 changes rankings | fp32 only; compare 500 pairs and 500 vectors between laptop and Colab |
| Live budget (300 pairs) | no live scoring: export pairs to Colab, and the cache refuses missing pairs |
| OneDrive locks large files | keep the work folder outside OneDrive, or pause syncing; never commit it |

**New files only:** `hybrid_memory/lme_prepare.py` (convert, count, split), `lme_data.py` (loader, local IDs), `lme_run.py` (lists for B, P, C; export; scoring), `lme_stats.py` (tests, decision), `colab_lme.py` (embedding and pairs, with pilot), `tests/test_lme.py`. `bench_data.load`, `tune_snn` and `hybrid_benchmark` accept only the current datasets and stay unchanged.

| step | who approves |
|---|---|
| 1. Approve this plan and freeze the rules | user |
| 2. Gate 0 on LoCoMo tuning questions | user (it counts as a new experiment) |
| 3. Download S-cleaned (277 MB) | **user** |
| 4. Write code and tests; gate 1 | covered by step 1 |
| 5. Embed the tuning memories, on Colab or 1-2 laptop nights | **user** |
| 6. Gate 2; report to the user | **user decides whether to go on** |
| 7. Colab: embed the rest | **user** |
| 8. Laptop: build lists. Colab: score pairs | **user** |
| 9. One run on the report questions, then an independent review | user |

## 10. Sources

| | |
|---|---|
| [1] | paper: https://arxiv.org/html/2410.10813v2 |
| [2] | repository: https://github.com/xiaowu0162/LongMemEval |
| [3] | dataset card: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned |
| [4] | file list: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/main |
| [5] | https://raw.githubusercontent.com/rohitg00/agentmemory/HEAD/benchmark/LONGMEMEVAL.md |
| [6] | 47.7 sessions (38-62), seen in search results only: https://arxiv.org/pdf/2606.20954 |
| [7] | distinct sessions, turns, characters: https://github.com/rich-murphey/claude-mem-search-eval |
| [8] | 487 turns, from a search summary that did not name the paper clearly; [7] and another project (about 550, https://github.com/infinitydb-ai/infinitydb/pull/118) give the same order of size |
| [9] | https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/src/retrieval/run_retrieval.py |
| [10] | https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/src/retrieval/eval_utils.py |
| [11] | https://github.com/munendra07-tech/memory-assistant/pull/21 |
| [12] | https://arxiv.org/html/2606.04194 |
| [13] | issues, for example 39, 40, 41, 54, 66, 67: https://github.com/xiaowu0162/LongMemEval/issues |
| [14] | BEAM paper: https://arxiv.org/html/2510.27246v1 |
| [15] | BEAM data: https://huggingface.co/datasets/Mohammadta/BEAM |
| [16] | MemBench paper: https://arxiv.org/html/2506.21605v1 |
| [17] | MemBench repository: https://github.com/import-myself/Membench |
| [18] | ConvoMem: https://huggingface.co/datasets/Salesforce/ConvoMem and https://arxiv.org/abs/2511.10523 |
| [19] | LoCoMo-Plus: https://arxiv.org/html/2602.10715; LoCoMo-Conv (search result only): https://github.com/MiuLab/LoCoMo-Conv |

**Not confirmed:** the type counts in an official text (the paper shows them only in a figure); how many of the 470 questions have a gold turn (other projects report 419 with user turns only, and 479 under another count); whether the turn counts in [7] are for the cleaned file; whether paper Table 9 is on S or M; the number of cut turns; the T4 embedding speed. Gate 1 and the pilot settle all of these except the Table 9 question. Web pages were read through an automatic summary tool, so check key numbers again at gate 1.
