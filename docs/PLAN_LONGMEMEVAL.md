# Plan: LongMemEval as second conversation benchmark

*24 December 2026, updated the same afternoon. **Plan only: nothing was downloaded or run.** Web facts carry a source number (section 10). "Est." = estimate. The rules below become fixed when the user approves them, before any score exists.*

*The update: new section 0 (what it can test), the current system (gte_mb with A0+A3, 50 chunks per search), a stronger control (dense weight 3), GPU time on Lambda, first-hand question counts. The old version is in git (`b9d3131`).*

## 0. What could it test?

| question | fit | why |
|---|---|---|
| **1. Our main system on data never used for tuning** | **good, the best reason to do it** | no LongMemEval question was ever used here, apart from about ten examples seen on web pages; all settings move over unchanged. Two limits: 470 questions see only gains of about .03, and it is not known whether gte_mb met this public set in its training |
| **2. Questions with several right chunks** | **good** | about 320 of 500 questions have their evidence in two or more sessions [1]; our LoCoMo tuning set has 92 |
| **3. Order of events (the directed links of Step 6)** | **weak** | see below |

**1. Main system.** Two separate questions, each with its own verdict (section 7): does the whole system beat a plain embedding search on new data, and does the SNN add something that more weight for dense does not?

**2. Several right chunks.** About 290-300 questions should be left after the abstention questions, about 250 of them for the report (est.). If the spread is as on LoCoMo, a gain like the lead from Step 4 (+.019) would be found with about 80% chance; on LoCoMo it was about 40%.
- First we only measure how today's system does with one and with several right chunks. **Step 4 stays closed;** testing any idea there needs a separate decision.
- There are no two named speakers here, only "I" and an assistant. Name features will have little to do.

**3. Order of events.** 133 questions are of the type "temporal reasoning", but the type is not what Step 6 needs:
- The examples we could see name both events and ask which came first, or ask how many days or months lie between them or have passed since [1][3]. The search must find the events. The order then follows from their dates, so a link from "before" to "after" is not needed. They belong to question 2.
- Step 6 needs "What did I do after X?" or "Why ...?", where the answer is not named. How many exist is not stated anywhere, and "why" is not a type.
- Half of each history is ShareGPT and UltraChat chats and the sessions are shuffled [1], so neighbouring sessions have nothing to do with each other.
- **Plan:** count them at gate 1 with the frozen word rule of Step 6 (minutes, no GPU). Fewer than 30: NOT TESTABLE here too.

### Counted after the download (24 December 2026, 16:24)

The user approved the download for counting only. The file is in `C:\Users\YarinChen2\LongMemEval\` (outside OneDrive and git), revision `98d7416c`, sha256 `d6f21ea9...` as published. `count.py` there prints numbers only; **no question was read, nothing was scored.**

| type | all | without an answer | usable | one right chunk | two or more |
|---|---|---|---|---|---|
| multi-session | 133 | 12 | 121 | 0 | **121** |
| temporal reasoning | 133 | 6 | 127 | 35 | **92** |
| knowledge update | 78 | 6 | 72 | 2 | **70** |
| single session, user | 70 | 6 | 64 | 62 | 2 |
| single session, assistant | 56 | 0 | 56 | 56 | 0 |
| single session, preference | 30 | 0 | 30 | 19 | 11 |
| **together** | **500** | **30** | **470** | **174** | **296** |

- **Every usable question has at least one labelled right turn**, so this part of gate 1 is passed (at least 90% needed). In 32 questions one of the evidence sessions has no labelled turn.
- 886 right chunks in total, 1.9 per question; 300 questions have evidence in two or more sessions.
- **For question 2 of section 0: 296 usable questions against 92 on our LoCoMo tuning set.** This replaces the estimate of 290-300.
- Not counted, because it was not asked for: order questions by the word rule of Step 6, long turns that would be cut, chunks per memory.

## 1. Recommendation

- Use **LongMemEval-S, cleaned version**: one chunk per turn, one memory per question.
- Move the LoCoMo per-conversation settings over **unchanged**. No re-tuning.
- Compare the proposed system with BM25 + dense, and also with a **control that gives dense three times the weight**.
- The first cheap check, the control on LoCoMo, is already answered (section 8). The next one is counting, right after the download, then 70 tuning questions.

**Why the control matters.** With the LoCoMo per-conversation settings, the entity and concept gains are 0. The SNN is then only a sparse code of the same BGE embedding that dense uses. A gain over BM25 + dense could simply mean "dense deserves more weight". Without the control, a positive result does not answer the main question. On LoCoMo dense with weight 3 already does as well as the SNN, so **"only more dense" is the likely result here too.**

## 2. The dataset

| fact | value | source |
|---|---|---|
| questions | 500, of which 30 are abstention (no answer exists) | [1][2] |
| types | multi-session 133, temporal 133, knowledge-update 78, single-session-user 70, -assistant 56, -preference 30 | counts [5], third party. They fit the paper's figure 9a: 27, 27, 16, 14, 11 and 6% [1] |
| evidence sessions per question | 1: about 175; 2: 250; 3: 40; 4: 18; 5: 10; 6: 2. **Two or more: about 320** | read by eye from the bars of figure 9b [1]; includes abstention questions |
| kinds of temporal questions | which came first; how much time between; not counted anywhere | examples in [1][3] |
| history | half simulated chats, a quarter ShareGPT, a quarter UltraChat, shuffled | [1] |
| S | about 40 sessions by the README, about 50 by the paper, 47.7 measured by others; about 115k tokens per question | [1][2][6] |
| M | about 500 sessions, 1.5M tokens per question | [2] |
| Oracle | evidence sessions only | [2] |
| S, turns | 487 per question on average; 199,509 turns in 19,195 distinct sessions, 198M characters | [7][8], third party |
| evidence labels | sessions: `answer_session_ids`; turns: `has_answer: true` | [2] |
| cleaned release | September 2025; removes history sessions that interfered with the answers; replaces the original | [2][3] |
| file sizes | Oracle 15.4 MB, **S 277.4 MB**, M 2.74 GB, checked again in the file list | [4] |
| licence | MIT. Filler comes partly from ShareGPT and UltraChat; their own terms were not checked | [2][3][1] |

**Official retrieval scoring** [9][10]: k = 1, 3, 5, 10, 30, 50; recall_any, recall_all, NDCG. It stores **user turns only** and skips abstention questions and questions with no user-side evidence. One outside run was left with 419 questions [11].

**Published numbers.** None matches our setup (turn level, both speakers, S-cleaned, reranked).

| source | level | result |
|---|---|---|
| paper, Table 9 [1] | round, R@5 / R@10 | BM25 .472 / .538; Contriever .589 / .747; Stella .660 / .784. S or M is not stated there; some rows equal Table 3, which is for M |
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
| dates | in the metadata; only the reranker reads them, together with the previous turn (A3), as in today's `MemoryUnit` |
| long turns | about 990 characters on average (LoCoMo 146). BGE and gte_mb cut at 512 tokens; BM25 reads everything. Report how many turns, and how many gold turns, are cut |

**One memory per question means:**
- About 470 small SNNs instead of 10. Vectors are shared, but **sparse codes are not**: each SNN centres on the mean of its own memory.
- A memory of 487 turns gets 19 concept clusters (chunks / 25, minimum 16). With the transferred gain of 0 they have no effect.
- Use local IDs 0..n-1 inside each memory. `FeatureSNNMemory` creates neurons up to the largest ID, so global IDs would allocate about 200,000 per memory.
- Feedback learning has nothing to build on (one question per memory). This benchmark tests **retrieval only**.

## 4. Costs (all estimates; a 5-minute pilot must replace them)

**GPU time on Lambda** (one 2080 Ti, 11 GB, fp32):

| step | amount | T4, from our measured speed | **Lambda 2080 Ti** (guess: 1.5 to 2.5 times a T4) |
|---|---|---|---|
| pilot and check against the laptop (500 vectors, 500 pairs) | - | 10 min | 5-10 min |
| embed the 70 tuning memories | at most 34,000 turns | 20-30 min | 8-20 min |
| embed everything | 199,509 turns + 500 questions | 1.9-2.7 h | **0.8-1.8 h** |
| gte_mb A0+A3, all questions | 24,000-33,000 pairs | 8-18 min | 5-12 min |
| **together** | | 2.3-3.2 h | **about 1-2.2 h, in 2 or 3 jobs of at most 90 min** |

Plus one setup job without a GPU. Today's setup took 1.5 h, with a model four times as large.

**Storage:**

| | laptop | Lambda |
|---|---|---|
| dataset S-cleaned | 0.28 GB | the turns only, about 0.2 GB |
| vectors (1,024 numbers in fp32 per turn) | 0.8 GB, for a while 1.6 GB | 0.8 GB |
| BGE-large and gte_mb | already there | about 2 GB |
| second Python environment | - | 5-8 GB (guess) |
| tables, lists, scores | about 0.5 GB | small |
| **together** | **about 2.5 GB** | **about 8-11 GB**, next to the 18 GB in use now |

The second environment is needed because the one on Lambda has transformers 5.24.1 and ours is pinned at 4.57.6. How much space we may use there is not known: ask or look it up first.

**On the laptop:** BM25, dense and the SNN with 3 seeds for 470 memories, 25-40 min. Embedding everything there would take 33-91 h: not sensible.

**Speed for the user:** with A0+A3 a question would take about **7-15 s** on the laptop (20 long turns, each read twice), against 2.5-4.0 s on LoCoMo. **That is above the 5 s limit.** The rule names only LoCoMo and LIMIT, so the user must decide whether it applies here. Quality can be measured on the GPU either way.

**Basis:**
- *T4:* gte_mb was measured at 80 pairs/s with 145 tokens, about 11,600 tokens/s. BGE-large has 2.2 times the parameters, so about 5,200 tokens/s. No speed of ours was measured on a 2080 Ti.
- *Tokens:* 198M characters [7] are about 250 tokens per turn; after cutting at 512 tokens 35-50M in total.
- *Pairs:* the lists of the systems share most chunks, about 25-35 different ones per question, each read twice.
- *SNN:* 1-4 s per LoCoMo conversation for 3 seeds (`logs/results_locomo.log`).
- *Laptop speed for the user:* tokens per question against LoCoMo's 3,200, times 2.4 and 4.0 s of reranking (`UNIT_SPEED.md`, handbook 02 section 13).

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
| **E** plain | dense only | none |
| **B** baseline | BM25 1, dense 1 | gte_mb with A0+A3, top 20 |
| **P** proposed, today's `MemoryUnit` | BM25 1, dense 1, SNN 1 (seeds 1-3, averaged) | same |
| **C** control | BM25 1, dense **3** | same |

## 7. Measures and decision rule

**Verdict A, the whole system:** P against E, recall@10 on the report questions. "Holds on new data" if the interval of P - E is above 0. **Verdict B, the SNN:** the table below. The two are given separately.

- **Primary measure:** turn-level **recall@10 after reranking**, report questions. On LoCoMo this is where the SNN helped (+0.023).
- **Test:** paired by question; bootstrap 95% interval and sign-flip p. If questions share evidence sessions, resample them as groups.

| result | condition | meaning for the main question |
|---|---|---|
| **Positive** | P - B **and** P - C both have an interval above 0 and p < .05, and hit@1 of P is at most 0.01 below B | the SNN adds something on a second dataset that extra dense weight does not |
| **Only more dense** | P - B passes, P - C does not | no evidence for the SNN itself; dense weight 3 is the simpler explanation |
| **Negative** | P - B does not pass and its interval ends below +0.03 | a gain of 3 points or more is unlikely; the LoCoMo gain did not carry over |
| **Unclear** | anything else | report as unclear; do not add tests until something passes |

Both comparisons must pass, so no correction for multiple tests is needed.

**Several right chunks:** P, B, C and E are also reported apart for questions with one and with two or more gold turns. No decision; it shows where today's system loses chunks.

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
| **0, already answered** (`SNN_UNIQUE.md`) | recall@20 on the LoCoMo tuning questions: P .816; dense weight 2: .791 (p .015); **dense weight 3: .812 (p .72)** | dense weight 3 does about as well as the SNN, so by this gate **the user decides whether to go on**. The control is now weight 3, the stronger one, chosen before any LongMemEval score |
| **1** (minutes, after download) | count turns, gold turns, cut turns, duplicates, evidence sessions without a gold turn, questions with two or more gold turns, order questions by the word rule of Step 6 | fewer than 90% of the 470 questions have a gold turn, or the format differs from section 2. The two counts decide only whether questions 2 and 3 of section 0 can be asked |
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
| fp16 changes rankings | fp32 only; compare 500 pairs and 500 vectors between laptop and Lambda (the laptop scores need the user's OK, or saved ones) |
| Live budget (300 pairs) | no live scoring on the laptop: export pairs to Lambda, and the cache refuses missing pairs |
| OneDrive locks large files | keep the work folder outside OneDrive, or pause syncing; never commit it |

**New files only:** `hybrid_memory/lme_prepare.py` (convert, count, split), `lme_data.py` (loader, local IDs), `lme_run.py` (lists for B, P, C; export; scoring), `lme_stats.py` (tests, decision), `lme_gpu.py` (embedding and pairs, with pilot, for Lambda), `tests/test_lme.py`. `bench_data.load`, `tune_snn` and `hybrid_benchmark` accept only the current datasets and stay unchanged.

| step | who approves |
|---|---|
| 1. Approve this plan and freeze the rules, knowing the answer of gate 0 | **user** |
| 2. Download S-cleaned (277 MB) to the laptop | **user** |
| 3. Write code and tests; gate 1 | covered by step 1 |
| 4. Lambda: a second environment inside `~/genq_pilot2` (setup job without a GPU, about 8-11 GB) | **user** |
| 5. Lambda: pilot, then embed the tuning memories (1 GPU, under 45 min) | **user** |
| 6. Gate 2; report to the user | **user decides whether to go on** |
| 7. Lambda: embed the rest, then score the pairs (1 GPU, 2 jobs of at most 90 min) | **user** |
| 8. One run on the report questions, then an independent review | user |

Step 1 of `docs/ideas/` comes first: nothing here uses Lambda or the laptop until it is finished.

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

**Not confirmed:** the exact type counts in an official text (the paper gives percentages in a figure, and they fit); how many temporal questions ask about order; how many of the 470 questions have a gold turn (other projects report 419 with user turns only, and 479 under another count); whether the turn counts in [7] are for the cleaned file; whether paper Table 9 is on S or M; the number of cut turns; the speed on a 2080 Ti; the space we may use on Lambda; whether gte_mb met LongMemEval in training. Gate 1 and the pilot settle the counts and the speed. Web pages were read through an automatic summary tool, so check key numbers again at gate 1.
