# Start here: the hybrid SNN memory project

*Handbook written 23 December 2026 from the files in `docs/`, the code, and the result files. It summarises; the result files are the truth. Paths are relative to the project root. "Checked" means compared with a result file (JSON, CSV or log), not only copied from a doc.*

## What the project is

A long-term memory unit for an LLM agent, so the agent does not reread its whole history. Each piece of history (a **chunk**) is stored once. A question returns only the few relevant chunks, each with a pointer to its source.

Three searches run in parallel: **BM25** (exact words), **dense** (BGE-large embeddings) and a **spiking neural network** (SNN, one address neuron per chunk). Their lists are merged by **RRF** and the top 20 are reranked by **gte_mb**. After the answer, a **teacher** grades the results and the SNN learns from the rewards.

The research question: can a brain-style associative memory be a good retrieval memory, and can it do something plain vector search cannot?

## Current state in one page

| topic | where it stands | detail |
|---|---|---|
| Answering reranker | gte_mb at depth 20; replaced MiniLM-L6. **Default in `MemoryUnit` since 24 December**, with context (A0+A3) where a chunk has a date or a previous turn | 02 §4, 01 §2 |
| Full LIMIT, recall@2 | proposed system 0.961; BM25 + dense 0.919; difference +0.042, p < .001 | 02 §2 |
| LoCoMo per conversation | hit@1 0.561 vs 0.556, a tie; recall@5 +0.018 and recall@10 +0.023, both significant | 02 §1 |
| LoCoMo pooled | hit@1 0.554 vs 0.559; a tie on all three metrics | 02 §1 |
| limit_small | 0.995 vs 0.995, a tie | 02 §3 |
| Escaping the embedding limit | **No.** The SNN's LIMIT gain comes from its entity neurons, which act like phrase matching. The part that sees only the embedding never beats dense | 02 §2 |
| Stream learning, SNN's own list | It learns: pilot recall@10 on new questions +0.030 to +0.047 where significant (tuned start) | 02 §5 |
| Stream learning, final answer | **No significant gain in hit@1 in any run** | 02 §5, §8 |
| Best learning result | With the oracle (gold-label) teacher, fused recall@20 +0.030, p .0005. With the real teacher +0.010, not significant | 02 §8 |
| Unseen conversation | No transfer to the fused list or the answer | 02 §8 |
| Learning for five passes | No gain shown over one pass | 02 §15 |
| Reranking with context (A0+A3) | **confirmed on 1,152 held-out LoCoMo questions:** hit@1 .561 → .604 per conversation, .554 → .597 pooled (✓). 4.00 s per question on a rested laptop, 5.35 s right after heavy work. Adopted for LoCoMo by the rule and built into `MemoryUnit` | 02 §13 |
| **What the SNN adds on LoCoMo** | about the same as a plain third list from the same embedding, without neurons (tuning questions) | 02 §16 |

Sources: `results/gte_mb/tests.json`, `results/stream/pilot_summary.json`, `results/stream/confirm_summary.json` (all checked).

**In one sentence:** the retrieval system is solid and the SNN helps on LIMIT (through name matching, which needs no neurons) and on LoCoMo per-conversation recall (where a plain list from the same embedding does about as well on tuning questions), but learning from feedback does not yet improve the final answer.

**Nothing is running** (24 December; see `docs/STATUS.md`). Older next steps are in 04 §3, the newest drafts in `docs/PLAN_NEXT_TESTS.md`. Teacher exploration finished on 23 December: no gain with the real teacher (02 §14).

## Three things that catch newcomers

1. **`MemoryUnit` changed on 24 December.** It now reranks the top 20 with gte_mb and A0+A3, and learning is off by default. `reranker="minilm"` gives the old behaviour. The old benchmark scripts (`hybrid_benchmark`, `learning`) still use MiniLM, so the old tables can be reproduced. See 01 §2 and 04 §2.
2. **Many docs are from the MiniLM era (2–3 December).** Their retrieval-only numbers still hold. Their "+ rerank" and learning numbers are superseded.
3. **Conversation numbers differ by one between docs.** Code and the newer docs count from 0, older docs from 1. See 05, "Conversation numbering".

## Reading order

| # | file | read it for |
|---|---|---|
| 1 | `00_START_HERE.md` | this page |
| 2 | `04_OPEN_ITEMS_AND_RULES.md` | the working rules (**read before running anything**), open items, disagreements between docs |
| 3 | `01_SYSTEM.md` | how storing, retrieval, the teacher and learning work; the code map |
| 4 | `02_RESULTS.md` | all current numbers, and what is superseded |
| 5 | `03_HISTORY_AND_DECISIONS.md` | how the project got here, and what was dropped |
| 6 | `05_GLOSSARY.md` | look up any term |

## Files removed on purpose

The user removed `PROMPT_2_build_the_hybrid_SNN_memory.md`, `TPAM_SNN_project_summary.pdf` and `promet1.pdf` on purpose. **Do not restore them.** No code reads them. They were read for this handbook from commit `bcc80a6`; "git HEAD" next to their names means that commit.

`CLAUDE.md` was restored by the user and updated on 23 December 2026. It points here for details.

## Every document read

Status: **current** = trust it; **partly** = some parts superseded; **superseded** = history only.

| document | what it holds | status |
|---|---|---|
| `docs/RECAP_2026-12-15.md` | overview of the 13–15 December session: decisions, results, rules | **current**; small errors listed in 04 §5 |
| `docs/Hybrid spiking memory for LLM agents.pdf` | 8 slides, titled "Progress update, 15 December 2026" | **current** as a presentation; simplified, a few wrong numbers (04 §5) |
| `docs/GTE_RESULTS.md` | benchmark rerun with gte_mb, all tables and paired tests | **current**; main source for 02 §1–3 |
| `docs/RERANKER_CHOICE.md` | choice of answering model and teacher, speed, error rates | **current**; its §6 teacher part is replaced by §9, and §9's team choice by §10 |
| `docs/STREAM_RESULTS.md` | tables of the 130-run stream-learning pilot | **current for the pilot only**; no check, re-tune or confirmation |
| `docs/PLAN_STREAM_LEARNING.md` | design of the learning mechanisms, protocol, success criteria, addendum | **partly**: design valid; teacher, run counts and rerank depth changed |
| `docs/HYBRID_RESULTS.md` | first full results of the hybrid (2 December) | **partly**: retrieval-only rows valid; reranked rows and learning are MiniLM-era |
| `docs/HYBRID_TABLES.md` | generated tables behind it, and the tuned settings | **partly**, same split |
| `docs/SYSTEM_WALKTHROUGH.md` | the SNN explained piece by piece, decisions, tuning | **partly**: mechanism valid; reranker and reward are MiniLM-era |
| `docs/THETA_EXPERIMENTS.md` | threshold exploration, θ 0.2 and 0.4 | **partly**: conclusions about θ valid; reranked rows use MiniLM |
| `docs/BENCHMARKS_EXPLAINED.md` | what LoCoMo, LIMIT and the TPAM capacity test measure | **partly**: descriptions valid; "our best score" superseded |
| `docs/EMBEDDER_EXPLAINED.md` | how BGE-large works and why dense search fails here | **current** (no reranker involved) |
| `docs/proggres.md` | progress report of 3 December | **superseded** by the recap and `GTE_RESULTS.md` |
| `docs/traces/trace_limit_3.txt` | one LIMIT question, step by step | **partly**: mechanism valid, MiniLM reranker |
| `docs/traces/trace_locomo_489.txt` | one LoCoMo question, per conversation | **partly**, same |
| `docs/traces/trace_locomo_489_pooled.txt` | the same question, pooled memory | **partly**, same |
| `docs/traces/trace_learn_limit.txt` | one learning step on LIMIT, old reranker reward | **superseded** teacher; update rule valid |
| `docs/traces/trace_learn_limit_oracle.txt` | the same with the oracle reward | valid example |
| `docs/traces/trace_learn_locomo.txt` | one learning step on LoCoMo, old reranker reward | **superseded** teacher; update rule valid |
| `docs/traces/trace_learn_locomo_oracle.txt` | the same with the oracle reward | valid example |
| `CLAUDE.md` | agent notes: pointers to this handbook, TPAM code, data, commands | **current** (updated 24 December) |
| `PROMPT_2_build_the_hybrid_SNN_memory.md` (git HEAD) | the build specification of the hybrid | history; the design intent is still useful |
| `TPAM_SNN_project_summary.pdf` (git HEAD) | the TPAM phase: design, steps, results | history |
| `promet1.pdf` (git HEAD) | first briefing, image-only PDF | history |
| `README.md` (root) | layout, setup, use of `MemoryUnit`, data and run commands | **current** (updated 24 December); its run commands rebuild the MiniLM-era tables |

**Not found:** `docs/presentation_2026-12-15.pdf`, which the recap cites. The slide deck in the second row has the same date and content, so it is very probably the same file under another name (inferred, not confirmed).
