# Plan: train the SNN on questions an LLM writes for each chunk

*24 December 2026. **Approved by the user**, with system 5, Qwen3-8B-AWQ and three Colab sessions. The decision rule was written and frozen before any question was generated or scored (hash in `colab_genq/FROZEN.json`). Results go to other files; this file is not edited any more. First step: only the pilot of 60 chunks and the check of 30 questions, then stop.*

## 1. Idea

When a chunk is stored, an open LLM writes about 5 questions that the chunk answers. The memory then practises on them before any real question comes. The main test is whether **SNN learning** gives more than simply **putting the same questions in the search index** (an old, strong method called doc2query).

## 2. Data

LoCoMo conversations 0-2, **one memory per conversation**: 419 + 369 + 663 = **1,451 chunks**; 383 tuning questions. SNN seeds 1-3, averaged per question. Conversations 3-9 are not touched.

## 3. The systems

All use BM25 + dense + SNN, RRF (k = 60), top 20, then gte_mb with A0+A3 on the original chunks. A generated question is never shown to the reranker and never returned; it only points to its source chunk.

| | system | what the generated questions do |
|---|---|---|
| 1 | today | nothing (recall@20 is 0.816) |
| 2 | SNN trained | one pass, source chunk +1, no -1: today's word learning rule (word -> chunk synapses) |
| 3 | **control** | BM25: the questions are added to the chunk's text. Dense: score = (1-a) x similarity to the chunk + a x best similarity to one of its questions. SNN untrained |
| 4 | both | 2 and 3 together |
| 5 | extra, my proposal | system 2 without neurons: centred dense plus the same learned word weights and the same cut-off |

**Why 5?** System 3 uses the words *and* the meaning of the questions, while the SNN rule learns only words. So "2 against 3" compares two methods, not neurons against no neurons. Only 5 can say whether the *neurons* matter.

**Settings are chosen without real questions.** Train on 4 generated questions per chunk, choose by recall@20 on the 5th, then train on all. Systems 2 and 3 get six choices each:

- 2: word gain 0.1, 0.3 or 1; SNN weight in the merge 1 or 2.
- 3: a = 0.25, 0.5 or 0.75; dense weight in the merge 1 or 2.
- 4 takes the values chosen for 2 and 3. 5 takes those of 2. The learning rate is not tuned: it has no effect here, because the word group is divided by its own maximum.

Why the merge weight: at weight 1, a chunk that only the SNN finds almost never reaches the top 20 (`docs/SNN_UNIQUE.md` section 2). The third measure would then be close to zero for system 2 whatever it learned.

## 4. Writing the questions

**Input to the LLM:** the chunk, its session date and the previous turn (only to understand "it" or "they"). Nothing else. The bundle for Colab contains no question file.

**Output, up to 5 per chunk:** 1 direct, 2 paraphrased (other words), 2 indirect (about a consequence, reason or situation). Fewer, or none, for small talk.

**Automatic checks:**
- *Distinctive words* = content words of the chunk that occur in at most 2% of the conversation's chunks. Speaker names are allowed. A question that contains one is written again once, then dropped.
- Exact duplicates and unreadable output are dropped. All counts are reported.

**The LLM must not know LoCoMo's questions:**
- The prompt contains only invented examples, none from LoCoMo.
- LoCoMo has been public since 2024, so the LLM **may have seen it in training**. The model card says nothing about this. After the questions are frozen (hash saved), a script compares them with the real ones: same text, or 6 words in a row. Matches are counted, and the result is also computed without them. This finds copies, not looser memory.

## 5. Review of 30 questions, before the full run

- A pilot writes questions for 60 random chunks (20 per conversation).
- A separate reviewer agent judges 30 of them, from 30 different chunks: 10 direct, 10 paraphrased, 10 indirect, 10 per conversation. It sees the chunk, date and previous turn, never the real questions.
- For each: does the chunk answer it? Right type? No distinctive word copied? Natural, and specific enough to point to this chunk?
- **Pass: at least 24 of 30 are answered by the chunk, and at most 3 copy a distinctive word.** All 30 are shown to the user.
- Fail: the prompt is improved once and 30 new ones are judged. A second fail stops the project.
- 30 is a rough check: 24 of 30 means a true share of about 61% to 92%.

## 6. Measures

1. **recall@20** of the merged list (main measure).
2. **hit@1** after A0+A3.
3. **Rescued chunks:** today 72 right chunks (51 questions) are outside the top 50 of both BM25 and dense. How many reach the merged top 20, and how many become rank 1? Also how many are in the SNN's own top 20, and how many right chunks each system loses.

95% intervals from 5,000 resamples by question; sign-flip p.

## 7. Decision rule (fixed now)

Four comparisons on recall@20, Holm-corrected together (A, B, C decide the table below; D decides only what we say about neurons):

| | comparison | question |
|---|---|---|
| A | 3 - 1 | do the questions help a plain index? |
| B | **4 - 3** | does SNN learning add anything on top? |
| C | 2 - 3 | is SNN learning better than the plain index? |
| D | 2 - 5 | do the neurons help? |

A comparison **passes** if the gain is at least 0.01, its interval is above 0, corrected p < .05, and hit@1 is at most 0.01 lower (point estimate).

| result | conclusion |
|---|---|
| B passes | **SNN learning adds something.** System 4 is the candidate |
| B fails, C passes | SNN learning replaces the plain index. System 2 is the candidate |
| B and C fail, A passes | **The questions help, SNN learning is not needed.** System 3 is the candidate |
| none passes | drop the idea |

- "Better final answers" is claimed only if hit@1 itself has an interval above 0 and p < .05.
- **We say the neurons help only if system 2 beats system 5 by the same test.** (Added by the user before anything ran. "The same test" = the four conditions above. This comparison, D = 2 - 5, joins the Holm correction, which now covers four comparisons.)
- System 2 beating system 1 alone is **not** a success for the SNN. It is reported.
- The rescued chunks decide nothing: 72 is too few.
- A candidate is not adopted. It first needs a test on other questions, with separate approval.
- One run. No new prompt, LLM, setting or rule after a real question has been scored.

## 8. The LLM

**Recommended: `Qwen/Qwen3-8B-AWQ`**, thinking switched off, run with vLLM in float16 (the T4 has no bfloat16), temperature 0.7, top-p 0.8, top-k 20, fixed seed. Version and revision are pinned.

- Apache 2.0. The official 4-bit weights are about 5-6 GB (estimate), so they fit a 16 GB T4 with room for batches.
- It works with released software (vLLM 0.8.5 or later).

| alternative | why not first |
|---|---|
| Qwen3.5-4B / 9B (2026, newer) | probably write better, but the cards ask for development versions of vLLM and transformers and link no official 4-bit weights; 9B does not fit in 16 bits |
| Qwen3-4B | the fallback if 8B is too slow or does not load; about 8 GB in 16 bits |

Not verified: that this model runs well on a free T4. The pilot shows it. The LLM and gte_mb need different software versions, so they run in separate sessions.

## 9. Time (estimates; the pilot replaces them)

| step | where | time |
|---|---|---|
| rule review, code, tests on invented data | laptop | about 1 hour |
| setup, pilot of 60 chunks | Colab | 15 min |
| review of 30 questions | reviewer | 5 min |
| all 1,451 chunks, about 7,000 questions, 200,000-300,000 output tokens | Colab | 10-35 min |
| embeddings of the questions (BGE-large) | Colab | 5 min |
| learning, lists, choice of settings | laptop | 10-20 min |
| new gte_mb pairs, probably 5,000-20,000 | Colab | 5-10 min with setup |
| analysis, independent review | laptop | 20 min |

**Together about 2.5-3 hours, of which 40-65 minutes on Colab.** The writing time assumes 150-400 tokens per second in batches; I found no measured T4 number. BM25 and dense lists are built on the laptop only, because Colab breaks ties differently. No live-scoring budget is used.

## 10. What I expect, and limits

- **The control may win.** It gets words and meaning, the SNN only words. Earlier word learning did not help new questions (`docs/HYBRID_RESULTS.md` section 8), but there it got few and partly wrong rewards; here every chunk gets practice.
- Common words, above all names, are linked to many chunks. The SNN rule does not give rare words more weight; BM25 does.
- Leaving out distinctive words makes the questions realistic, but gives BM25 and the word synapses less to hold on to.
- With 383 questions, gains below roughly 0.015-0.02 will probably not be significant.
- These tuning questions were used many times before.
- 13 of 28 questions that all searches miss need the turn before or after. The previous turn is in the LLM's input, so a gain may partly come from that context. It is the same for 2, 3 and 4.
- In a real memory, each new chunk would cost an LLM call (time not measured on the laptop).

## 11. Approved by the user (24 December)

1. This plan and the rule, with system 5.
2. The LLM (downloaded on Colab only) and three Colab sessions: pilot, full run with embeddings, gte_mb scores. **After the pilot everything stops until the user has seen it.**

## Sources
- LLM cards: [Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ), [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B).
- [Doc2Query--](https://arxiv.org/abs/2301.03266): bad generated questions hurt; filtering them helps. [Doc2Query++](https://arxiv.org/pdf/2510.09557): for dense search, keep questions in a separate index. Only abstracts and excerpts were read.
