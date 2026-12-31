# Plan: train the SNN on questions an LLM writes for each chunk

*24 December 2026. **Approved by the user**, with system 5, Qwen3-8B-AWQ and three Colab sessions. Version 1 was frozen before the first pilot (copy: `colab_genq/PLAN_frozen_1.md`). **That pilot failed its check** (`docs/GENERATED_QUESTIONS_PILOT.md`). This is version 2, frozen before the second and last pilot (hash in `colab_genq/FROZEN_2.json`). It has the user's additions to sections 4 and 5 and the five changes of the rule's reviewer (`docs/REVIEW_GENERATED_QUESTIONS_RULE.md`), all made before any real question was used. Results go to other files. After the freeze only section 12 (the machine) was added. The exact frozen text is `colab_genq/PLAN_frozen_2.md`; the hash in `FROZEN_2.json` belongs to that copy.*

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
- 4 takes the values chosen for 2 and 3. 5 keeps the merge weight of 2 but picks its own word gain from the same three. The learning rate is not tuned: it has no effect here, because the word group is divided by its own maximum.

Why the merge weight: at weight 1, a chunk that only the SNN finds almost never reaches the top 20 (`docs/SNN_UNIQUE.md` section 2). The third measure would then be close to zero for system 2 whatever it learned.

## 4. Writing the questions

**Input to the LLM:** the chunk, its session date and the previous turn (only to understand "it" or "they"). Nothing else. The bundle for Colab contains no question file.

**Output, up to 5 per chunk:** 1 direct, up to 2 paraphrased (other words), up to 2 indirect (a reason, a result or a situation). Fewer good ones are better than 5 weak ones.

**Rules for every question** (version 2):
- It names the person it is about.
- It is specific enough that a reader could find one particular moment in the conversation.
- The LLM quotes the words of the chunk that answer it.
- **A chunk that is only a reaction** (praise, thanks, encouragement, a greeting, a question back) **gets no questions.** The number of chunks without questions is reported.

**Two steps:** the LLM writes the questions, then gets them back once, with the problems the script found, to correct or delete them.

**Automatic checks after the second step.** A question is dropped if
- it contains a *distinctive word*: a content word of the chunk that occurs in at most 2% of the conversation's chunks, also with 's, plural, -ing or -ed. Speaker names are allowed;
- it names neither of the two speakers;
- its quote is not in the chunk, word for word (the previous turn does not count);
- it is a duplicate or unreadable.

**A question is never dropped because BM25 or dense cannot find its chunk.** Those are the ones we need most. No search is used to check questions. All counts are reported.

**The LLM must not know LoCoMo's questions:**
- The prompt contains only invented examples, none from LoCoMo.
- LoCoMo has been public since 2024, so the LLM **may have seen it in training**. The model card says nothing about this. After the questions are frozen (hash saved), a script compares them with the real ones: same text, or 6 words in a row. Matches are counted, and the result is also computed without them. This finds copies, not looser memory.

## 5. Review of 30 questions, before the full run

- A pilot writes questions for 60 random chunks (20 per conversation). The second pilot uses 60 other chunks.
- A separate reviewer agent judges 30 of the questions, from 30 different chunks: 10 direct, 10 paraphrased, 10 indirect, 10 per conversation. If too few chunks have questions, the balance over conversations is given up first, then the balance over types. If fewer than 30 chunks have questions, some chunks give two. The reviewer never sees the real questions.
- For each question: does the chunk itself answer it? Right type? Distinctive word copied? Natural? **Specific or vague?**
- *Specific* = a reader who can search the whole conversation would find the one moment the question asks about. Otherwise it is *vague*. The reviewer may read the conversation to judge this.
- **Pass, all three:** at least 24 of 30 are answered by the chunk, at most 3 copy a distinctive word, **at most 8 are vague** (limit added by the user before the second pilot).
- The first pilot failed (19 answered). The prompt has now been improved once. **If the second pilot fails too, the experiment ends.**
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
| B and C fail, A passes | **The questions help; SNN learning is not needed, or not shown to add anything** (see below). System 3 is the candidate |
| none passes | drop the idea |

**A candidate must also beat system 1** (gain at least 0.01, interval above 0, p < .05, hit@1 at most 0.01 lower). Otherwise there is no candidate. If B and C both pass, the candidate is 2 or 4, whichever has the higher recall@20.

**Learning or merge weight?** A, B and C also need a win over a twin with the same merge weights (interval above 0, p < .05). Twin for A and C: no generated questions. Twin for B: no word synapses. If 4 beats only its twin: "learning helped, but the merge weight cost more."

**"Not needed" or "not shown"?** "Not needed" only if the upper end of B's interval is below +0.02. Otherwise: "not shown to add anything."

- "Better first chunk" is claimed only if hit@1 of the candidate minus system 1 has an interval above 0 and p < .05. Nothing is claimed about answers; none are measured.
- **We say the neurons help only if system 2 beats system 5 by the same test.** (Added by the user before anything ran. "The same test" = the four conditions above. This comparison, D = 2 - 5, joins the Holm correction, which now covers four comparisons.) If D passes we say: "with the same learned words, the neuron code beat a plain centred cosine", not "learning needs neurons". If D fails: "not shown". The difference between 2 and 5 without any learning is reported beside it.
- System 2 beating system 1 alone is **not** a success for the SNN. It is reported.
- The rescued chunks decide nothing: 72 is too few.
- A candidate is not adopted. It first needs a test on other questions, with separate approval.
- One run. No new prompt, LLM, setting or rule after a real question has been scored.

**Details fixed before any code** (the reviewer's proposals for open points):
- The held-out question for choosing settings: one random question per chunk (fixed seed), only from chunks with at least 2. One choice for all conversations and seeds. Ties: the smaller value.
- Chunks without questions: system 3 uses the chunk's own similarity; the SNN learns nothing for them.
- Generated questions are embedded with the BGE question prefix; one vector for all uses.
- Training: all chunks are stored first, then questions in chunk order, top 50 fired. 4 uses the same synapses as 2.
- System 5: max(0, centred cosine) / best + gain x word input / best; keep above 0.3 of the best; top 50; ties to the smaller chunk number. Swap test as in the LIMIT test.
- BM25: each question is appended once; k1 and b unchanged.
- Statistics: average the seeds first; Holm on the four two-sided p values; the tests against system 1 and the twins use uncorrected p; unrounded limits; 20,000 sign flips.
- Copied real questions: the matching generated ones are removed and everything is trained again; reported, decides nothing.
- Conversations 0, 1 and 2 are also reported separately.
- The held-out question comes from the same LLM as the training questions, so the choice of settings probably favours heavy use of them.

## 8. The LLM

**Recommended: `Qwen/Qwen3-8B-AWQ`**, thinking switched off, run with vLLM in float16 (the T4 has no bfloat16), temperature 0.7, top-p 0.8, top-k 20, fixed seed. Version and revision are pinned.

- Apache 2.0. The official 4-bit weights are about 5-6 GB (estimate), so they fit a 16 GB T4 with room for batches.
- It works with released software (vLLM 0.8.5 or later).

| alternative | why not first |
|---|---|
| Qwen3.5-4B / 9B (2026, newer) | probably write better, but the cards ask for development versions of vLLM and transformers and link no official 4-bit weights; 9B does not fit in 16 bits |
| Qwen3-4B | the fallback if 8B is too slow or does not load; about 8 GB in 16 bits |

The first pilot showed that it runs on a free T4 (188 tokens per second). The LLM and gte_mb need different software versions, so they run in separate sessions.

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

**Together about 2.5-3 hours, of which 40-65 minutes on Colab.** The writing time assumes 150-400 tokens per second in batches; The first pilot measured 188. BM25 and dense lists are built on the laptop only, because Colab breaks ties differently. No live-scoring budget is used.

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

## 12. Machine of the second pilot (24 December, after the freeze)

**It ran once, on Colab (Tesla T4), 24 December, 13:00, as the frozen plan says.** So nothing changed against sections 1-11.

Colab had refused a free GPU four times that morning. With the user's approval, the Technion Lambda cluster was prepared as a second path (`lambda_genq/`): the same frozen files, model revision, checks and rule, on an RTX 2080 Ti (11 GB). A lock (`lambda_genq/claim_pilot2.py`) made sure that only one machine could start. Colab gave a GPU first. The Lambda setup job (377924, no GPU) was cancelled before it had finished; no pilot ran there.

| | first pilot | second pilot |
|---|---|---|
| machine | Colab, Tesla T4 | Colab, Tesla T4 |
| vLLM, torch, transformers | 0.35.0, 2.14.0, 5.24.1 | the same |
| Python | not recorded | 3.13.18 |
| all packages | not recorded | `colab_genq/out/installed_colab.txt` |

## Sources
- LLM cards: [Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ), [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B).
- [Doc2Query--](https://arxiv.org/abs/2301.03266): bad generated questions hurt; filtering them helps. [Doc2Query++](https://arxiv.org/pdf/2510.09557): for dense search, keep questions in a separate index. Only abstracts and excerpts were read.
