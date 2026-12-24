# Plan: MemReranker-4B as the answering reranker

*Written 24 December 2026. A plan only: nothing was scored, computed or downloaded for it. LoCoMo tuning questions (conversations 0-2, 383 questions, pooled memory) and the 200 LIMIT tuning queries.*

## 1. Recommendation: drop it as an answering model

- **It cannot meet the 5 s rule on this laptop.** My estimate is 70 s per question on LoCoMo and 150 s on LIMIT. The laptop has 15.7 GB of memory, and the fp32 weights alone need 15 GiB.
- **Its main result is already known.** hit@1 is 0.637 on the tuning questions. gte_mb has 0.556, and gte_mb with context (A0+A3) has 0.616.
- **Its LoCoMo scores can't be fully trusted.** Nobody says whether LoCoMo was in its training data, and a held-out check would not solve this.
- **It does not help the main question** (what the SNN adds).
- **Worth doing later, if you want an upper bound:** step 1 below. It is free and uses saved scores. No Colab run unless step 1 passes.

## 2. The question

Does MemReranker-4B put a right chunk first more often than **A0+A3**, the best score we have? Beating A0 (today's system) is not enough: A0+A3 already does that. A0+A3 is itself over the speed limit (5.35 s), so it is a yardstick here, not a working system.

## 3. What the public pages say

| fact | source |
|---|---|
| Repository `IAAR-Shanghai/MemReranker-4B`, Apache-2.0, fine-tuned from Qwen3-Reranker-4B; weights stored in bf16 | [card](https://huggingface.co/IAAR-Shanghai/MemReranker-4B) |
| Prompt: Qwen3 yes/no template; score = "yes" against "no". The examples allow up to 8,192 tokens; our pairs are far shorter | [card](https://huggingface.co/IAAR-Shanghai/MemReranker-4B) |
| 36 layers, width 2,560, shared input and output embedding | [config](https://huggingface.co/IAAR-Shanghai/MemReranker-4B/raw/main/config.json) |
| Training: public Rank-DistiLLM data, about 1M general pairs, about 50K synthetic multi-turn dialogue pairs | [paper](https://arxiv.org/html/2605.06132v2) |
| **LoCoMo and LongMemEval are both test sets in the paper** | [paper](https://arxiv.org/html/2605.06132v2) |
| Reported LoCoMo MAP: 0.737; its base model 0.689; Qwen3-Reranker-8B 0.721. LongMemEval MAP: 0.804 | [paper](https://arxiv.org/html/2605.06132v2) |
| A 0.6B version exists (LoCoMo MAP 0.715), but I found only a hosted service, no open weights | [card](https://huggingface.co/IAAR-Shanghai/MemReranker-4B), [search](https://huggingface.co/api/models?search=MemReranker) |

**Contamination risk: unresolved.**
- The paper does not name the source of the dialogue data, and does not say that LoCoMo or LongMemEval was kept out.
- It warns that public test data can inflate results through "test-set leakage", but describes no check of its own training data.
- Its LoCoMo tables add up to 1,540 questions (282 + 321 + 96 + 841). That looks like all ten conversations, so our held-out ones were very likely among its test questions.
- LoCoMo conversations 3-9 are just as public as 0-2. **So our held-out check protects against our own tuning, not against this risk.** LongMemEval has the same problem. Only new or private conversations would be a clean test.

## 4. What is already saved

"M" = MemReranker-4B. A3 and M3 = the chunk with its session date and previous turn.

| scores | pairs saved, of those needed for the top 20 |
|---|---|
| **M0** (M, chunk alone, fp16), LoCoMo pooled | **7,660 of 7,660: complete, all 383 questions** |
| Its base model Qwen3-Reranker-4B, same pairs, fp16 | 7,660 of 7,660 |
| gte_mb: A0 and A3 | 7,660 of 7,660 each |
| M0, LoCoMo per conversation | 6,409 of 7,660; only 90 questions complete |
| M3 | none |
| M0, LIMIT | none of 4,000 |

Files: `results/teacher_search/colab_fp16/scores_mem4b_s1.npz`, `work/rr_cache_gte_mb.npz`, `results/context_teacher/scores.npz`.

**Already reported** (`docs/TEACHER_SEARCH.md` §6): M0 against A0, hit@1 +0.081 [+0.044, +0.117], p < .001. The base model reached 0.587.

**Could be computed for free, but not done, because the rule must be approved first:** M0 against A0+A3 with an interval; the mixes C2 and C3 below; recall@5 and recall@10; results by conversation; M0 against its base model.

## 5. Candidates: four, no more

"+" = equal-weight mean of z-scores over the question's 20 chunks. No weight is tuned.

| | candidate | needs |
|---|---|---|
| C1 | M0 | saved |
| C2 | M0+A0 | saved |
| C3 | M0+A0+A3 | saved |
| C4 | M0+M3 | 7,660 new pairs on Colab |

M3 without M0 is reported but cannot win: for gte_mb, context alone fixed 46 questions and broke 37.

## 6. Decision rule (proposed; to be fixed before step 1)

A candidate passes on quality only if **all four** hold:

| | condition |
|---|---|
| 1 | hit@1 above **A0+A3**: 95% interval above 0 (5,000 resamples by question), and sign-flip p < .05 after Holm correction over **four** candidates, even if C4 is never run |
| 2 | recall@5 not below A0+A3 |
| 3 | hit@1 not below A0 in any of the three conversations |
| 4 | LIMIT recall@2 at most 0.01 below gte_mb's 0.980 (checked in step 2) |

To become the **answering model** it must also take **at most 5 s per question on average on both LoCoMo and LIMIT**, measured on the laptop. I expect every candidate to fail this. A pass on conditions 1-4 alone is only an **upper bound**.

**Early stop:** if none of C1-C3 meets conditions 1-3, the plan ends, with no Colab run. C4 is then not tested.

**Power.** The known interval of M0 against A0 gives a standard error of about 0.019. If it is similar here:

| | smallest gain found 80% of the time |
|---|---|
| 383 tuning questions, one test | about +0.05 |
| 383 tuning questions, strictest Holm step | about +0.06 |
| 1,152 held-out questions, one test | about +0.03 |

The reported averages differ by only **+0.021** (0.637 − 0.616). **So C1 will probably not pass, even if it is truly a little better.** No pass would mean "not shown", not "equal".

## 7. Cost on a Colab T4

Basis: the earlier run scored 19,548 pairs (2.32M tokens) in 18.9 minutes, with an fp16 peak of 8.6 GiB. Token counts are from the model's own tokenizer, except M3 (about 51 more tokens per pair, from the gte_mb count).

| job | pairs | tokens | scoring time (estimate) |
|---|---|---|---|
| M3, LoCoMo pooled | 7,660 | 1.3M | 11 min |
| M0, LIMIT | 4,000 | 1.0M | 8 min |
| fp32 check | 500 | about 0.1M | 5-15 min (guess) |
| **step 2 in total** | **12,160** | **2.4M** | **about 1 hour with setup and download** |
| held-out, only with separate approval: M0 / M3 | 23,040 each | 2.8M / 4.0M | 23 / 33 min |

LIMIT has no dates or previous turns. There, C3 is judged as M0+A0 and C4 as M0.

The free T4 costs nothing, but [Colab does not guarantee a GPU](https://research.google.com/colaboratory/faq.html).

**Precision.** About 4.02 billion weights: 15.0 GiB in fp32, 7.5 GiB in fp16. A T4 has 16 GB, a little under 15 GiB usable, so fp32 does not fit with working memory.
- fp16 matched the card's three examples within 0.02. That is not a test of ranking.
- **Check:** score 25 whole questions (500 pairs, chosen at random with a fixed seed) in fp32, with some layers kept in the computer's main memory. Report the largest score change and how many first places change.
- **Then on all 383 questions:** count those where the first two chunks are closer than twice that largest change. If flipping all of them against the candidate would undo condition 1, the result is "not decided".
- These scores are valid for fp16 only. Another precision, such as 4-bit, needs its own test.
- Use the pinned versions of the earlier run (transformers 5.22.2). The project's usual 4.57.6 loads this model wrongly without an error (`docs/TEACHER_SEARCH.md` §2).

## 8. Can it ever be fast enough on this laptop?

Estimates, not measurements. Basis: Qwen3-Reranker-0.6B ran at 2.3 (LoCoMo) and 1.1 (LIMIT) pairs per second. The 4B does about 8 times the work per token.

| seconds per question, 20 chunks | LoCoMo | LIMIT |
|---|---|---|
| 0.6B, fp32 (from measured speed) | 9 | 18 |
| 4B, fp32, if it fitted in memory | **about 70** | **about 150** |
| + the shared start of the prompt computed once | about 30 | about 110 |
| + 4-bit, if that were 4 times faster (hopeful) | about 8 | about 28 |

**No realistic version passes.** The smaller 0.6B also fails. To use the 4B, you would have to change one thing: allow a GPU, or drop the 5 s rule. I don't recommend either for this result.

**What the test could still be worth:**
- **An upper bound:** how much a much larger reranker gains on the same top 20. In 60 of 383 questions no right chunk is in the top 20, so no reranker can exceed 0.843.
- **A reason to train a small model from it.** That is a separate project. It needs training conversations that are not LoCoMo, and the small model would inherit the contamination doubt.

## 9. What each outcome would mean

| outcome | meaning | next |
|---|---|---|
| None of C1-C3 passes | no proof that 4B beats gte_mb with context | stop; work on speed or on what reaches the top 20 |
| C1 passes | the larger model ranks better, or it has seen LoCoMo; we can't tell which | step 2, as an upper bound |
| Only C2 or C3 passes | the two models make different mistakes | the same; even slower |
| Passes on LoCoMo, fails on LIMIT | good for conversations only | not one answering model for both |
| Passes everything except speed | upper bound only | you decide: GPU, training a small model, or stop |

## 10. Steps and approvals

| step | what | cost | approval |
|---|---|---|---|
| 0 | fix the rule in section 6 | – | **you** |
| 1 | C1-C3 from saved scores, in a new script | free, minutes on the laptop, no model | **you** (it counts as an experiment) |
| – | **stop here unless one passes** | | |
| 2 | Colab: fp32 check first, then LIMIT, then M3 | free T4, about 1 hour | **you**, separately |
| 3 | held-out check, one frozen candidate, once | free T4, about 1-1.5 hours | **you**, separately. I advise against it while the speed rule stands: it would use up the held-out questions for a model we can't run |

No laptop timing is planned: the fp32 model does not fit in memory, and it would use the live-scoring budget.
