# Held-out check of context reranking on LoCoMo

*Rule written 24 December 2026, before the bonus test was scored and before any A3 score of a report question existed. Condition 3 was changed later the same day, still before any held-out scoring, and condition 4 was made clearer (both in section 2). **Prepared, NOT run.** It runs once, only after separate approval.*

## 1. Question

Does the final winner rank better than today's reranking on questions never used to choose it?

| | shortlist | score |
|---|---|---|
| **A0** (today) | merged top 20 of BM25 + dense + SNN | gte_mb on the chunk alone |
| **W** (final winner) | the same, or with the neighbour bonus if the bonus test keeps it | mean of the z-scores of A0 and A3 over the 20 chunks |

A3 = `[session date] [Before] previous turn (60 words) | chunk`. Equal weights. Nothing is tuned here.

- **Questions:** the 1,152 LoCoMo report questions (conversations 3-9).
- **Two settings:** one memory per conversation, and pooled (5,882 chunks). The winner was chosen on pooled memory only, so per conversation is also a test of transfer.
- **SNN seeds 1, 2, 3**, averaged per question, as in the benchmark tables.
- **Measures:** hit@1, recall@5, recall@10.
- If the bonus is kept, its strength in each setting is the one of 0.1, 0.2, 0.4 with the best recall@20 on the tuning questions of that setting (tie: smaller), fixed before the run.

## 2. Decision rule (fixed now)

Each setting is decided on its own. W replaces A0 in a setting only if **all four** hold:

| | condition |
|---|---|
| 1 | hit@1: 95% interval of W - A0 above 0 (5,000 resamples by question) |
| 2 | hit@1: sign-flip p < .05 after Holm correction over the two settings |
| 3 | recall@5 and recall@10 may not be more than 0.01 below A0 (point estimates: gain of at least -0.01, for both) |
| 4 | at most 5 s per question on the laptop **on average**, measured **before** the held-out run |

- **Both settings pass:** W is the new reranking for LoCoMo-type memories.
- **One passes:** W is adopted for that setting only.
- **None passes:** A0 stays and the idea is closed.
- If condition 4 fails in the timing test, the held-out questions are not used at all.

**Change to condition 3 (24 December 2026, approved by the user, before any held-out scoring).**
- Old: "recall@5 and recall@10 not lower than A0 (point estimates)".
- New: "recall@5 and recall@10 may not be more than 0.01 below A0" (point estimates; exactly 0.01 below still passes).
- Reason: on the tuning questions recall@10 is nearly tied, .784 for A0 and .786 for A0+A3. With the old wording a tiny random drop could decide the check.
- Checked before the change: `colab_heldout/out/` was empty, `results/heldout/` did not exist, and no saved context score belonged to a report question.
- Nothing else in the rule changed. The hashes were frozen again after the change.

**Condition 4 made clearer (24 December 2026, decided by the user, before the timing and before any held-out scoring).**
- Old: "at most 5 s per question on the laptop". It did not say if this means the average or the slowest question.
- New: the limit applies to the **average** time per question.
- Reason: it matches how gte_mb was chosen. Its times in `docs/RERANKER_CHOICE.md` section 4 come from average pairs per second.
- The slowest question and the number of questions over 5 s are reported for information only. They decide nothing.
- Checked before the change: `results/context_rerank/speed.json` and `results/heldout/` did not exist, and `colab_heldout/out/` was empty.
- No other rule changed. The hashes were frozen again after the change.

**Reported, decides nothing:** intervals and p for recall@5 and recall@10; questions fixed and broken; each conversation; an interval that resamples whole conversations (only 7, so rough).

## 3. One use only

- No format, weight, depth, seed, bonus strength or rule changes after a result is seen. No other candidate is tried on these questions for this idea.
- The export stores hashes of this file, the code, the lists and the pairs. The analysis stops if any of them changed.
- A technical stop (disconnect, crash) may be resumed on the same pairs. A failed score check stops the run and is reported; no result is looked at.
- These questions have been used before to report A0 and older systems, so A0's own numbers are known. No context score exists for them.
- The result covers LoCoMo only, not LIMIT.

## 4. The winner, pairs and time (24 December, after the bonus test, before any held-out score)

- **W = A0+A3 without the bonus.** The bonus failed conditions 1 and 2 of its rule (`docs/PLAN_CONTEXT_RERANK.md` section 8). A0 and W therefore rerank the same 20 chunks.
- **Pairs to score: 33,712**, all A3, mean 99 tokens, max 215, nothing cut. Per conversation needs 27,821 and pooled 26,083; 20,192 are shared. All A0 scores are cached.
- **Colab time (T4), estimate:** 5-7 minutes of scoring, about 15 minutes with setup and download. Basis: 80 pairs/s measured on W1, whose texts are longer (145 tokens). There is no pilot on held-out pairs; the run starts with a 500-pair check on tuning questions.
- **The lists are the benchmark's own:** with the cached A0 scores they give the saved top 10 for all 9,210 rows of `results/gte_mb/locomo_perq.csv`.

## 5. Run (only after approval, and after the timing test passes)

Upload `colab_heldout/colab_heldout.zip` to a T4 session.
```
!pip install -q transformers==4.57.6 huggingface-hub==0.36.2 tokenizers==0.22.2
!cd /content && unzip -oq colab_heldout.zip && python colab_heldout/colab_pairs.py run /content/out_heldout
```
It ends with `ALL DONE` and prints no result. After an interruption in the same session, run it again. Copy `scores.npz` and `report.json` into `colab_heldout/out/`, then once: `python -m hybrid_memory.heldout_check decide`. It refuses to run if a frozen file changed or a result already exists.
