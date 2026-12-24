# Search for a stronger teacher than gte_mb

*Written 23 December 2026, before any candidate scored a pair. Status: Stage 1 finished on a free Colab T4 with two models (section 4b). Neither passed, so there is no Stage 2 (section 6).*

LoCoMo tuning questions only (conversations 0-2, 383 questions, pooled memory). The teacher reads the chunk text alone (A0).

## 1. Decision rule (fixed before scoring)

Sets, halves, reward rule, calibration (F0.5) and cross-fitting are those of Phase A (`context_teacher.py`, `context_boot.py`). Each half of the questions is judged with the thresholds chosen on the other half.

A model must meet **all four** conditions:

| | condition | gte_mb now |
|---|---|---|
| 1 | finds at least 18 of the 69 right chunks at ranks 21-100 | 6 |
| 2 | 95% interval of its gain over gte_mb in found share is above 0 (5,000 resamples by question, thresholds recalibrated in each) | - |
| 3 | at least 50% of its +1 on explored chunks are correct | 6 of 11 |
| 4 | +1 precision on the ordinary shortlist at least 0.659 | 0.689 |

**Stage 1** (all four models; ordinary shortlist, plus all explored chunks of the 51 questions with a hidden right chunk) reports, against gte_mb:
- a. right chunks found, of 69, and the median rank of the right chunk;
- b. +1 precision on the ordinary shortlist;
- c. hit@1 after reranking the merged top 20, with a 95% interval and sign-flip p. Reported, not a condition.

**Who goes to Stage 2:**
- Conditions 1, 2 and 4 are already final after Stage 1, because the other 332 questions have no right chunk among their explored chunks.
- Precision on explored chunks can only fall in Stage 2, because every +1 added there is wrong. A model below 50% in Stage 1 has already failed.
- So the best model is the one that finds the most among those meeting all four in Stage 1 (tie: higher ordinary precision). **If none does, there is no Stage 2.**
- MemReranker does not go forward on its own (section 2). If it comes first, the user decides, and the best other model that passes is named.

**Stage 2** scores the remaining explored chunks for that one model and applies the four conditions again. All met = accepted as teacher candidate. Otherwise gte_mb stays.

The reporting half and the failure types are reported as counts and decide nothing. Choosing the best of four models on the same questions favours the winner a little, so an accepted model still needs a held-out check.

## 2. Models

| key | model | revision | licence | precision on the A10 | check against the card |
|---|---|---|---|---|---|
| mem4b | IAAR-Shanghai/MemReranker-4B | 22890bb | Apache-2.0 | fp32 | 2.969, 1.328, -3.141 |
| qwen4b | Qwen/Qwen3-Reranker-4B | 22e6836 | Apache-2.0 | fp32 | 6.4375, -14.375 |
| qwen8b | Qwen/Qwen3-Reranker-8B | 77d193c | Apache-2.0 | bf16 | 5.0625, -14.25 |
| gemma12b | google/gemma-4-12B-it (judge) | 43c9d01 | Apache-2.0 | int8 | no yes/no example on the card |

**Prompts.** The three rerankers share one format: the Qwen3 yes/no template with the default web-search instruction. Our token ids equal each repository's own chat template (40 of 40 pairs). The score is logit(yes) - logit(no). A card difference above 0.5 stops the run.

**Judge prompt** (the card's chat template, thinking off), fixed now and not to be tuned:

> Below is a question about a long conversation between two people, and one chunk (one message) of that conversation.
> Question: ... Chunk: ... Does this chunk help answer the question? Answer with only Yes or No.

The score is the log-odds of Yes/yes against No/no. The run stops if a simple example gets the wrong sign, or if yes and no together get less than 0.9 of the probability (median of 200 pairs).

**Why Gemma 4 12B.** It is not a Qwen model, so its mistakes may differ from those of the three rerankers, which all come from Qwen3. It is recent, openly licensed, needs no access request, and has plain attention that is simple to batch. This is a judgement, not a measured result. Qwen3.5-9B would fit in bf16 but adds a fourth Qwen model. The 27B-31B models fit only in 4-bit, or barely.

**Exceptions to the project's fp32-only rule.** The 8B (about 30 GiB in fp32) and the judge (22.3 GiB in bf16) do not fit in 24 GB at full precision. The pilot measures how far bf16 moves the scores of the two 4B models. An accepted model must later be used in the precision tested here.

### Was MemReranker trained on LoCoMo? Not stated: treat as unverified
- The paper (arXiv 2605.06132) lists its training data as Rank-DistiLLM, about 1M general pairs and about 50K synthetic multi-turn dialogue pairs, built from "memory-oriented conversational data" whose source is not named.
- LoCoMo is its main benchmark. Neither the paper nor the card says that LoCoMo was used for training, or that it was kept out.
- The training files in the repository name no dataset.
- **So there is no evidence that it was trained on LoCoMo, and no way to rule it out.** Its LoCoMo results carry this flag everywhere.
- LoCoMo is public, so the other models may have seen it too. That cannot be checked either.

### A trap that was avoided
MemReranker's configuration is written for transformers 5. The project's pinned 4.57.6 loads it without an error but reads the position setting `rope_theta` as 10,000 instead of 1,000,000, so its scores would be wrong. This bundle uses transformers 5.22.2 for all four models and stops if the value is not 1,000,000. The gte_mb baseline uses its existing cached scores.

## 3. Size, time and cost

| | pairs per model | tokens (rerankers / judge) |
|---|---|---|
| Stage 1 | 19,548 (ordinary 11,847 + explored 7,701) | 2.32M / 2.09M |
| Stage 2 | 54,684 | 6.43M / 5.77M |

One A10 costs $1.29 per hour plus tax (lambda.ai/pricing, 23 December 2026), billed per minute until the instance is terminated.

**Rough guess, not measured:** setup, download (about 53 GB) and pilot 30-60 min; Stage 1 1.5-2.5 hours for all four; Stage 2 0.7-3.5 hours depending on the model. That is about $3-5 for Stage 1 and $1-5 for Stage 2. The pilot replaces these numbers.

No laptop scoring is needed, so the live budget is untouched (121 of 300 used).

## 4. Running it on Lambda

Replace `IP` with the instance address and `KEY.pem` with your key file. **[PC]** = PowerShell in the project root, **[GPU]** = the instance.

**1. Launch.** In the Lambda console: 1x A10, default Lambda Stack image, your SSH key. Billing starts now.

**2. Upload and set up**
```
[PC]  scp -i KEY.pem lambda_teacher/lambda_teacher.tar.gz ubuntu@IP:~
[PC]  ssh -i KEY.pem ubuntu@IP
[GPU] tar xzf lambda_teacher.tar.gz && bash lambda_teacher/setup.sh
```
It must end with `SETUP OK` and show an A10 with about 22 GiB. The first step checks the file hashes.

**3. Pilot** (inside tmux, so a dropped connection does not stop it)
```
[GPU] tmux new -s t
[GPU] source ~/venv/bin/activate && cd ~/lambda_teacher
[GPU] python lambda_teacher.py pilot ~/out 2>&1 | tee -a ~/pilot.log
```
It downloads the models, compares each with its card, and prints time and cost for both stages. **Stop here and send me the PILOT SUMMARY.** The instance keeps costing money while you wait. If the answer will take long, do steps 5 and 6; the setup and download must then be repeated.

**4. Stage 1**
```
[GPU] python lambda_teacher.py run ~/out --stage 1 2>&1 | tee -a ~/run.log
```
Leave tmux with Ctrl-b then d; return with `tmux attach -t t`. After an interruption, run the same command again: finished parts are kept. It ends with `ALL DONE`.

**5. Download and check**
```
[PC]  scp -i KEY.pem -r ubuntu@IP:~/out lambda_teacher/
[PC]  scp -i KEY.pem ubuntu@IP:~/*.log lambda_teacher/out/
[PC]  python -m hybrid_memory.teacher_search merge lambda_teacher/out
```
`merge` compares the text, pair, model and precision records of every file with the export. It must print one line per model with "hashes match".

**6. TERMINATE THE INSTANCE.** Lambda console, Instances, select it, Terminate. Check that it has left the list. Closing the terminal does not stop the billing. Everything on it is deleted, so do step 5 first.

**7. Tables** (laptop, about 2 minutes): `python -m hybrid_memory.teacher_search stage1`. Then stop.

**Stage 2, only after approval:** steps 1, 2 and tmux again, then
```
[GPU] python lambda_teacher.py run ~/out --stage 2 --models KEY 2>&1 | tee -a ~/run.log
```
then steps 5 and 6, and `python -m hybrid_memory.teacher_search stage2 KEY`. Here `KEY` is the model key, for example `qwen8b`.

## 4b. Colab run (decided 23 December 2026, before scoring)

Stage 1 runs on a free Colab T4 with **MemReranker-4B and Qwen3-Reranker-4B**. The decision rule, pairs, texts and prompts are those above.

- **Exception to the fp32-only rule: both models are scored in fp16.** In fp32 they need about 15 GiB for the weights alone, which does not fit on a T4. The last layer is still computed in fp32. How far fp16 moves these scores from fp32 is **not measured**. This replaces the fp32 entries for these two models in section 2, for this run.
- **On hold: Qwen3-Reranker-8B and the Gemma 4 12B judge.** They are not tested, so this run says nothing about them. The Lambda bundle is kept unchanged for them.
- MemReranker-4B is finished completely before Qwen3-Reranker-4B starts.
- The run stops if a model differs from its card's scores by more than 0.5.
  - **Measured in this run (fp16):** qwen4b gave 6.321 / −14.415 against its card's 6.4375 / −14.375. The largest difference is 0.117, inside the 0.5 limit, so the run continued. The cause was not tested; fp16 is one possible reason.
- transformers 5.22.2 and the revisions of section 2. Models stay on Colab's local disk; only scores go to a new Drive folder, `colab_teacher_fp16`.
- **If neither model passes, Stage 2 is skipped.** If one passes, the next step to propose is a 4-bit test on the laptop as a background teacher. It is not started without approval. MemReranker stays flagged as unverified (section 2).

Files: `hybrid_memory/colab_teacher.py` (runner), `hybrid_memory/teacher_search_colab.py` (export, merge, tables), `colab_teacher/` (bundle). Results: `results/teacher_search/colab_fp16/`.

## 5. Checks done before scoring

No candidate model has been downloaded or run; only tokenizers and configurations.
- **Analysis:** on Phase A's gte_mb and A1 scores it gives Phase A's numbers exactly (6 and 8 of 69, gain interval -0.082 to +0.086). With made-up scores, a good teacher passes, a random one fails, and MemReranker in first place is held back.
- **Runner** (small random models, on the CPU): scores match the cards' own padded code within 4e-7; an interrupted run resumed and scored only the missing part; changed texts were refused.
- **Not testable here:** the GPU, real weights, int8 loading and the memory needed. The pilot covers these.

## 6. Results

**Stage 1, MemReranker-4B (mem4b) and Qwen3-Reranker-4B (qwen4b), Colab, fp16. Neither passes, so there is no Stage 2 and gte_mb stays the teacher.**

| condition | gte_mb | mem4b | qwen4b |
|---|---|---|---|
| 1. right chunks found, of 69 (at least 18) | 6 | 6, fail | 4, fail |
| 2. gain in found share, 95% interval above 0 | - | 0.000 [-0.093, +0.087], fail | -0.029 [-0.119, +0.054], fail |
| 3. correct +1 on explored chunks (at least 50%) | 6 of 11 | 6 of 13, fail | 4 of 13, fail |
| 4. +1 precision on the ordinary shortlist (at least 0.659) | 0.689 | 0.752, pass | 0.709, pass |

Reported, not conditions:

| | gte_mb | mem4b | qwen4b |
|---|---|---|---|
| median rank of the right chunk | 17 | 10 | 17 |
| hit@1 after reranking the merged top 20 | 0.556 | 0.637 | 0.587 |
| gain over gte_mb | - | +0.081 [+0.044, +0.117], p < .001 | +0.031 [-0.010, +0.070], p .16 |

- MemReranker's hit@1 gain concerns answering, not teaching, and it is still flagged as unverified (section 2).
- Qwen3-Reranker-8B and the Gemma 4 12B judge were not tested.

Source: `results/teacher_search/colab_fp16/stage1.json`.

## Files

`hybrid_memory/lambda_teacher.py` (GPU runner), `hybrid_memory/teacher_search.py` (export, merge, tables), `lambda_teacher/` (bundle). Results: `results/teacher_search/colab_fp16/`.
