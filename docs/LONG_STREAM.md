# Does the SNN keep improving if it learns for much longer?

*24 December 2026. **Exploratory.** Status: finished, 9 runs of 5 passes. **Answer by the rule: no, longer learning did not help.** Reviewed the same night: decision confirmed, wording made more careful by the manager (`docs/REVIEW_LONG_STREAM.md`).*

## Decision rule (written before any run)

Longer learning helps if, for the gte_mb teacher (near-miss exploration, adapter cap 4) on **H_q**, fused R@20 after pass 5 is above pass 1 **and** above no learning (SNN weight x1), both with 95% intervals above 0. Differences are averaged over the 3 orders and resampled by question (5,000 times). Conversation 9 and the cap-16 condition are reported but do not count.

## Decision: longer learning does not help

gte_mb, cap 4, H_q, fused R@20 (no learning 0.7508, pass 1 0.7619, pass 5 0.7590):

| comparison | difference | 95% interval | p | interval above 0? |
|---|---|---|---|---|
| pass 5 − pass 1 | -0.0029 | [-0.0137, +0.0065] | 0.68 | **no** |
| pass 5 − no learning x1 | +0.0082 | [-0.0089, +0.0282] | 0.42 | **no** |

Both parts were needed; neither holds. This does not prove that there is no effect: the intervals still allow small gains or losses.

![Results per pass](../results/stream/long/curves.png)

## Results per pass

Means of 3 orders. ✓ = different from no learning x1: the 95% interval excludes 0 and p < .05. **A ✓ can also mark a loss.** There are many tests here and no correction for that, so single ✓ marks are weak evidence.

**H_q (new questions, known conversations)**

| metric | no learning x1 / x2 | condition | pass 1 | pass 2 | pass 3 | pass 4 | pass 5 |
|---|---|---|---|---|---|---|---|
| fused R@20 | .751 / .750 | gte_mb, cap 4 | .762 | .760 | .761 | .759 | .759 |
|  |  | oracle, cap 4 | .774 ✓ | .780 ✓ | .779 ✓ | .776 ✓ | .776 |
|  |  | gte_mb, cap 16 | .757 | .758 | .764 | .766 | .770 |
| fused R@30 | .798 / .798 | gte_mb, cap 4 | .807 | .812 | .816 | .815 | .814 |
|  |  | oracle, cap 4 | .830 ✓ | .826 ✓ | .811 | .821 | .823 |
|  |  | gte_mb, cap 16 | .804 | .813 | .808 | .818 | .822 |
| hit@1 | .523 / .523 | gte_mb, cap 4 | .526 | .532 | .532 | .532 | .530 |
|  |  | oracle, cap 4 | .528 | .535 | .537 | .539 | .539 |
|  |  | gte_mb, cap 16 | .526 | .532 | .537 | .541 | .539 |
| SNN R@10 | .596 / .596 | gte_mb, cap 4 | .680 ✓ | .682 ✓ | .679 ✓ | .668 ✓ | .668 ✓ |
|  |  | oracle, cap 4 | .659 ✓ | .609 | .580 | .548 | .532 |
|  |  | gte_mb, cap 16 | .682 ✓ | .679 ✓ | .655 | .664 ✓ | .661 ✓ |

**Conversation 9 (unseen)**

| metric | no learning x1 / x2 | condition | pass 1 | pass 2 | pass 3 | pass 4 | pass 5 |
|---|---|---|---|---|---|---|---|
| fused R@20 | .759 / .752 | gte_mb, cap 4 | .747 | .742 | .742 | .748 | .747 |
|  |  | oracle, cap 4 | .747 | .745 | .750 | .747 | .746 |
|  |  | gte_mb, cap 16 | .742 | .742 | .744 | .737 | .733 |
| fused R@30 | .825 / .812 | gte_mb, cap 4 | .819 | .813 | .814 | .814 | .819 |
|  |  | oracle, cap 4 | .815 | .814 | .817 | .809 | .816 |
|  |  | gte_mb, cap 16 | .810 | .811 | .809 | .807 | .813 |
| hit@1 | .561 / .561 | gte_mb, cap 4 | .566 | .566 | .566 | .568 | .572 |
|  |  | oracle, cap 4 | .566 | .566 | .566 | .563 | .568 |
|  |  | gte_mb, cap 16 | .566 | .570 | .561 | .559 | .553 |
| SNN R@10 | .592 / .592 | gte_mb, cap 4 | .576 | .554 | .573 | .562 | .553 |
|  |  | oracle, cap 4 | .573 | .556 | .580 | .573 | .566 |
|  |  | gte_mb, cap 16 | .575 | .524 ✓ | .501 ✓ | .489 ✓ | .483 ✓ |

**Does pass 5 differ from pass 1?**

| test | difference | 95% interval | p |
|---|---|---|---|
| H_q, gte_mb, cap 4: fused R@20, pass 5 − pass 1 | -0.003 | [-0.014, +0.006] | 0.68 |
| H_q, gte_mb, cap 4: SNN R@10, pass 5 − pass 1 | -0.012 | [-0.039, +0.015] | 0.38 |
| H_q, oracle, cap 4: fused R@20, pass 5 − pass 1 | +0.002 | [-0.017, +0.023] | 0.86 |
| H_q, oracle, cap 4: SNN R@10, pass 5 − pass 1 | -0.127 | [-0.176, -0.082] | < .001 ✓ |
| H_q, gte_mb, cap 16: fused R@20, pass 5 − pass 1 | +0.013 | [-0.008, +0.037] | 0.31 |
| H_q, gte_mb, cap 16: SNN R@10, pass 5 − pass 1 | -0.021 | [-0.052, +0.009] | 0.16 |
| conv. 9, gte_mb, cap 4: fused R@20, pass 5 − pass 1 | +0.000 | [-0.015, +0.014] | 1.00 |
| conv. 9, gte_mb, cap 4: SNN R@10, pass 5 − pass 1 | -0.023 | [-0.042, -0.004] | 0.017 ✓ |
| conv. 9, oracle, cap 4: fused R@20, pass 5 − pass 1 | -0.001 | [-0.010, +0.006] | 0.82 |
| conv. 9, oracle, cap 4: SNN R@10, pass 5 − pass 1 | -0.007 | [-0.023, +0.009] | 0.43 |
| conv. 9, gte_mb, cap 16: fused R@20, pass 5 − pass 1 | -0.010 | [-0.031, +0.011] | 0.37 |
| conv. 9, gte_mb, cap 16: SNN R@10, pass 5 − pass 1 | -0.092 | [-0.131, -0.058] | < .001 ✓ |

**In simple words**

- **gte_mb, cap 4:** flat. The SNN's own list on H_q stays better than without learning (✓ in every pass), but it does not improve after pass 1. On conversation 9 it gets worse from pass 1 to pass 5 (✓).
- **Oracle:** more passes do not help here either. Fused R@20 on H_q is above no learning in passes 1-4 (✓), but not significantly in pass 5. The SNN's own list on H_q falls clearly from pass 1 to pass 5 (✓). So right rewards alone did not make longer learning useful in this setup.
- **gte_mb, cap 16:** fused R@20 on H_q rises with each pass, but not significantly. On conversation 9 the SNN's own list gets clearly worse (✓).
- **hit@1:** no significant change against no learning, in any condition, on either set.

## Setup

- The 848-question stream is shown 5 times. Pass 1 uses the saved order, passes 2-5 new fixed shuffles. What was learned carries over.
- Conditions: gte_mb teacher with adapter cap 4, then the oracle (perfect rewards, but only on the chunks it can see), then gte_mb with cap 16; 3 question orders each, SNN seed 1, SNN weight x2. Baselines: no learning with SNN weight x1 and x2.
- Test sets: H_q (149 new questions from known conversations) and conversation 9 (155 questions, unseen). Both had been looked at before.
- **Two of the 149 are not really new:** questions 1095 and 1132 have exact copies in the stream (1127 and 1107). Without them the decision is the same: pass 5 - pass 1 +0.0005 [-0.007, +0.008]; pass 5 - no learning +0.0083 [-0.007, +0.027].
- **The rule's date:** nothing is in git. The manager's session shows this file saved at 00:21 with the same rule and "runs not started", before the first learning run.
- Exploration sees only pairs cached before this experiment. New live scores are used only for normal answering and grading.

## Pass 1 check: passed

- Two earlier checks failed. `assoc_layer.py` numbers words in the order of a Python set, which changes with Python's hash seed. The seed of the saved runs is unknown. This fits the second failure (oracle, order 3). The first failure (gte_mb, order 2) is more likely the hidden pair, which was still visible then. Neither is proven.
- `stream_long.py go` now starts only with `PYTHONHASHSEED=1`. A new gate, set after the two failures: mean fused R@20 within 0.002 of the saved runs.
- Result: the no-learning reference is identical. In all six runs, every per-question metric and reward count equals the saved run. The four gate differences are all 0.0000. Only the exploration pool sizes differ slightly, because the score cache has grown.
- **Hidden pair:** question 457 / chunk 1633 is hidden from exploration. It was cached after the saved order 2 run and would get a wrong +1. Hiding it slightly favours gte_mb.
- **Repeat check after the stop** (see live-scored pairs): the restarted gte_mb order 1 run equals its earlier passes 1-3 in every per-question metric and reward count. Pass 1 of all gte_mb cap 4 and oracle runs again equals the saved runs.

## Size of the learning updates

| | condition | pass 1 | pass 2 | pass 3 | pass 4 | pass 5 |
|---|---|---|---|---|---|---|
| mean association update | gte_mb, cap 4 | 0.123 | 0.070 | 0.054 | 0.046 | 0.041 |
|  | oracle, cap 4 | 0.173 | 0.099 | 0.078 | 0.067 | 0.060 |
|  | gte_mb, cap 16 | 0.123 | 0.068 | 0.052 | 0.044 | 0.039 |
| the same without the brake | gte_mb, cap 4 | 0.288 | 0.283 | 0.280 | 0.279 | 0.280 |
|  | oracle, cap 4 | 0.406 | 0.405 | 0.405 | 0.406 | 0.407 |
|  | gte_mb, cap 16 | 0.288 | 0.275 | 0.269 | 0.268 | 0.264 |
| brake (1 = none) | gte_mb, cap 4 | 0.426 | 0.246 | 0.194 | 0.167 | 0.148 |
|  | oracle, cap 4 | 0.425 | 0.244 | 0.193 | 0.165 | 0.146 |
|  | gte_mb, cap 16 | 0.426 | 0.246 | 0.194 | 0.165 | 0.147 |
| net change of the associations | gte_mb, cap 4 | 4.18 | 2.35 | 1.82 | 1.55 | 1.37 |
|  | oracle, cap 4 | 6.15 | 3.37 | 2.66 | 2.27 | 2.01 |
|  | gte_mb, cap 16 | 4.17 | 2.28 | 1.75 | 1.48 | 1.29 |
| total size of the associations | gte_mb, cap 4 | 4.18 | 6.09 | 7.60 | 8.91 | 10.07 |
|  | oracle, cap 4 | 6.15 | 9.32 | 11.86 | 14.03 | 15.97 |
|  | gte_mb, cap 16 | 4.17 | 5.95 | 7.34 | 8.51 | 9.53 |
| mean adapter step | gte_mb, cap 4 | 0.222 | 0.211 | 0.211 | 0.210 | 0.210 |
|  | oracle, cap 4 | 0.230 | 0.225 | 0.224 | 0.224 | 0.223 |
|  | gte_mb, cap 16 | 0.223 | 0.209 | 0.199 | 0.192 | 0.184 |
| net change of the adapter | gte_mb, cap 4 | 4.00 | 1.61 | 1.53 | 1.44 | 1.47 |
|  | oracle, cap 4 | 4.00 | 1.98 | 1.98 | 1.95 | 1.95 |
|  | gte_mb, cap 16 | 4.39 | 2.71 | 2.24 | 2.00 | 1.83 |
| adapter size | gte_mb, cap 4 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 |
|  | oracle, cap 4 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 |
|  | gte_mb, cap 16 | 4.39 | 6.14 | 7.43 | 8.46 | 9.29 |

- Without the brake, the association updates would stay about the same size (cap 16: slightly smaller). With it, a pass 5 update is about a third of a pass 1 update. The brake therefore makes later passes count less.
- The associations still keep growing. With cap 4 the adapter is at its cap after every pass, so it can turn but not grow.
- We did not test a run without the brake, so we cannot say that the brake is why longer learning does not help. The oracle's falling SNN list shows that more learning can also hurt.

## Noise from the hash order

Pass 1 of gte_mb, order 1, was repeated with hash seeds 2 and 3. All metrics on all 304 questions, and all reward counts, equal seed 1. So this one run shows no noise. This does not hold for every run: the earlier failed checks, made without a fixed seed, did differ from the saved runs. Later passes were not tested.

## Live-scored pairs

- The shared count started at 121 and ended at **1,915**. This experiment used **1,794** pairs.
- Per run (orders 1 / 2 / 3): gte_mb cap 4: 308 / 215 / 120. Oracle: 20 / 17 / 17. gte_mb cap 16: 511 / 313 / 273. A pair is paid for once, so later runs need fewer. Order 2 of cap 4 includes 7 pairs from the first failed check.
- The original cap was 170 pairs. The first run stopped there, in pass 4.
- The project owner approved a higher total for this experiment only, on 24 December 2026: first 1,200, after pass 2 of the first run needed 63 pairs; then 3,500, because 1,200 might not have been enough. The second approval came after three passes of that run had been seen. The owner applied the change to the code by hand.
- This changed only the scoring budget, not the decision rule or the conditions. The general limit is still 300, so live scoring for any other job is now refused.

## Limits

- Exploratory: the test sets had been looked at before.
- **Few questions decide:** fused R@20 changed on only 8 of 149 questions from pass 1 to 5, and on 11 against no learning. "No gain shown", not "no effect".
- 21-24% of the gte_mb teacher's +1 are wrong in every pass. Exploration nearly stops: 21 extra +1 in pass 1, about 5 in pass 5.
- 3 question orders and one SNN seed. The intervals resample questions only, not orders or seeds.
- Five passes repeat the same 848 questions. This says nothing about a longer stream of new questions.
- The settings were tuned for one pass, not for five.

Sources in `results/stream/long/`: `summary.json`, `report.log` (all tests), `b__`, `d__` and `b16__o1-o3.json`, `ref.json`, `ref_x2.json`, `check.json`, `run_resume.log`, `run_first_stop.log`, `b__o1_first_stop.json`, `noise_hash2__b__o1.json`, `noise_hash3__b__o1.json`. Code: `hybrid_memory/stream_long.py`.
