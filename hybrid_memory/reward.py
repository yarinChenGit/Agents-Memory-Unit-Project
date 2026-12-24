"""Reward for R-STDP from the reranker's verdict on one question.

  r = +1  chunks in the reranker's top `top_pos` (3) whose score > threshold
  r = -1  chunks the SNN fired in its own top `snn_top` (10) that the reranker
          ranks outside its top `bottom` (20) and scores below threshold
  r =  0  otherwise
The threshold is on the cross-encoder logit (default 0). The SNN's top 10 are
scored by the reranker too, so that a chunk the SNN fired but the fused
shortlist dropped can still be judged.

The real system never uses gold labels. oracle_rewards() is the clearly
labelled upper bound for the experiments: +1 for gold chunks, -1 for the
SNN's fired non-gold chunks.

With the gte_mb reranker the rule is teacher_rewards(): the final teacher of
docs/RERANKER_CHOICE.md, same rule and numbers as rr_teacher_final.py. It reads
gte_mb's raw score of the chunk's own text (A0) and z, that score z-scored over
the judged set:
  r = +1  z > T_POS and raw score > FLOOR
  r = -1  chunks in the SNN's top 10 with z < T_NEG, at most NEG_CAP per
          question, lowest z first; never a chunk that got +1
"""
from __future__ import annotations

import numpy as np

# from results/reranker_choice/teacher_final.json, calibrated on tuning questions
T_POS = 2.8843380991527265
FLOOR = 1.8989637292058845
T_NEG = 1.2527281990420807
NEG_CAP = 3


def reranker_rewards(scores: dict, snn_fired: list, top_pos=3, bottom=20, threshold=0.0,
                     snn_top=10) -> dict:
    """scores: {chunk_id: reranker score} for the shortlist and the SNN's top
    snn_top. snn_fired: [chunk_id] in firing order."""
    ranked = sorted(scores, key=lambda c: (-scores[c], c))
    pos = {c: i for i, c in enumerate(ranked)}
    out = {}
    for c in ranked[:top_pos]:
        if scores[c] > threshold:
            out[c] = 1
    for c in snn_fired[:snn_top]:
        if c in out or c not in scores:
            continue
        if pos[c] >= bottom and scores[c] < threshold:
            out[c] = -1
    return out


def teacher_rewards(scores: dict, snn_fired: list, t_pos=T_POS, floor=FLOOR, t_neg=T_NEG,
                    cap=NEG_CAP, snn_top=10) -> dict:
    """scores: {chunk_id: raw A0 score} of the judged set, in judged order
    (equal z: the earlier one first). snn_fired: [chunk_id] in firing order."""
    ids, raw = list(scores), np.array(list(scores.values()), dtype=float)
    if not ids:
        return {}
    z = (raw - raw.mean()) / (raw.std() + 1e-9)
    snn = np.isin(ids, snn_fired[:snn_top])
    pos = (z > t_pos) & (raw > floor)
    cand = np.flatnonzero(snn & (z < t_neg) & ~pos)
    neg = cand[np.argsort(z[cand], kind="stable")][:cap]
    return {**{ids[j]: 1 for j in np.flatnonzero(pos)}, **{ids[j]: -1 for j in neg}}


def oracle_rewards(gold: set, snn_fired: list, snn_top=10) -> dict:
    out = {c: 1 for c in gold}
    for c in snn_fired[:snn_top]:
        if c not in gold:
            out[c] = -1
    return out


def reward_errors(rewards: dict, gold: set):
    """(wrong +1: rewarded a non-evidence chunk, wrong -1: punished an evidence chunk,
    total +1, total -1)"""
    pos = [c for c, r in rewards.items() if r > 0]
    neg = [c for c, r in rewards.items() if r < 0]
    return (sum(c not in gold for c in pos), sum(c in gold for c in neg), len(pos), len(neg))
