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
"""
from __future__ import annotations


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
