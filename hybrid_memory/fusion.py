"""Reciprocal rank fusion.

    score(c) = sum_r  w_r / (k + rank_r(c)),   ranks start at 1, k = 60

Each retriever contributes its top n_each. With equal weights and the same
lists it returns exactly what locomo_benchmark.rrf returns (same tie order:
first appearance across the lists, in the order the lists are given).
"""
from __future__ import annotations


def rrf(rankings, k=60, weights=None, n_each=None, top=None):
    """rankings: list of ranked lists of chunk ids (or of (id, score) pairs).
    Returns [(chunk_id, fused_score)] best first."""
    weights = weights or [1.0] * len(rankings)
    score = {}
    for r, w in zip(rankings, weights):
        if w == 0:
            continue
        items = r[:n_each] if n_each else r
        for pos, item in enumerate(items):
            cid = item[0] if isinstance(item, tuple) else item
            score[cid] = score.get(cid, 0.0) + w / (k + pos + 1)
    out = sorted(score.items(), key=lambda kv: kv[1], reverse=True)   # stable: ties keep first appearance
    return out[:top] if top else out
