"""
Adaptive SNN weight in the RRF fusion (docs/PLAN_STREAM_LEARNING.md section 5).

  h_snn(t)   = 1 if a chunk with reward +1 is in the SNN's top 10, else 0
  h_dense(t) = the same for dense's top 10
  c(t)       = EMA (alpha) of h_snn - h_dense
  w_snn(t)   = clip(w0 * exp(kappa_w * c(t)), w_min, w_max)
Uses only the reward (the teacher in the real system), never gold labels
except in oracle runs, where the reward is gold.
"""
from __future__ import annotations

import math


class AdaptiveWeight:
    def __init__(self, w0=0.5, alpha=0.02, kappa_w=5.0, w_min=0.25, w_max=2.0):
        self.w0, self.alpha, self.kappa_w, self.w_min, self.w_max = w0, alpha, kappa_w, w_min, w_max
        self.c = 0.0

    def weight(self):
        return min(self.w_max, max(self.w_min, self.w0 * math.exp(self.kappa_w * self.c)))

    def update(self, rewards, snn_list, dense_list):
        plus = {c for c, r in rewards.items() if r > 0}
        if not plus:
            return
        h_s = float(bool(plus & set(snn_list[:10])))
        h_d = float(bool(plus & set(dense_list[:10])))
        self.c += self.alpha * ((h_s - h_d) - self.c)
