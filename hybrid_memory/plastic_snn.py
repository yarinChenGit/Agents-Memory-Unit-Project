"""
PlasticSNN: wraps a FeatureSNNMemory (a learning.fresh_copy, so the shared
original is never touched) and adds the stream-learning mechanisms without
changing the base class:
  (b) word -> address R-STDP    the base's own feedback() (word gain / eta set by the caller)
  (c) FeatureAssociation         I = I_base + g_A * I_assoc
  (d) QueryCodeAdapter           the question's population code is the adapted one
The readout is the base's: spike_times() and the same tie rules as
FeatureSNNMemory.retrieve(). With nothing learned (M = 0, A = 0) the lists are
identical to the base's (tests/test_plastic.py).
"""
from __future__ import annotations

import numpy as np


class PlasticSNN:
    def __init__(self, snn, assoc=None, adapter=None, word_learning=False):
        self.snn, self.assoc, self.adapter, self.word_learning = snn, assoc, adapter, word_learning
        self.last = None                     # (act, x_q) of the last retrieve, for the update

    def encode(self, text, embedding):
        act = self.snn.encode_query(text, embedding)
        if self.adapter is not None and "population" in act:
            act["population"] = self.adapter.code(embedding)
        return act

    def retrieve(self, text, embedding, top_k=50):
        snn = self.snn
        act = self.encode(text, embedding)
        I = snn.input_current(act)
        x = None
        if self.assoc is not None:
            x = self.assoc.pre(text, act)
            if self.assoc.n_updates:
                Ia = self.assoc.current(x)
                Ia[~snn.live] = 0.0
                I = I + self.assoc.g_a * Ia
        self.last = (act, x)
        t = snn.spike_times(I)
        fin = np.flatnonzero(np.isfinite(t))
        if len(fin) == 0:
            return []
        k = min(top_k, len(fin))
        if len(fin) > k:
            tk = np.partition(t[fin], k - 1)[k - 1]
            fin = fin[t[fin] <= tk]
        order = fin[np.lexsort((fin, t[fin]))][:k]
        return [(int(c), float(t[c])) for c in order]

    def feedback(self, text, embedding, fired, rewards):
        """apply every enabled mechanism; call right after retrieve() for the same question"""
        act, x = self.last
        n = 0
        if self.word_learning:
            n += self.snn.feedback(text, fired, rewards)
        if self.assoc is not None:
            n += self.assoc.update(x, rewards)
        if self.adapter is not None:
            win = act["population"][0] if "population" in act else None
            n += self.adapter.update(embedding, rewards, winners=win)
        return n
