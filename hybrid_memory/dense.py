"""Dense retriever: cosine similarity on L2-normalised embeddings.

Ranks exactly like locomo_benchmark.cosine_ranker (scores Xn @ q, q as given;
the BGE question vectors are already unit length). Ties are broken by
chunk_id; np.argsort in cosine_ranker breaks exact ties by position, which is
the same thing when the rows are in chunk_id order.
"""
from __future__ import annotations

import numpy as np


class DenseRetriever:
    def __init__(self, store, live_ids=None):
        """store: EmbeddingStore. live_ids: chunk_ids that may be returned
        (default: every row)."""
        self.store = store
        self.set_live(live_ids)

    def set_live(self, live_ids=None):
        n = len(self.store)
        self._ids = np.arange(n) if live_ids is None else np.asarray(sorted(live_ids), dtype=np.int64)
        self._Xn = None

    def scores(self, q):
        # float64, like cosine_ranker: in float32 near-ties flip order
        if self._Xn is None:
            X = np.asarray(self.store.matrix[self._ids], dtype=np.float64)
            self._Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return self._Xn @ np.asarray(q, dtype=np.float64)

    def search(self, q, top_n=100):
        s = self.scores(q)
        k = min(top_n, len(s))
        cand = np.argpartition(-s, k - 1)[:k] if k < len(s) else np.arange(len(s))
        order = np.lexsort((self._ids[cand], -s[cand]))
        return [(int(self._ids[cand[i]]), float(s[cand[i]])) for i in order]
