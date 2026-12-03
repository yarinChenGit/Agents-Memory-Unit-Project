"""Cross-encoder reranking.

BenchReranker : locomo_benchmark.Reranker (disk cache keyed by (question
                index, chunk_id)) with a configurable max_length. LoCoMo uses
                the existing cache file unchanged (max_length 256, as before);
                LIMIT uses max_length 512 and its own cache file
                (rerank_cache_<model>_len512.npz in the LIMIT work folder).
TextReranker  : for the MemoryUnit at run time: scores (question text,
                chunk text) pairs, with an in-memory cache.
"""
from __future__ import annotations

import os
import re

import numpy as np

from locomo_benchmark import DEFAULT_RERANKER, Reranker


class BenchReranker(Reranker):
    def __init__(self, work, chunks, qs, model_name=DEFAULT_RERANKER, max_length=256, score_fn=None):
        super().__init__(work, chunks, qs, model_name, score_fn)
        self.max_length = max_length
        if max_length != 256:                      # separate cache, then load it
            slug = re.sub(r"[^A-Za-z0-9]+", "-", model_name).strip("-")
            self.path = f"{work}/rerank_cache_{slug}_len{max_length}.npz"
            self.scores = {}
            if os.path.exists(self.path):
                z = np.load(self.path)
                if int(z["n_chunks"]) == len(chunks) and int(z["n_questions"]) == len(qs):
                    self.scores = {(int(a), int(b)): float(s) for a, b, s in zip(z["q"], z["c"], z["s"])}
                    print(f"reranker cache: {len(self.scores):,} scores loaded from {self.path}")

    def _score(self, pairs):
        if self._score_fn is not None:
            return self._score_fn(pairs)
        if self._model is None:
            from sentence_transformers import CrossEncoder
            print(f"loading reranker {self.model_name} (max_length {self.max_length}) ...", flush=True)
            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
        return self._model.predict(pairs, batch_size=64, show_progress_bar=False)

    # Saving rewrites the whole cache file. The learning loop asks for a few
    # pairs at a time, so save only every `save_every` new pairs (and on
    # flush()), and retry the rename if another program (OneDrive sync) holds
    # the file for a moment.
    save_every = 2048

    def _save(self):
        import time as _t
        for attempt in range(10):
            try:
                return super()._save()
            except PermissionError:
                _t.sleep(1 + attempt)
        return super()._save()

    def ensure(self, keys, block=2048):
        todo = sorted(set(keys) - self.scores.keys())
        if not todo:
            return
        if len(todo) >= block:                      # big job: the parent's progress + save per block
            return super().ensure(todo, block)
        pairs = [(self.qs[q]["question"], self.chunks[c]["text"]) for q, c in todo]
        for key, s in zip(todo, np.asarray(self._score(pairs), dtype=float).ravel()):
            self.scores[key] = float(s)
        self.n_scored += len(todo)
        self._unsaved = getattr(self, "_unsaved", 0) + len(todo)
        if self._unsaved >= self.save_every:
            self.flush()

    def flush(self):
        if getattr(self, "_unsaved", 0):
            self._save()
            self._unsaved = 0

    def score_of(self, q, chunk_ids):
        return {int(c): self.scores[(q, int(c))] for c in chunk_ids}


class TextReranker:
    def __init__(self, model_name=DEFAULT_RERANKER, max_length=512, score_fn=None):
        self.model_name, self.max_length, self._fn, self._model = model_name, max_length, score_fn, None
        self._cache = {}

    def score(self, question: str, items: list) -> dict:
        """items: [(chunk_id, text)] -> {chunk_id: score}"""
        todo = [(c, t) for c, t in items if (question, c) not in self._cache]
        if todo:
            pairs = [(question, t) for _, t in todo]
            if self._fn is not None:
                s = self._fn(pairs)
            else:
                if self._model is None:
                    from sentence_transformers import CrossEncoder
                    self._model = CrossEncoder(self.model_name, max_length=self.max_length)
                s = self._model.predict(pairs, batch_size=64, show_progress_bar=False)
            for (c, _), v in zip(todo, np.asarray(s, dtype=float).ravel()):
                self._cache[(question, c)] = float(v)
        return {c: self._cache[(question, c)] for c, _ in items}
