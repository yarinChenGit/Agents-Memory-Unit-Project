"""Cross-encoder reranking.

BenchReranker : locomo_benchmark.Reranker (disk cache keyed by (question
                index, chunk_id)) with a configurable max_length. LoCoMo uses
                the existing cache file unchanged (max_length 256, as before);
                LIMIT uses max_length 512 and its own cache file
                (rerank_cache_<model>_len512.npz in the LIMIT work folder).
TextReranker  : MiniLM for the MemoryUnit at run time: scores (question text,
                chunk text) pairs, with an in-memory cache.
ContextReranker : the MemoryUnit's default: gte_mb on the chunk's text and on
                the chunk with its date and previous turn (A0+A3).
"""
from __future__ import annotations

import os
import re

import numpy as np

from locomo_benchmark import DEFAULT_RERANKER, Reranker

from .context_text import PREV_WORDS, cut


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


class ContextReranker:
    """gte_mb reads every chunk of the shortlist twice, as in the held-out check
    (docs/PLAN_HELDOUT.md; the frozen code is context_text.py and bonus_test.ranked):

      A0  the chunk's text
      A3  [date] [Before] previous turn, first 60 words | the chunk's text

    Final score = mean of the z-scores of A0 and A3 over the shortlist. A
    missing date or previous turn is left out. A chunk with neither has A3 = A0
    and is scored once; if that holds for the whole shortlist, the final score
    is gte_mb's raw A0 score. Nothing is cached."""

    max_length = 512                               # tokens, reranker_zoo.MODELS["gte_mb"]

    def __init__(self, score_fn=None, count_fn=None):
        """For tests, instead of the model: score_fn(pairs) -> raw scores,
        count_fn(question, text) -> tokens of the pair (without it: no length check)."""
        self._fn, self._count, self._scorer = score_fn, count_fn, None

    def _model(self):
        if self._scorer is None:
            from .reranker_zoo import Scorer       # torch is loaded here, at the first question
            self._scorer = Scorer("gte_mb", dtype="float32", backend="torch", batch_size=16)
        return self._scorer

    def _score(self, pairs):
        return np.asarray((self._fn or self._model().score)(pairs), dtype=float).ravel()

    def _fits(self, question, text):
        if self._count is None and self._fn is not None:
            return True
        n = self._count(question, text) if self._count else len(self._model().tok(question, text)["input_ids"])
        return n <= self.max_length

    def _a3(self, question, text, date, prev):
        """The model cuts a pair at 512 tokens, from the end of the chunk. If the
        context would cause that, shorten the previous turn (10 words at a time),
        then leave the date out too."""
        for n in range(PREV_WORDS, -1, -10) if prev else (0,):
            before = cut(prev, n) if n else ""
            a3 = (f"[{date}] " if date else "") + (f"[Before] {before} | " if before else "") + text
            if a3 == text or self._fits(question, a3):
                return a3
        return text

    def raw(self, question: str, items: list) -> dict:
        """items: [(chunk_id, text)] -> {chunk_id: raw A0 score}"""
        return dict(zip([c for c, _ in items], self._score([(question, t) for _, t in items]).tolist()))

    def score(self, question: str, items: list):
        """items: [(chunk_id, text, date or None, previous turn or None)]
        -> ({chunk_id: final score}, {chunk_id: raw A0 score})"""
        ids, a0 = [x[0] for x in items], [x[1] for x in items]
        a3 = [self._a3(question, *x[1:]) for x in items]
        new = [j for j in range(len(ids)) if a3[j] != a0[j]]
        s = self._score([(question, t) for t in a0 + [a3[j] for j in new]])
        x = s[:len(ids)]
        raw = dict(zip(ids, x.tolist()))
        if not new:
            return dict(raw), raw
        y = x.copy()
        y[new] = s[len(ids):]
        z = np.mean([(v - v.mean()) / (v.std() + 1e-9) for v in (x, y)], axis=0)
        return dict(zip(ids, z.tolist())), raw
