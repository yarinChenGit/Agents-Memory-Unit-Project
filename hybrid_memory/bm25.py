"""
Okapi BM25 on a SciPy sparse term-document matrix.

    idf(t)     = ln(1 + (N - df + 0.5) / (df + 0.5))
    score(q,d) = sum_{t in q} idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

Defaults k1 = 0.9, b = 0.4 (Pyserini / Anserini). A query term that occurs
twice counts twice (as in Lucene and rank_bm25). |d| counts the tokens kept
after stop-word removal. Documents are addressed by chunk_id; idf and the
weight matrix are recomputed lazily after add().
"""
from __future__ import annotations

import re

import numpy as np
from scipy import sparse

try:                                       # scikit-learn's 318-word English list
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _SK_STOP
    STOP_WORDS = frozenset(_SK_STOP)
except Exception:                          # pragma: no cover
    STOP_WORDS = frozenset("a an and are as at be by for from has he in is it its of on that the "
                           "to was were will with who what which".split())

# lowercase alphanumerics; an apostrophe is kept only between two word characters
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


def light_stem(w: str) -> str:
    """A very light English suffix stripper (plural / -ing / -ed)."""
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and not w.endswith("ss"):
            return w[: len(w) - len(suf)] + rep
    return w


def tokenize(text: str, stop=True, stem=False):
    toks = _TOKEN.findall(text.lower())
    if stop:
        toks = [t for t in toks if t not in STOP_WORDS]
    if stem:
        toks = [light_stem(t) for t in toks]
    return toks


class BM25:
    def __init__(self, k1=0.9, b=0.4, stop=True, stem=False):
        self.k1, self.b, self.stop, self.stem = k1, b, stop, stem
        self.vocab: dict[str, int] = {}
        self.ids: list[int] = []                  # chunk_id of each column
        self._rows, self._cols, self._vals = [], [], []
        self._len: list[int] = []
        self._W = None                            # terms x docs BM25 weights (CSR)
        self._mask = None                         # True = document may be returned

    def tok(self, text):
        return tokenize(text, self.stop, self.stem)

    def add(self, chunk_ids, texts):
        for cid, text in zip(chunk_ids, texts):
            col = len(self.ids)
            self.ids.append(int(cid))
            toks = self.tok(text)
            self._len.append(len(toks))
            counts = {}
            for t in toks:
                f = self.vocab.setdefault(t, len(self.vocab))
                counts[f] = counts.get(f, 0) + 1
            self._rows += counts.keys()
            self._cols += [col] * len(counts)
            self._vals += counts.values()
        self._W = None

    def remove(self, chunk_ids):
        """Silence documents (they keep their statistics, like Lucene's
        deletions before a merge, but are never returned)."""
        self._build()
        drop = set(int(c) for c in chunk_ids)
        self._mask &= ~np.array([c in drop for c in self.ids])

    def _build(self):
        if self._W is not None:
            return
        N = len(self.ids)
        tf = sparse.csr_matrix((np.asarray(self._vals, float), (self._rows, self._cols)),
                               shape=(len(self.vocab), N))
        df = np.bincount(np.asarray(self._rows, dtype=np.int64), minlength=len(self.vocab))
        self.idf = np.log(1.0 + (N - df + 0.5) / (df + 0.5))
        dl = np.asarray(self._len, float)
        self.avgdl = dl.mean() if N else 1.0
        norm = self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)        # per document
        tf = tf.tocoo()
        w = self.idf[tf.row] * tf.data * (self.k1 + 1.0) / (tf.data + norm[tf.col])
        self._W = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)
        if self._mask is None or len(self._mask) != N:
            old = self._mask
            self._mask = np.ones(N, bool)
            if old is not None:
                self._mask[:len(old)] = old

    def scores(self, text) -> np.ndarray:
        """BM25 score of every stored document (column order = self.ids)."""
        self._build()
        q = {}
        for t in self.tok(text):
            f = self.vocab.get(t)
            if f is not None:
                q[f] = q.get(f, 0) + 1
        s = np.zeros(len(self.ids))
        if q:
            rows = np.fromiter(q.keys(), int)
            s = np.asarray(self._W[rows].T @ np.fromiter(q.values(), float)).ravel()
        return s

    def search(self, text, top_n=100):
        """[(chunk_id, score)] best first; documents with score 0 are not
        returned; ties broken by chunk_id."""
        s = self.scores(text)
        s = np.where(self._mask, s, 0.0)
        cand = np.flatnonzero(s > 0)
        if len(cand) > top_n:
            cand = cand[np.argpartition(-s[cand], top_n - 1)[:top_n]]
        ids = np.asarray(self.ids)[cand]
        order = np.lexsort((ids, -s[cand]))
        return [(int(ids[i]), float(s[cand][i])) for i in order]

    # ---------------------------------------------------------- persistence
    def state(self):
        return {"k1": self.k1, "b": self.b, "stop": self.stop, "stem": self.stem,
                "vocab": self.vocab, "ids": self.ids, "rows": self._rows, "cols": self._cols,
                "vals": self._vals, "len": self._len,
                "mask": None if self._mask is None else self._mask.tolist()}

    @classmethod
    def from_state(cls, st):
        m = cls(st["k1"], st["b"], st["stop"], st["stem"])
        m.vocab, m.ids = dict(st["vocab"]), list(st["ids"])
        m._rows, m._cols, m._vals, m._len = list(st["rows"]), list(st["cols"]), list(st["vals"]), list(st["len"])
        m._mask = None if st["mask"] is None else np.asarray(st["mask"], bool)
        return m
