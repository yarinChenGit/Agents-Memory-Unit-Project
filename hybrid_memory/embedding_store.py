"""
Dense embedding store: row i = embedding of chunk_id i.

On disk: <name>.f32 (float32, row-major, memory-mapped) + <name>.json header
{"dim": D, "rows": M}. Deleted chunks keep their row. Normalised copies are
made on demand for cosine search.
"""
from __future__ import annotations

import json
import os

import numpy as np


class EmbeddingStore:
    def __init__(self, dim):
        self.dim = int(dim)
        self._E = np.zeros((0, self.dim), dtype=np.float32)
        self._norm = None

    # -------------------------------------------------------------- build
    def put(self, chunk_ids, embeddings):
        """Store embeddings at the rows given by chunk_ids (grows as needed;
        rows of ids never written stay zero)."""
        ids = np.asarray(chunk_ids, dtype=np.int64)
        E = np.asarray(embeddings, dtype=np.float32).reshape(len(ids), self.dim)
        need = int(ids.max()) + 1 if len(ids) else 0
        if need > len(self._E):
            grown = np.zeros((need, self.dim), dtype=np.float32)
            grown[:len(self._E)] = self._E
            self._E = grown
        self._E[ids] = E
        self._norm = None

    @classmethod
    def from_work(cls, work, n_chunks=None):
        """Load chunk embeddings from a work folder's emb.f32 (chunks first,
        then questions). Returns (store, question_embeddings)."""
        chunks = json.load(open(f"{work}/chunks.json", encoding="utf-8"))
        qs = json.load(open(f"{work}/questions.json", encoding="utf-8"))
        raw = np.fromfile(f"{work}/emb.f32", dtype=np.float32)
        n = len(chunks) + len(qs)
        if raw.size % n:
            raise ValueError(f"{work}/emb.f32 does not match chunks.json + questions.json")
        E = raw.reshape(n, -1)
        st = cls(E.shape[1])
        st.put(np.arange(len(chunks)), E[:len(chunks)])
        return st, E[len(chunks):].copy()

    # --------------------------------------------------------------- read
    def __len__(self):
        return len(self._E)

    def get(self, chunk_ids) -> np.ndarray:
        return self._E[np.asarray(chunk_ids, dtype=np.int64)]

    @property
    def matrix(self) -> np.ndarray:
        return self._E

    def normalised(self) -> np.ndarray:
        if self._norm is None:
            n = np.linalg.norm(self._E, axis=1, keepdims=True)
            self._norm = self._E / np.maximum(n, 1e-12)
        return self._norm

    # ---------------------------------------------------------- save/load
    def save(self, folder, name="embeddings"):
        os.makedirs(folder, exist_ok=True)
        self._E.astype(np.float32).tofile(os.path.join(folder, name + ".f32"))
        json.dump({"dim": self.dim, "rows": len(self._E)},
                  open(os.path.join(folder, name + ".json"), "w"))

    @classmethod
    def load(cls, folder, name="embeddings", mmap=True):
        h = json.load(open(os.path.join(folder, name + ".json")))
        st = cls(h["dim"])
        path = os.path.join(folder, name + ".f32")
        if mmap and h["rows"]:
            st._E = np.memmap(path, dtype=np.float32, mode="r", shape=(h["rows"], h["dim"]))
        else:
            st._E = np.fromfile(path, dtype=np.float32).reshape(h["rows"], h["dim"])
        return st
