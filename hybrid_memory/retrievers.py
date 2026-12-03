"""Builders that turn a benchmark Setting into ranked lists of chunk_ids."""
from __future__ import annotations

import numpy as np

from .bm25 import BM25
from .dense import DenseRetriever
from .embedding_store import EmbeddingStore
from .snn_memory import FeatureSNNMemory

SNN_DEFAULTS = dict(n_pop=8192, pop_k=64, gains={"entity": 1.0, "concept": 0.3, "population": 1.0,
                                                 "word": 1.0},
                    theta=0.1, ent_norm_power=0.25, group_norm=True)

ABLATIONS = {"SNN all groups": None,
             "SNN population only": ("population",),
             "SNN population + concept": ("population", "concept"),
             "SNN entity only": ("entity",),
             "SNN entity + word": ("entity", "word")}


def bm25_for(ds, s, k1=0.9, b=0.4):
    m = BM25(k1, b)
    m.add(s.chunk_ids.tolist(), [ds.chunks[c]["text"] for c in s.chunk_ids])
    m._build()
    return m


def dense_for(ds, s):
    st = EmbeddingStore(ds.X.shape[1])
    st.put(s.chunk_ids, ds.X[s.chunk_ids])
    return DenseRetriever(st, live_ids=s.chunk_ids)


def snn_for(ds, s, seed=1, **params):
    p = {**SNN_DEFAULTS, **params}
    p["gains"] = {**SNN_DEFAULTS["gains"], **params.get("gains", {})}
    m = FeatureSNNMemory(ds.X.shape[1], seed=seed, **p)
    m.add(s.chunk_ids, [ds.chunks[c]["text"] for c in s.chunk_ids], ds.X[s.chunk_ids])
    m._compile()
    return m
