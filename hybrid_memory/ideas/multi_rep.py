"""
Several neurons for one chunk: today's full-text neuron plus one for every filled field.
Rules: docs/ideas/PRE_1.md, sections 4 (IDEA = MultiRepSNN) and 5 (PLAIN = MultiRepPlain).

Both get the same thing: fields = {name: (chunk numbers, embeddings)}, and both return, for a question,
{"full": x, name: x ...}, every field divided by its own best value. The gains are applied afterwards:

    IDEA   a neuron fires at today's spike time if gain * x is above theta; a chunk fires with its earliest neuron
    PLAIN  score of a chunk = its best gain * x, kept if above theta (the same 0.3)
Both stop after 50 chunks. Equal: smaller chunk number first.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import sparse

from ..snn_memory import FeatureSNNMemory

FIELDS = ("who", "event", "cause", "result", "time")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
DATE = re.compile(rf"\b(?:{'|'.join(MONTHS)})\b|\b(?:19|20)\d\d\b")
GATE = ((r"\bwhy\b", ("cause", "result")), (r"\bwhen\b|\bhow\s+long\b", ("time",)), (r"\bwho(?:m|se)?\b", ("who",)))
GS, N_LIST = (0.5, 0.75, 1.0), 50


def has_date(question):
    return DATE.search(question) is not None


def gains(question, g, gate=False, fields=FIELDS):
    """{field: gain}; "time" takes part only if the question holds a date"""
    G = {f: g for f in fields if f != "time" or has_date(question)}
    if gate:
        G.update({f: 1.0 for cue, up in GATE if re.search(cue, question, re.I) for f in up if f in G})
    return G


def by_best(x):
    m = x.max() if x.size else 0.0
    return x / m if m > 0 else np.zeros_like(x)


class MultiRepSNN:
    def __init__(self, m, fields):
        """m: today's SNN of this memory (its projection, mean, number of active units and threshold are used)"""
        self.m, self.W, self.ids = m, {}, {f: np.asarray(i, np.int64) for f, (i, _) in fields.items()}
        for f, (ids, E) in fields.items():
            if not len(ids):
                self.W[f] = sparse.csr_matrix((m.n_pop, 0))
                continue
            idx, val = m.population_code(E)                                 # wired exactly as FeatureSNNMemory.add does
            keep = val.ravel() > 0
            self.W[f] = sparse.csr_matrix(((val.ravel()[keep] / m.pop_k).astype(np.float32).astype(float),
                                           (idx.ravel()[keep], np.repeat(np.arange(len(ids)), m.pop_k)[keep])), shape=(m.n_pop, len(ids)))

    def currents(self, text, embedding):
        act = self.m.encode_query(text, embedding)
        idx, rates = act["population"]
        return {"full": by_best(self.m.input_current(act)), **{f: by_best(np.asarray(W[idx].T @ rates).ravel()) for f, W in self.W.items()}}

    def retrieve(self, text, embedding, G, top_k=N_LIST):
        return fire(self.currents(text, embedding), self.ids, G, self.m.theta, self.m.tau, top_k)


def fire(x, ids, G, theta, tau, top_k=N_LIST):
    """[(chunk, spike time)] in firing order. x["full"] has one place for every chunk number."""
    lif = FeatureSNNMemory.__new__(FeatureSNNMemory)                        # only today's spike-time formula
    lif.theta, lif.tau = theta, tau
    on = [f for f in G if f in ids and G[f] > 0]
    t = lif.spike_times(np.concatenate([x["full"], *(G[f] * x[f] for f in on)]))
    n = len(x["full"])
    first, at = t[:n].copy(), n
    for f in on:                                                            # the chunk's other neurons are silenced
        first[ids[f]] = np.minimum(first[ids[f]], t[at:at + len(ids[f])])
        at += len(ids[f])
    c = np.flatnonzero(np.isfinite(first))
    return [(int(i), float(first[i])) for i in c[np.lexsort((c, first[c]))][:top_k]]


class MultiRepPlain:
    def __init__(self, chunk_ids, X, fields):
        """X: embeddings of the full chunks; their mean is subtracted everywhere, as in the SNN"""
        self.mean, self.n = np.asarray(X, float).mean(0), int(max(chunk_ids)) + 1
        self.ids = {"full": np.asarray(chunk_ids, np.int64), **{f: np.asarray(i, np.int64) for f, (i, _) in fields.items()}}
        self.E = {"full": self.centred(X), **{f: self.centred(E) for f, (_, E) in fields.items()}}

    def centred(self, E):
        E = np.asarray(E, float).reshape(-1, len(self.mean)) - self.mean
        return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)

    def cosines(self, embedding):
        q = self.centred(embedding)[0]
        return {f: E @ q for f, E in self.E.items()}

    def currents(self, text, embedding):
        x = {f: by_best(np.maximum(c, 0)) for f, c in self.cosines(embedding).items()}
        full = np.zeros(self.n)
        full[self.ids["full"]] = x["full"]
        return {**x, "full": full}


def rank_plain(x, ids, G, cut, top_k=N_LIST):
    """[(chunk, score)], best first"""
    s = x["full"].copy()
    for f in G:
        if f in ids:
            s[ids[f]] = np.maximum(s[ids[f]], G[f] * x[f])
    s = by_best(s)
    c = np.flatnonzero(s > cut)
    return [(int(i), float(s[i])) for i in c[np.lexsort((c, -s[c]))][:top_k]]
