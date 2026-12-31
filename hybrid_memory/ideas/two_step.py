"""
Two-step recall: the first chunks that are found send their names, topics and words back as extra input.
Rules: docs/ideas/PRE_4b.md, sections 2 (features), 4 (IDEA) and 5 (PLAIN). No right chunk is used here.

    f = Features(m, chunk_ids, texts, "B")            what the chunks of one memory hold; m = today's SNN
    cols, strength = f.feedback(seeds, f.asked(...))  the 10 strongest features of the seeds
    x = f.extra(cols, strength, seeds)                extra current of every chunk, largest value 1
    second_wave(I, t, seeds, lam * x, theta, tau)     IDEA: new spike times
    plain_list(p, lam * x, seeds, cut, 50)            PLAIN: the same extra score on a cosine search

Chunks are counted from 0 inside a memory, in the order of their numbers, so "smaller chunk number" = earlier.

How the rules were read where they leave room (written before any result):
 - A seed "fired" if its first-step input is above the threshold, also when today's readout (50 chunks) stopped
   before it. The second wave then starts after the readout and changes nothing.
 - A name in the question and the same word in a chunk that is no name there are two different features.
 - PLAIN: "0.3 of the best" is 0.3 of the best new score. If too few other chunks pass the cut to fill the places
   before a seed, the seed moves up. A seed that was not in PLAIN's first-step list has no place and stays out.
"""
from __future__ import annotations

import numpy as np

from ..limit_fair import cosines, ranked
from ..snn_memory import TOKEN, content_words, entities

KINDS = ("names", "topics", "words")
SEED_WEIGHTS, STRONGEST, ONE_IN = (1, 1 / 2, 1 / 3), 10, 20                    # one chunk in 20 = 5%


def n_topics(version, n_chunks):
    """prototypes of the SNN: None = today's number"""
    return {"A": None, "B": max(16, n_chunks // 5)}[version]


# ------------------------------------------------------------------ names
def small_words(texts):
    """every word that starts with a small letter somewhere in the stored chunks"""
    return {t.lower() for x in texts for t in TOKEN.findall(x) if t[0].islower()}


def speakers(texts):
    return {x.split(":", 1)[0].lower() for x in texts}


def is_dropped(name, small, people):
    """name as entities() returns it: small letters, words separated by one space"""
    parts = name.split(" ")
    if len(parts) > 1:
        parts = [p for p in parts if p not in people]
    return bool(parts) and all(p in small for p in parts)


# ------------------------------------------------------------------ features
class Features:
    """W[chunk, feature]; the columns are the names, then the topics, then the words, each by its number"""

    def __init__(self, m, chunk_ids, texts, version):
        self.m, ids = m, np.asarray(chunk_ids, np.int64)
        assert (np.diff(ids) > 0).all() and len(ids) == len(texts)
        self.clean = (small_words(texts), speakers(texts)) if version == "B" else None
        name = [n for n in m.entity_index if self.clean is None or not is_dropped(n, *self.clean)]     # in the order of their numbers
        assert [m.entity_index[n] for n in name] == sorted(m.entity_index[n] for n in name)
        W = [m._W["entity"][[m.entity_index[n] for n in name]][:, ids].toarray().T, m._W["concept"][:, ids].toarray().T]
        word = {}
        if version == "B":
            of = [self.words(x) for x in texts]
            for x in of:
                for y in x:
                    word.setdefault(y, len(word))
            W.append(np.zeros((len(ids), len(word))))
            for i, x in enumerate(of):
                W[2][i, [word[y] for y in x]] = 1.0
        self.W = np.ascontiguousarray(np.hstack(W))
        self.label = [*(("names", n) for n in name), *(("topics", i) for i in range(W[1].shape[1])), *(("words", y) for y in word)]
        self.kind = np.array([KINDS.index(k) for k, _ in self.label])
        self.col = {x: i for i, x in enumerate(self.label)}
        self.M, self.n = len(ids), (self.W > 0).sum(0)
        self.rare = self.n * ONE_IN <= self.M
        self.idf = np.log(1 + (self.M - self.n + 0.5) / (self.n + 0.5))

    def names(self, text):
        return {n: w for n, w in entities(text).items() if self.clean is None or not is_dropped(n, *self.clean)}

    def words(self, text):
        """content words that are not a name in the same text, in the order of the text"""
        name = self.names(text)
        return [y for y in dict.fromkeys(content_words(text)) if y not in name]

    def asked(self, text, embedding):
        """which features the question has"""
        topics = self.m.concept_code(self.m._norm(embedding))[0][0].tolist()
        have = [*(("names", n) for n in self.names(text)), *(("topics", i) for i in topics), *(("words", y) for y in self.words(text))]
        out = np.zeros(len(self.label), bool)
        out[[self.col[x] for x in have if x in self.col]] = True
        return out

    def feedback(self, seeds, asked, kinds=KINDS):
        """(columns, strengths) of the strongest features of the seeds, strongest first"""
        s = np.zeros(len(self.label))
        for c, w in zip(seeds, SEED_WEIGHTS):
            s += w * self.W[c]
        s *= self.idf
        s[asked | ~self.rare | ~np.isin(self.kind, [KINDS.index(k) for k in kinds])] = 0
        c = np.flatnonzero(s > 0)
        c = c[np.lexsort((c, -s[c]))][:STRONGEST]
        return c, s[c]

    def raw_extra(self, cols, strength):
        """before the seeds are taken out and the largest value is set to 1"""
        x = np.zeros(self.M)
        for c, s in zip(cols, strength):                                        # one by one: equal chunks get equal sums
            x += s * self.W[:, c]
        return x

    def extra(self, cols, strength, seeds):
        x = self.raw_extra(cols, strength)
        x[list(seeds)] = 0
        return x / x.max() if x.max() > 0 else x


# ------------------------------------------------------------------ IDEA
def second_wave(I, t, seeds, add, theta, tau):
    """Spike times after the second wave. I: the question's current (largest value 1), t: its spike times (silent:
    inf), add: lambda x extra current, one row per variant or a single one. From the start of the wave on, a neuron
    that has not fired moves from V(start) = I (1 - e^(-start/tau)) towards I + add."""
    start = wave_start(t, seeds)
    J, V = I + add, I * (1 - np.exp(-start / tau))
    new = (t > start) & (add > 0) & (J > theta)
    out = np.broadcast_to(t, J.shape).copy()
    at = lambda x: np.broadcast_to(x, J.shape)[new]
    out[new] = np.maximum(start + tau * np.log((J[new] - at(V)) / (J[new] - theta)), np.nextafter(start, np.inf))
    return out


def wave_start(t, seeds):
    fired = t[list(seeds)]
    fired = fired[np.isfinite(fired)]
    return fired.max() if len(fired) else t.min()


def firing_order(t, top_k):
    """chunks in firing order, at most top_k; equal times: smaller number"""
    o = np.argsort(t, kind="stable")[:top_k]
    return o[np.isfinite(t[o])]


def simulate(I, seeds, add, theta, tau, dt, t_max):
    """The same step by step (Euler), for the test: two runs, because only the first shows which seeds fire."""
    def spikes(wave_from):
        V, t = np.zeros(len(I)), np.full(len(I), np.inf)
        for k in range(int(round(t_max / dt))):
            V += dt * (-V + I + (add if k * dt >= wave_from else 0)) / tau
            t[(V >= theta) & ~np.isfinite(t)] = (k + 1) * dt
        return t
    return spikes(wave_start(spikes(np.inf), seeds))


# ------------------------------------------------------------------ PLAIN
def plain_scores(X, Q):
    """questions x chunks: cosine after centring, negative = 0, divided by the best"""
    p = np.maximum(cosines(X, Q)[0], 0)
    return p / p.max(1, keepdims=True)


def plain_list(p, add, seeds, cut, top_k):
    first = ranked(p, cut, top_k)
    fixed = {first.index(c): c for c in seeds if c in first}
    others = [c for c in ranked(p + add, cut, len(p)) if c not in set(seeds)]
    out = []
    while len(out) < top_k and (others or fixed):
        if len(out) in fixed:
            out.append(fixed.pop(len(out)))
        elif others:
            out.append(others.pop(0))
        else:
            out.append(fixed.pop(min(fixed)))
    return out
