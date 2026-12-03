"""
Feature-neuron SNN memory for hybrid retrieval (NumPy + SciPy sparse).

The memory stores no text. It holds one ADDRESS neuron per chunk and
synapses from sparse, high-dimensional FEATURE neurons to those address
neurons. A question activates feature neurons; every address neuron
integrates its synaptic input; the address neurons that fire first are the
chunks returned, in firing order. The chunk IDs index a lookup table held
outside the memory (file path, byte range, text).

Feature neuron groups
  entity      one neuron per named thing: capitalised phrases ("River
              Otters", "Caroline"), their single words, and numbers. Weighted
              by inverse document frequency, like the rare words that make
              BM25 work.
  concept     one neuron per semantic prototype of the embedding space.
              Prototypes are found by k-means on the first batch and then
              adapted online by competitive learning; a chunk connects to its
              nearest few prototypes.
  population  a population code of the dense embedding: a sparse random
              projection into many neurons followed by k-winners-take-all, so
              each chunk is a small set of active neurons out of thousands.
              This expands the d-dimensional embedding into a much larger,
              non-linear code.
  word        every content word of a question. These synapses start at zero
              and are created only by learning (see feedback), so the memory
              can learn associations that no fixed feature provides, such as
              "eat" -> the turn about a sushi restaurant.

Spiking readout
  An address neuron is a leaky integrate-and-fire neuron with time constant
  tau and threshold theta, driven by a constant input current I (its summed
  synaptic input). It first fires at t = tau * ln(I / (I - theta)) when
  I > theta, and never otherwise. Earlier spike = larger input, so the firing
  order ranks the chunks. Global inhibition stops the readout after top_k
  spikes. simulate_lif() checks this against a time-stepped simulation.

Learning: reward-modulated STDP
  After a question, the pipeline's reranker judges the merged shortlist.
  feedback() turns that verdict into a reward per chunk and updates the
  plastic synapses from the question's feature neurons (pre) to the address
  neurons that fired (post):
        dw = eta * reward * pre_activity * post_trace
  The post trace is exp(-t_spike / tau_stdp): early, strongly driven spikes
  get more credit. A chunk the reranker chose but the memory did not fire
  gets a weak teacher spike, so the memory can learn chunks it missed.
  Nothing is re-encoded: only synapses change.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np
from scipy import sparse

# ------------------------------------------------------------------ text
STOP = set("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just let like likes liked me
more most my myself no nor not now of off on once only or other our ours
ourselves out over own same she should so some such than that the their theirs
them themselves then there these they this those through to too under until up
very was we were what when where which while who whom why will with would you
your yours yourself yourselves yes yeah oh ok okay really also got get gets
going go went one two much many lot lots well thing things something anything
""".split())
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'&\-]*|[^\sA-Za-z0-9]")


def content_words(text):
    """Lower-case content words (no stop words, no punctuation)."""
    return [t.lower() for t in TOKEN.findall(text)
            if t[0].isalnum() and t.lower() not in STOP and len(t) > 1]


def entities(text):
    """Capitalised phrases, their single words, and numbers.
    'Who likes the Chicago Cubs?' -> {'chicago cubs': 1.0, 'chicago': .5, 'cubs': .5}"""
    out = {}
    run = []

    def flush():
        while run and run[0].lower() in STOP:      # drop leading 'The', 'Who' ...
            run.pop(0)
        if run:
            phrase = " ".join(w.lower() for w in run)
            out[phrase] = max(out.get(phrase, 0.0), 1.0)
            if len(run) > 1:
                for w in run:
                    if w.lower() not in STOP:
                        out.setdefault(w.lower(), 0.5)
        run.clear()

    for tok in TOKEN.findall(text):
        if tok[0].isupper() or tok[0].isdigit():
            run.append(tok)
        else:
            flush()
    flush()
    return out


# ------------------------------------------------------------ the memory
class FeatureSNNMemory:
    """Associative memory: feature neurons -> address neurons -> chunk IDs.

    Parameters
    ----------
    dim          : dense embedding dimension D
    n_pop        : population-code neurons (default 8192)
    pop_k        : active population neurons per item (default 64)
    pop_fan_in   : embedding dimensions each population neuron samples (16)
    n_concepts   : concept neurons (default: about M/25, between 16 and 512)
    concept_k    : concepts a chunk / question connects to (default 3)
    gains        : input gain per feature group
    tau, theta   : LIF time constant and threshold of the address neurons
    eta, tau_stdp, w_max, teacher : learning settings (see feedback)
    """

    GROUPS = ("entity", "concept", "population", "word")

    def __init__(self, dim, n_pop=8192, pop_k=64, pop_fan_in=16, n_concepts=None,
                 concept_k=3, gains=None, tau=1.0, theta=1e-3, eta=0.5, tau_stdp=1.0,
                 w_max=2.0, teacher=0.5, seed=0):
        self.D = dim
        self.n_pop, self.pop_k, self.pop_fan_in = n_pop, pop_k, pop_fan_in
        self.n_concepts, self.concept_k = n_concepts, concept_k
        self.gains = {"entity": 1.0, "concept": 0.3, "population": 1.0, "word": 1.0,
                      **(gains or {})}
        self.tau, self.theta = tau, theta
        self.eta, self.tau_stdp, self.w_max, self.teacher = eta, tau_stdp, w_max, teacher
        self.rng = np.random.default_rng(seed)

        # population code: each neuron sums pop_fan_in random embedding
        # dimensions with random signs (a sparse random projection)
        rows = np.repeat(np.arange(n_pop), pop_fan_in)
        cols = self.rng.integers(0, dim, size=n_pop * pop_fan_in)
        vals = self.rng.choice([-1.0, 1.0], size=n_pop * pop_fan_in)
        self._proj = sparse.csr_matrix((vals, (rows, cols)), shape=(n_pop, dim))

        self.ids = []                      # chunk ID of each address neuron
        self._mean = None                  # embedding centre, fixed by first batch
        self.concepts = None               # C x D prototypes
        self._concept_counts = None
        self.entity_index = {}             # entity string -> neuron index
        self.entity_df = []                # how many chunks contain each entity
        self.word_index = {}               # word -> neuron index (learning only)
        # synapses as coordinate lists, compiled to CSR on demand
        self._syn = {"entity": ([], [], []), "concept": ([], [], []), "population": ([], [], [])}
        self._ent_norm = []                # length normalisation per chunk
        self._plastic = defaultdict(float)  # (word neuron, chunk) -> weight
        self._W = {}                       # compiled CSR matrices (features x chunks)
        self._dirty = True

    # ------------------------------------------------------- encoding
    def _norm(self, E):
        E = np.atleast_2d(np.asarray(E, dtype=float))
        if self._mean is not None:
            E = E - self._mean
        return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)

    def population_code(self, E):
        """Embeddings (n x D) -> indices and strengths of the pop_k winners."""
        H = np.asarray((self._proj @ self._norm(E).T).T)            # n x n_pop
        idx = np.argpartition(-H, self.pop_k - 1, axis=1)[:, :self.pop_k]
        val = np.take_along_axis(H, idx, axis=1)
        val = np.maximum(val, 0) / np.maximum(val.max(axis=1, keepdims=True), 1e-12)
        return idx, val

    def _fit_concepts(self, En, iters=8):
        C = self.n_concepts or int(np.clip(len(En) // 25, 16, 512))
        C = min(C, len(En))
        cent = En[self.rng.choice(len(En), C, replace=False)].copy()
        for _ in range(iters):                                       # spherical k-means
            a = np.argmax(En @ cent.T, axis=1)
            for c in range(C):
                m = En[a == c]
                if len(m):
                    cent[c] = m.mean(0)
            cent /= np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-12)
        self.concepts = cent
        self._concept_counts = np.bincount(np.argmax(En @ cent.T, axis=1), minlength=C) + 1.0

    def concept_code(self, En, adapt=False):
        """Nearest concept_k prototypes and their similarities. With adapt,
        the winning prototype moves toward the item (online competitive
        learning), so new material shapes the concepts without re-encoding."""
        S = En @ self.concepts.T
        k = min(self.concept_k, S.shape[1])
        idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
        val = np.maximum(np.take_along_axis(S, idx, axis=1), 0)
        if adapt:
            for e, w in zip(En, np.argmax(S, axis=1)):
                self._concept_counts[w] += 1
                c = self.concepts[w] + (e - self.concepts[w]) / self._concept_counts[w]
                self.concepts[w] = c / max(np.linalg.norm(c), 1e-12)
        return idx, val

    # --------------------------------------------------------- storing
    def add(self, ids, texts, embeddings):
        """Store chunks: one new address neuron per chunk, wired to its
        feature neurons. Existing synapses are never recomputed."""
        E = np.atleast_2d(np.asarray(embeddings, dtype=float))
        first = self._mean is None
        if first:
            self._mean = E.mean(0)
        En = self._norm(E)
        if self.concepts is None:
            self._fit_concepts(En)
        start = len(self.ids)
        self.ids.extend(ids)
        cols = np.arange(start, start + len(E))

        # population code
        pidx, pval = self.population_code(E)
        r, c, v = self._syn["population"]
        r.extend(pidx.ravel().tolist()); c.extend(np.repeat(cols, self.pop_k).tolist())
        v.extend((pval.ravel() / self.pop_k).tolist())
        # concepts
        cidx, cval = self.concept_code(En, adapt=not first)
        r, c, v = self._syn["concept"]
        r.extend(cidx.ravel().tolist()); c.extend(np.repeat(cols, cidx.shape[1]).tolist())
        v.extend(cval.ravel().tolist())
        # entities
        r, c, v = self._syn["entity"]
        for col, text in zip(cols, texts):
            ents = entities(text)
            for e, w in ents.items():
                f = self.entity_index.get(e)
                if f is None:
                    f = self.entity_index[e] = len(self.entity_df)
                    self.entity_df.append(0)
                self.entity_df[f] += 1
                r.append(f); c.append(int(col)); v.append(w)
            self._ent_norm.append(1.0 / math.sqrt(max(len(ents), 1)) ** 0.5)
        self._dirty = True

    def _compile(self):
        M = len(self.ids)
        shapes = {"entity": len(self.entity_df), "concept": len(self.concepts),
                  "population": self.n_pop}
        for g, (r, c, v) in self._syn.items():
            W = sparse.csr_matrix((v, (r, c)), shape=(shapes[g], M))
            W.sum_duplicates()
            self._W[g] = W
        df = np.asarray(self.entity_df, dtype=float)
        self._idf = np.log(1 + (M - df + 0.5) / (df + 0.5))           # BM25-style idf
        self._ent_scale = np.asarray(self._ent_norm)
        self._compile_plastic()
        self._dirty = False

    def _compile_plastic(self):
        M = len(self.ids)
        if self._plastic:
            keys = np.array(list(self._plastic.keys()))
            vals = np.array(list(self._plastic.values()))
            self._W["word"] = sparse.csr_matrix((vals, (keys[:, 0], keys[:, 1])),
                                                shape=(max(len(self.word_index), 1), M))
        else:
            self._W["word"] = sparse.csr_matrix((max(len(self.word_index), 1), M))
        self._plastic_dirty = False

    # ------------------------------------------------------- retrieval
    def encode_query(self, text, embedding):
        """Feature-neuron activity for a question, per group: (indices, rates)."""
        if self._dirty:
            self._compile()
        act = {}
        ents = entities(text)
        idx = [self.entity_index[e] for e in ents if e in self.entity_index]
        if idx:
            rates = np.array([ents[e] for e in ents if e in self.entity_index]) * self._idf[idx]
            act["entity"] = (np.array(idx), rates / max(rates.sum(), 1e-12))
        if embedding is not None:
            pidx, pval = self.population_code(embedding)
            act["population"] = (pidx[0], pval[0] / max(pval[0].sum(), 1e-12))
            cidx, cval = self.concept_code(self._norm(embedding))
            act["concept"] = (cidx[0], cval[0])
        widx = sorted({self.word_index[w] for w in content_words(text) if w in self.word_index})
        if widx:
            act["word"] = (np.array(widx), np.full(len(widx), 1.0 / len(widx)))
        return act

    def input_current(self, act, groups=None):
        """Summed synaptic input to every address neuron."""
        if self._dirty:
            self._compile()
        elif getattr(self, "_plastic_dirty", False):
            self._compile_plastic()
        I = np.zeros(len(self.ids))
        for g, (idx, rates) in act.items():
            if groups is not None and g not in groups:
                continue
            contrib = np.asarray(self._W[g][idx].T @ rates).ravel()
            if g == "entity":
                contrib = contrib * self._ent_scale
            I += self.gains[g] * contrib
        return I

    def spike_times(self, I):
        """First-spike time of each LIF address neuron with constant input I."""
        t = np.full(I.shape, np.inf)
        on = I > self.theta
        t[on] = self.tau * np.log(I[on] / (I[on] - self.theta))
        return t

    def retrieve(self, text, embedding=None, top_k=10, groups=None):
        """Return [(chunk_id, spike_time), ...] in firing order. Global
        inhibition stops the readout after top_k spikes."""
        act = self.encode_query(text, embedding)
        t = self.spike_times(self.input_current(act, groups))
        k = min(top_k, int(np.isfinite(t).sum()))
        if k == 0:
            return []
        first = np.argpartition(t, k - 1)[:k]
        first = first[np.argsort(t[first], kind="stable")]
        return [(self.ids[i], float(t[i])) for i in first]

    def simulate_lif(self, text, embedding=None, top_k=10, dt=1e-3, t_max=20.0):
        """Time-stepped check of the readout: Euler integration of
        dV/dt = (-V + I) / tau, spike and stop at threshold, and a global
        inhibitory neuron that ends the readout after top_k spikes."""
        I = self.input_current(self.encode_query(text, embedding))
        V = np.zeros_like(I)
        fired = np.zeros(I.shape, bool)
        order = []
        for step in range(int(t_max / dt)):
            V += dt * (-V + I) / self.tau
            new = np.flatnonzero((V >= self.theta) & ~fired)
            if len(new):
                new = new[np.argsort(-V[new])]
                fired[new] = True
                order += [(self.ids[i], (step + 1) * dt) for i in new]
                if len(order) >= top_k:
                    return order[:top_k]
        return order

    # -------------------------------------------------------- learning
    def feedback(self, text, embedding, fired, rewards):
        """Reward-modulated STDP on the plastic word -> address synapses.

        fired   : [(chunk_id, spike_time)] from retrieve() for this question
        rewards : {chunk_id: reward in [-1, 1]} from the reranker's verdict
        A rewarded chunk that did not fire gets a teacher spike of strength
        `teacher`. Returns the number of synapses changed.
        """
        words = sorted(set(content_words(text)))
        if not words or not rewards:
            return 0
        pre = []
        for w in words:
            f = self.word_index.get(w)
            if f is None:
                f = self.word_index[w] = len(self.word_index)
            pre.append(f)
        pre_rate = 1.0 / len(pre)
        col = {cid: i for i, cid in enumerate(self.ids)}
        post = {cid: math.exp(-t / self.tau_stdp) for cid, t in fired}
        changed = 0
        for cid, r in rewards.items():
            trace = post.get(cid, self.teacher if r > 0 else 0.0)
            if trace == 0 or r == 0 or cid not in col:
                continue
            c = col[cid]
            for f in pre:
                w = self._plastic[(f, c)] + self.eta * r * pre_rate * trace
                self._plastic[(f, c)] = float(np.clip(w, -self.w_max, self.w_max))
                changed += 1
        self._plastic_dirty = True
        return changed

    def reset_learning(self):
        self._plastic.clear()
        self.word_index.clear()
        self._plastic_dirty = True
