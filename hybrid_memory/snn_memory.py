"""
Feature-neuron SNN memory (from the draft snn_memory.py in the project root,
fixed and moved into the package; the root draft is left unchanged).

The memory stores no text. It holds one ADDRESS neuron per chunk, indexed by
chunk_id, and synapses from sparse, high-dimensional FEATURE neurons onto
those address neurons. A question activates feature neurons; every address
neuron integrates its synaptic input; the address neurons that fire first are
the chunks returned, in firing order.

Feature groups
  entity      one neuron per named thing: runs of capitalised words, numbers
              and dates ("River Otters", "Caroline", "7 May 2023"); a
              multi-word phrase has weight 1.0, its single words 0.5. Query
              rates are idf-weighted.
  concept     prototypes from spherical k-means on the chunk embeddings
              (C = M/25 clipped to 16..512); each chunk connects to its 3
              nearest prototypes with weight = cosine similarity.
  population  centred embedding -> fixed sparse random projection (n_pop =
              8192 neurons, fan-in 16, +-1) -> keep the 64 most active (k-WTA)
              -> scale to [0, 1]. Chunk synapse weight = activation / 64.
  word        one neuron per content word seen in questions. Synapses start at
              zero; only R-STDP (feedback) creates and changes them.

Dynamics and readout (one normalisation, used by retrieve AND simulate_lif)
  I_c        = sum_g gain_g * sum_f W_g[f, c] * r_f          (raw input current)
  I'_c       = I_c / max_c I_c                               (divisive normalisation by
                                                              the global inhibitory neuron)
  t_c        = tau * ln(I'_c / (I'_c - theta))  if I'_c > theta, else silent
  theta is relative (0 < theta < 1): only chunks whose input is above
  theta * (best input) fire at all. Dividing every current by the same
  positive number keeps the order, so firing order == order of raw I (tested).
  The global inhibitory neuron also stops the readout after top_k spikes.

Changes from the draft (see docs/HYBRID_RESULTS.md):
  1. population code computed in batches (the draft built an n x 8192 dense
     matrix: 3.2 GB for 50,000 chunks);
  2. address neuron index = chunk_id; deleted chunks are masked (never fire);
  3. deterministic ties (spike time, then chunk_id);
  4. online concept adaptation off by default (it moves prototypes away from
     synapses that were fixed at storage time);
  5. divisive normalisation + relative threshold (the draft's absolute
     theta = 1e-3 made almost every neuron fire within the first time step,
     so the Euler check could not test anything);
  6. entity length normalisation (len^-0.25 in the draft) kept, documented
     and exposed as `ent_norm_power`.
  7. (added after the first check, chosen on tuning data) group_norm=True:
     each group's current is divided by its own maximum over the address
     neurons before the gains are applied (one inhibitory interneuron per
     group). Without it the groups live on different scales (population
     input is ~1/64 of entity input) and "all groups" is entity matching
     only. group_norm=False is the plain sum of the specification.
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
    """Associative memory: feature neurons -> address neurons -> chunk IDs."""

    GROUPS = ("entity", "concept", "population", "word")

    def __init__(self, dim, n_pop=8192, pop_k=64, pop_fan_in=16, n_concepts=None,
                 concept_k=3, gains=None, tau=0.02, theta=0.1, eta=0.5, tau_stdp=0.02,
                 w_max=2.0, teacher=0.5, ent_norm_power=0.25, adapt_concepts=False,
                 kmeans_iters=8, group_norm=True, seed=0):
        self.group_norm = group_norm
        self.D = dim
        self.n_pop, self.pop_k, self.pop_fan_in = n_pop, pop_k, pop_fan_in
        self.n_concepts, self.concept_k, self.kmeans_iters = n_concepts, concept_k, kmeans_iters
        self.gains = {"entity": 1.0, "concept": 0.3, "population": 1.0, "word": 1.0,
                      **(gains or {})}
        self.tau, self.theta = tau, theta
        self.eta, self.tau_stdp, self.w_max, self.teacher = eta, tau_stdp, w_max, teacher
        self.ent_norm_power, self.adapt_concepts = ent_norm_power, adapt_concepts
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        rows = np.repeat(np.arange(n_pop), pop_fan_in)
        cols = self.rng.integers(0, dim, size=n_pop * pop_fan_in)
        vals = self.rng.choice([-1.0, 1.0], size=n_pop * pop_fan_in)
        self._proj = sparse.csr_matrix((vals, (rows, cols)), shape=(n_pop, dim))

        self.n_addr = 0                    # address neurons = max chunk_id + 1
        self.live = np.zeros(0, bool)      # False = no chunk here or chunk deleted
        self._mean = None
        self.concepts = None
        self._concept_counts = None
        self.entity_index = {}             # entity string -> neuron (feature vocabulary)
        self.entity_df = []
        self.word_index = {}               # word -> neuron (feature vocabulary)
        self._syn = {"entity": [], "concept": [], "population": []}   # blocks of (rows, cols, vals) arrays
        self._ent_len = {}                 # chunk_id -> number of entities
        self._plastic = defaultdict(float)  # (word neuron, chunk_id) -> weight
        self._W = {}
        self._dirty = True
        self._plastic_dirty = True

    # ------------------------------------------------------- encoding
    def _norm(self, E):
        E = np.atleast_2d(np.asarray(E, dtype=float))
        if self._mean is not None:
            E = E - self._mean
        return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)

    def population_code(self, E, batch=None):
        """Embeddings (n x D) -> (indices, strengths in [0,1]) of the pop_k winners."""
        En = self._norm(E)
        batch = batch or max(16, (1 << 24) // self.n_pop)          # <= 128 MB per block
        idx = np.zeros((len(En), self.pop_k), dtype=np.int64)
        val = np.zeros((len(En), self.pop_k))
        for s in range(0, len(En), batch):
            H = np.asarray((self._proj @ En[s:s + batch].T).T)          # b x n_pop
            i = np.argpartition(-H, self.pop_k - 1, axis=1)[:, :self.pop_k]
            v = np.take_along_axis(H, i, axis=1)
            v = np.maximum(v, 0) / np.maximum(v.max(axis=1, keepdims=True), 1e-12)
            idx[s:s + batch], val[s:s + batch] = i, v
        return idx, val

    def _fit_concepts(self, En):
        C = self.n_concepts or int(np.clip(len(En) // 25, 16, 512))
        C = min(C, len(En))
        cent = En[self.rng.choice(len(En), C, replace=False)].copy()
        for _ in range(self.kmeans_iters):                              # spherical k-means
            a = np.argmax(En @ cent.T, axis=1)
            sums = np.zeros_like(cent)
            np.add.at(sums, a, En)
            have = np.bincount(a, minlength=C) > 0
            cent[have] = sums[have]
            cent /= np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-12)
        self.concepts = cent
        self._concept_counts = np.bincount(np.argmax(En @ cent.T, axis=1), minlength=C) + 1.0

    def concept_code(self, En, adapt=False):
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
    def add(self, chunk_ids, texts, embeddings):
        """Store chunks: the address neuron of each chunk_id is wired to its
        feature neurons. Existing synapses are never recomputed. `texts` is
        used only to find entities; it is not stored."""
        ids = np.asarray(chunk_ids, dtype=np.int64)
        E = np.atleast_2d(np.asarray(embeddings, dtype=float))
        first = self._mean is None
        if first:
            self._mean = E.mean(0)
        En = self._norm(E)
        if self.concepts is None:
            self._fit_concepts(En)
        need = int(ids.max()) + 1
        if need > self.n_addr:
            self.live = np.concatenate([self.live, np.zeros(need - self.n_addr, bool)])
            self.n_addr = need
        self.live[ids] = True

        pidx, pval = self.population_code(E)
        keep = pval.ravel() > 0                            # zero-weight synapses are not stored
        self._syn["population"].append((pidx.ravel()[keep].astype(np.int32),
                                        np.repeat(ids, self.pop_k)[keep].astype(np.int64),
                                        (pval.ravel()[keep] / self.pop_k).astype(np.float32)))
        cidx, cval = self.concept_code(En, adapt=self.adapt_concepts and not first)
        self._syn["concept"].append((cidx.ravel().astype(np.int32),
                                     np.repeat(ids, cidx.shape[1]).astype(np.int64),
                                     cval.ravel().astype(np.float32)))
        r, c, v = [], [], []
        for cid, text in zip(ids.tolist(), texts):
            ents = entities(text)
            for e, w in ents.items():
                f = self.entity_index.get(e)
                if f is None:
                    f = self.entity_index[e] = len(self.entity_df)
                    self.entity_df.append(0)
                self.entity_df[f] += 1
                r.append(f); c.append(cid); v.append(w)
            self._ent_len[cid] = len(ents)
        self._syn["entity"].append((np.asarray(r, np.int32), np.asarray(c, np.int64),
                                    np.asarray(v, np.float32)))
        self._dirty = True

    def silence(self, chunk_ids):
        """Deleted chunks keep their address neuron but never fire."""
        ids = [int(c) for c in chunk_ids if int(c) < self.n_addr]
        self.live[ids] = False

    def _compile(self):
        M = self.n_addr
        shapes = {"entity": len(self.entity_df), "concept": len(self.concepts),
                  "population": self.n_pop}
        for g, blocks in self._syn.items():
            r, c, v = (np.concatenate([b[j] for b in blocks]) if blocks else np.zeros(0) for j in range(3))
            W = sparse.csr_matrix((v.astype(float), (r.astype(np.int64), c.astype(np.int64))),
                                  shape=(shapes[g], M))
            W.sum_duplicates()
            self._W[g] = W
        n_live = len(self._ent_len)
        df = np.asarray(self.entity_df, dtype=float)
        self._idf = np.log(1 + (n_live - df + 0.5) / (df + 0.5))       # BM25-style idf
        scale = np.ones(M)
        for cid, n in self._ent_len.items():
            scale[cid] = 1.0 / max(n, 1) ** self.ent_norm_power
        self._ent_scale = scale
        self._dirty = False
        self._compile_plastic()

    def _compile_plastic(self):
        M = self.n_addr
        nw = max(len(self.word_index), 1)
        if self._plastic:
            keys = np.array(list(self._plastic.keys()), dtype=np.int64)
            vals = np.array(list(self._plastic.values()))
            self._W["word"] = sparse.csr_matrix((vals, (keys[:, 0], keys[:, 1])), shape=(nw, M))
        else:
            self._W["word"] = sparse.csr_matrix((nw, M))
        self._plastic_dirty = False

    # ------------------------------------------------------- retrieval
    def encode_query(self, text, embedding):
        """Feature-neuron rates for a question, per group: (indices, rates)."""
        if self._dirty:
            self._compile()
        act = {}
        ents = entities(text)
        known = [e for e in ents if e in self.entity_index]
        if known:
            idx = np.array([self.entity_index[e] for e in known])
            rates = np.array([ents[e] for e in known]) * self._idf[idx]
            if rates.sum() > 0:
                act["entity"] = (idx, rates / rates.sum())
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
        """Raw summed synaptic input I_c of every address neuron (masked: 0
        for deleted / empty address neurons)."""
        if self._dirty:
            self._compile()
        elif self._plastic_dirty:
            self._compile_plastic()
        I = np.zeros(self.n_addr)
        for g, (idx, rates) in act.items():
            if groups is not None and g not in groups:
                continue
            contrib = np.asarray(self._W[g][idx].T @ rates).ravel()
            if g == "entity":
                contrib = contrib * self._ent_scale
            if self.group_norm:                # one inhibitory interneuron per group
                mx = contrib[self.live].max() if self.live.any() else 0.0
                if mx <= 0:
                    continue
                contrib = contrib / mx
            I += self.gains[g] * contrib
        I[~self.live] = 0.0
        return I

    def normalised_current(self, I):
        """Divisive normalisation by the global inhibitory neuron: I / max I.
        Shared by retrieve() and simulate_lif()."""
        m = I.max() if I.size else 0.0
        return I / m if m > 0 else np.zeros_like(I)

    def spike_times(self, I):
        """Analytic first-spike time of each LIF address neuron (V(0) = 0,
        constant input) from the RAW current I. Silent neurons: inf."""
        In = self.normalised_current(I)
        t = np.full(In.shape, np.inf)
        on = In > self.theta
        t[on] = self.tau * np.log(In[on] / (In[on] - self.theta))
        return t

    def retrieve(self, text, embedding=None, top_k=10, groups=None):
        """[(chunk_id, spike_time)] in firing order; the readout stops after
        top_k spikes. Ties: earlier chunk_id first."""
        t = self.spike_times(self.input_current(self.encode_query(text, embedding), groups))
        fin = np.flatnonzero(np.isfinite(t))
        if len(fin) == 0:
            return []
        k = min(top_k, len(fin))
        if len(fin) > k:                       # keep everything up to (and tied with) the k-th spike
            tk = np.partition(t[fin], k - 1)[k - 1]
            fin = fin[t[fin] <= tk]
        order = fin[np.lexsort((fin, t[fin]))][:k]
        return [(int(c), float(t[c])) for c in order]

    def simulate_lif(self, text, embedding=None, top_k=10, groups=None, dt=1e-3, t_max=None):
        """Euler integration (step dt) of tau dV/dt = -V + I' with the SAME
        normalised current and threshold as retrieve(); spike at V >= theta;
        the global inhibitory neuron stops the readout after top_k spikes.
        Neurons crossing in the same step are ordered by V (then chunk_id)."""
        In = self.normalised_current(self.input_current(self.encode_query(text, embedding), groups))
        if t_max is None:
            t_max = 50 * self.tau
        cand = np.flatnonzero(In > self.theta)          # others can never reach theta
        V = np.zeros(len(cand))
        I = In[cand]
        fired = np.zeros(len(cand), bool)
        order = []
        for step in range(int(round(t_max / dt))):
            V += dt * (-V + I) / self.tau
            new = np.flatnonzero((V >= self.theta) & ~fired)
            if len(new):
                new = new[np.lexsort((cand[new], -V[new]))]
                fired[new] = True
                order += [(int(cand[i]), (step + 1) * dt) for i in new]
                if len(order) >= top_k:
                    return order[:top_k]
        return order

    # -------------------------------------------------------- learning
    def feedback(self, text, fired, rewards):
        """Reward-modulated STDP on the plastic word -> address synapses.

        fired   : [(chunk_id, spike_time)] from retrieve() for this question
        rewards : {chunk_id: reward in {-1, 0, +1}}
        dW[f, c] = eta * r_c * pre_f * post_c, with pre_f = 1/n over the
        question's content words and post_c = exp(-t_c / tau_stdp) for chunks
        that fired; a rewarded chunk that did not fire gets post = teacher.
        Weights are clipped to [-w_max, w_max]. Returns synapses changed."""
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
        post = {int(cid): math.exp(-t / self.tau_stdp) for cid, t in fired}
        changed = 0
        for cid, r in rewards.items():
            cid = int(cid)
            if r == 0 or cid >= self.n_addr or not self.live[cid]:
                continue
            trace = post.get(cid, self.teacher if r > 0 else 0.0)
            if trace == 0:
                continue
            for f in pre:
                w = self._plastic[(f, cid)] + self.eta * r * pre_rate * trace
                self._plastic[(f, cid)] = float(np.clip(w, -self.w_max, self.w_max))
                changed += 1
        self._plastic_dirty = True
        return changed

    def reset_learning(self):
        self._plastic.clear()
        self.word_index.clear()
        self._plastic_dirty = True

    # ------------------------------------------------------- persistence
    def state(self):
        """Everything needed to rebuild the memory. Contains no chunk text:
        the only strings are the feature vocabularies (entity, word)."""
        return {"params": dict(dim=self.D, n_pop=self.n_pop, pop_k=self.pop_k,
                               pop_fan_in=self.pop_fan_in, n_concepts=self.n_concepts,
                               concept_k=self.concept_k, gains=self.gains, tau=self.tau,
                               theta=self.theta, eta=self.eta, tau_stdp=self.tau_stdp,
                               w_max=self.w_max, teacher=self.teacher,
                               ent_norm_power=self.ent_norm_power,
                               adapt_concepts=self.adapt_concepts, kmeans_iters=self.kmeans_iters,
                               group_norm=self.group_norm, seed=self.seed),
                "arrays": {"proj_indptr": self._proj.indptr, "proj_indices": self._proj.indices,
                           "proj_data": self._proj.data, "mean": self._mean,
                           "concepts": self.concepts, "concept_counts": self._concept_counts,
                           "live": self.live,
                           "syn": {g: tuple(np.concatenate([b[j] for b in bl]) if bl else np.zeros(0) for j in range(3)) for g, bl in self._syn.items()},
                           "ent_len": np.array(sorted(self._ent_len.items()), dtype=np.int64).reshape(-1, 2),
                           "entity_df": np.asarray(self.entity_df, dtype=np.int64),
                           "plastic": np.array([(f, c, w) for (f, c), w in self._plastic.items()]).reshape(-1, 3)},
                "vocab": {"entity": self.entity_index, "word": self.word_index},
                "n_addr": self.n_addr}

    @classmethod
    def from_state(cls, st):
        m = cls(**st["params"])
        a = st["arrays"]
        m._proj = sparse.csr_matrix((a["proj_data"], a["proj_indices"], a["proj_indptr"]),
                                    shape=(m.n_pop, m.D))
        m._mean, m.concepts, m._concept_counts = a["mean"], a["concepts"], a["concept_counts"]
        m.live, m.n_addr = np.asarray(a["live"], bool), int(st["n_addr"])
        m._syn = {g: [tuple(np.asarray(x) for x in rcv)] for g, rcv in a["syn"].items()}
        m._ent_len = {int(c): int(n) for c, n in a["ent_len"]}
        m.entity_df = a["entity_df"].tolist()
        m.entity_index = {k: int(v) for k, v in st["vocab"]["entity"].items()}
        m.word_index = {k: int(v) for k, v in st["vocab"]["word"].items()}
        for f, c, w in a["plastic"]:
            m._plastic[(int(f), int(c))] = float(w)
        m._dirty = m._plastic_dirty = True
        return m
