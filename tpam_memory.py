"""
Minimal TPAM key-value memory (NumPy + SciPy sparse).

Based on the three-stage architecture in Frady & Sommer,
"Robust computation with rhythmic spike patterns" (arXiv:1901.07718):

    embedding --[index layer]--> noisy sparse phasor key
              --[TPAM attractor]--> cleaned-up key
              --[readout]--> chunk ID

Each stored chunk gets a random sparse phasor "key": N complex numbers,
K of them with magnitude 1 and a random phase, the rest zero. In the spiking
picture, an active unit is a neuron that fires once per cycle, and its phase
is *when* in the cycle it fires.

Deviations from the paper, made for simplicity:
  * The threshold is implemented as k-winners-take-all (keep the K units with
    the largest input magnitude). The paper uses an activity-dependent
    threshold produced by an inhibitory population; k-WTA is the idealised
    version of that.
  * The index layer uses a ridge-regularised pseudo-inverse so it still
    works when there are more chunks than embedding dimensions.

Storage: keys are kept sparsely, as the K active unit indices and their K
phasors per memory (M x K each), never as a dense N x M matrix. With the
"dense" attractor nothing in the model grows as N x N or N x M.

The index A = S R (embedding -> neurons) is kept in factored form: a question
q is mapped as S (R q), not (S R) q. Same numbers up to rounding, but the cost
per question is M x D for R q plus M x K for the sparse keys, and does not
grow with the number of neurons N. A dense N x D matrix is only built if
something asks for the attribute A.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


def kwta_phasor(u: np.ndarray, k: int) -> np.ndarray:
    """Keep the k largest-magnitude entries, normalise them to unit phasors."""
    z = np.zeros_like(u)
    if k >= u.size:
        idx = np.arange(u.size)
    else:
        idx = np.argpartition(np.abs(u), -k)[-k:]
    mag = np.abs(u[idx])
    z[idx] = u[idx] / np.maximum(mag, 1e-12)
    return z


class TPAMMemory:
    """Content-addressable memory: embeddings in, chunk IDs out.

    Parameters
    ----------
    dim        : embedding dimension D
    n_neurons  : N, number of phasor units in the attractor network
    k_active   : K, units active per key (sparsity = K / N)
    index      : "ridge"   -> A = S (X'X + lam I)^-1 X'  (pattern separating)
                 "hebbian" -> A = S X'                   (plain correlation)
    ridge      : lam for the ridge index
    max_iters  : cap on attractor update steps
    attractor  : "linear" (the paper's TPAM) or "dense" (softmax-sharpened,
                 modern-Hopfield-style; see _drive)
    beta       : sharpness of the dense attractor
    cache      : optional dict shared by memories that store the SAME
                 embeddings (e.g. several network sizes or random seeds). The
                 ridge solve does not depend on the keys, so it is computed
                 once and reused. Results are unchanged.
    """

    def __init__(self, dim, n_neurons=2000, k_active=20, index="ridge",
                 ridge=0.3, max_iters=20, seed=0, attractor="linear", beta=20.0,
                 cache=None):
        self.D, self.N, self.K = dim, n_neurons, k_active
        self._cache = cache
        self.attractor, self.beta = attractor, beta
        self.index, self.ridge, self.max_iters = index, ridge, max_iters
        self.rng = np.random.default_rng(seed)
        self.ids: list = []
        self._X = np.zeros((0, dim))                       # raw embeddings, M x D
        self.key_idx = np.zeros((0, k_active), dtype=np.int64)    # M x K active units
        self.key_val = np.zeros((0, k_active), dtype=complex)     # M x K their phasors
        self.key_conj = self.key_val.conj()
        self._links = []                                   # (source, target, weight)
        self._L = None
        self._dirty = True
        self._links_dirty = False

    # ------------------------------------------------------------- storing
    def _random_key(self):
        """One sparse phasor key: K distinct units, each with a random phase."""
        idx = self.rng.choice(self.N, self.K, replace=False)
        val = np.exp(1j * self.rng.uniform(0, 2 * np.pi, self.K))
        return idx, val

    def key_vector(self, m: int) -> np.ndarray:
        """Key m as a dense length-N vector (for inspection or spike export)."""
        s = np.zeros(self.N, dtype=complex)
        s[self.key_idx[m]] = self.key_val[m]
        return s

    def _S(self):
        """All keys as a sparse N x M matrix (K non-zeros per column)."""
        M = len(self.ids)
        cols = np.repeat(np.arange(M), self.K)
        return sparse.csr_matrix((self.key_val.ravel(), (self.key_idx.ravel(), cols)),
                                 shape=(self.N, M))

    @property
    def S(self) -> np.ndarray:
        """Dense N x M key matrix. Only for small memories and inspection."""
        return self._S().toarray()

    def add(self, embeddings, ids=None):
        """Store a batch of embeddings (M x D). ids default to 0..M-1."""
        E = np.atleast_2d(np.asarray(embeddings, dtype=float))
        if ids is None:
            ids = range(len(self.ids), len(self.ids) + len(E))
        self.ids.extend(ids)
        self._X = np.vstack([self._X, E])
        keys = [self._random_key() for _ in range(len(E))]
        self.key_idx = np.vstack([self.key_idx] + [k[0][None] for k in keys])
        self.key_val = np.vstack([self.key_val] + [k[1][None] for k in keys])
        self.key_conj = self.key_val.conj()
        self._dirty = True

    def link(self, src, dst, weight=0.5, symmetric=True):
        """Associate stored memories with each other (positions in storage order).

        Adds heteroassociative Hebbian weights  weight * s_dst s_src^H / K
        between the keys of the two memories, so that activity on the source
        key spreads to the target key. Linking each conversation turn to the
        next one lets the memory recall the neighbours of a matching turn,
        e.g. the reply that follows a matching question.
        """
        src, dst = np.atleast_1d(src), np.atleast_1d(dst)
        w = np.broadcast_to(np.asarray(weight, dtype=float), src.shape)
        self._links += list(zip(src.tolist(), dst.tolist(), w.tolist()))
        if symmetric:
            self._links += list(zip(dst.tolist(), src.tolist(), w.tolist()))
        self._links_dirty = True

    def clear_links(self):
        """Remove all links (the stored memories and the index are kept)."""
        self._links = []
        self._links_dirty = True

    def link_sequence(self, weight=0.5, groups=None):
        """Link every memory to the next one in storage order (both ways).
        groups: optional label per memory; only neighbours with the same label
        are linked (e.g. the session a turn belongs to)."""
        M = len(self.ids)
        a = np.arange(M - 1)
        if groups is not None:
            g = np.asarray(groups)
            a = a[g[:-1] == g[1:]]
        self.link(a, a + 1, weight)

    def _prep(self, E):
        """Centre on the stored mean and L2-normalise. Centring removes the
        shared direction that makes text embeddings look alike."""
        E = E - self._mean
        return E / np.maximum(np.linalg.norm(E, axis=-1, keepdims=True), 1e-12)

    def _build(self):
        """Bring the weights up to date. The index is rebuilt only when
        memories were added; the link matrix only when links changed."""
        if self._dirty:
            self._build_index()
            self._links_dirty = True
        if self._links_dirty:
            self._build_links()

    def _ridge_solution(self, Xn):
        """R = (Xn Xn' + ridge I)^-1 Xn. Independent of the keys, so memories
        that share a cache and store the same embeddings compute it once."""
        step = max(1, len(Xn) // 16)                      # cheap fingerprint of the data
        key = ("ridge-solution", float(self.ridge), Xn.shape,
               float(Xn.sum()), float(np.abs(Xn[::step]).sum()))
        if self._cache is not None and key in self._cache:
            return self._cache[key]
        G = Xn @ Xn.T + self.ridge * np.eye(len(Xn))       # M x M Gram matrix
        R = np.linalg.solve(G, Xn)
        if self._cache is not None:
            self._cache[key] = R
        return R

    def _build_index(self):
        self._mean = self._X.mean(axis=0)
        Xn = self._prep(self._X)                           # M x D
        S = self._S()                                      # sparse N x M
        if self.attractor == "linear":
            # Recurrent weights: Hebbian conjugate outer product, zero diagonal.
            # This is the only N x N array, and only the linear attractor needs it.
            W = (S @ S.conj().T).toarray()
            np.fill_diagonal(W, 0)
            self.W = np.asfortranarray(W)    # column access is the hot path
        # Index weights, kept factored as A = S R: R maps an embedding to one
        # weight per stored memory (D -> M), S spreads those over the neurons.
        if self.index == "ridge":
            self._R = self._ridge_solution(Xn)               # M x D
        elif self.index == "hebbian":
            self._R = Xn
        else:
            raise ValueError(self.index)
        self._A = None
        self._Ssp, self._Shsp = S, S.conj().T.tocsr()
        self._dirty = False

    def _build_links(self):
        """Links between memories: W_link = S L S^H / K, kept in factored form."""
        self._L = None
        if self._links:
            M = len(self.ids)
            src, dst, w = (np.array(x) for x in zip(*self._links))
            self._L = sparse.csr_matrix((w, (dst, src)), shape=(M, M))
        self._links_dirty = False

    @property
    def A(self) -> np.ndarray:
        """The index as one dense N x D matrix. Only for inspection: retrieval
        uses the factored form, which is much cheaper for large N."""
        if self._dirty or self._links_dirty:
            self._build()
        if self._A is None:
            self._A = np.asarray(self._Ssp @ self._R)
        return self._A

    # ----------------------------------------------------------- retrieval
    def cue(self, query) -> np.ndarray:
        """Embedding -> raw (un-thresholded) input to the attractor network.
        Computed as S (R q): one weight per stored memory, spread over the
        neurons of that memory's key."""
        if self._dirty or self._links_dirty:
            self._build()
        return self._Ssp @ (self._R @ self._prep(np.asarray(query, dtype=float)))

    def _drive(self, z: np.ndarray) -> np.ndarray:
        """Recurrent input to every unit for the current state z.

        linear : W @ z, the paper's TPAM. Every stored key pushes in
                 proportion to its overlap with z, so many weakly matching
                 keys add up to crosstalk.
        dense  : modern-Hopfield-style update in the phasor domain. One
                 "pattern neuron" per memory measures its overlap with z; a
                 softmax (sharpness beta) lets the best-matching memories
                 dominate, and they project their keys back. Needs no N x N
                 weight matrix.
        """
        if self.attractor == "linear":
            act = np.flatnonzero(z)
            return self.W[:, act] @ z[act]
        return self._project((self.key_conj * z[self.key_idx]).sum(axis=1))

    def _project(self, o: np.ndarray) -> np.ndarray:
        """Dense-attractor step: memory overlaps o (complex, one per memory)
        -> softmax over their magnitudes -> weighted sum of the stored keys."""
        a = np.abs(o)
        top = np.argpartition(a, -64)[-64:] if a.size > 64 else np.arange(a.size)
        amax = max(a[top].max(), 1e-12)
        w = np.exp(self.beta * (a[top] / amax - 1.0))
        coef = w / w.sum() * o[top] / np.maximum(a[top], 1e-12)
        # Sum each chosen key into the neurons it uses. bincount is fast on
        # every NumPy version (np.add.at is very slow before NumPy 1.25).
        idx = self.key_idx[top].ravel()
        val = (coef[:, None] * self.key_conj[top].conj()).ravel()
        return (np.bincount(idx, weights=val.real, minlength=self.N)
                + 1j * np.bincount(idx, weights=val.imag, minlength=self.N))

    def settle(self, u0: np.ndarray):
        """Run attractor dynamics from a raw cue. Returns (state, n_steps)."""
        if self.attractor == "dense":
            # First step reads the raw, un-thresholded cue: thresholding it
            # first throws away information the pattern neurons can use.
            z = kwta_phasor(self._project((self.key_conj * u0[self.key_idx]).sum(axis=1)), self.K)
        else:
            z = kwta_phasor(u0, self.K)
        for t in range(1, self.max_iters + 1):
            z_new = kwta_phasor(self._drive(z), self.K)
            if np.abs(z_new - z).max() < 1e-6:
                return z_new, t
            z = z_new
        return z, self.max_iters

    def overlaps(self, z: np.ndarray) -> np.ndarray:
        """Match of a state against every stored key, in [0, 1].
        In a spiking network this is one read-out neuron per memory."""
        return np.abs((self.key_conj * z[self.key_idx]).sum(axis=1)) / self.K

    def retrieve(self, query, top_k=1, cleanup=True, phase_jitter=0.0,
                 dropout=0.0):
        """Return [(id, cue_strength, cleanup_overlap, n_steps), ...].

        The attractor returns one winner per run. For top_k > 1 the winner's
        key is projected out of the cue and the network is run again
        ("retrieve, suppress, repeat").

        phase_jitter (radians, std) and dropout (fraction of active units
        silenced) corrupt the cue before clean-up; they stand in for
        spike-timing noise and missed spikes.
        """
        u = self.cue(query)
        banned = np.zeros(len(self.ids), dtype=bool)
        out = []
        for _ in range(min(top_k, len(self.ids))):
            z0 = kwta_phasor(u, self.K)
            if phase_jitter or dropout:
                act = np.flatnonzero(z0)
                z0[act] *= np.exp(1j * self.rng.normal(0, phase_jitter, act.size))
                z0[act[self.rng.random(act.size) < dropout]] = 0
            z, steps = self.settle(z0) if cleanup else (z0, 0)
            ov = self.overlaps(z)
            ov[banned] = -1
            m = int(np.argmax(ov))
            s = self.key_vector(m)
            strength = float(np.abs(s.conj() @ u) / self.K)
            out.append((self.ids[m], strength, float(ov[m]), steps))
            banned[m] = True
            u = u - (s.conj() @ u) / self.K * s            # suppress the winner
        return out

    def cue_scores(self, u: np.ndarray) -> np.ndarray:
        """How strongly the raw (un-thresholded) cue points at each stored key.
        In a spiking network: one read-out neuron per memory, listening to
        the index layer before the attractor runs."""
        return np.abs((self.key_conj * u[self.key_idx]).sum(axis=1)) / self.K

    def spread(self, u: np.ndarray) -> np.ndarray:
        """One pass through the link weights: u + W_link u.
        Every memory that the cue activates passes part of that activity on
        to the keys of the memories it is linked to."""
        if self._L is None:
            return u
        c = self._Shsp @ u / self.K                 # how active each memory is
        return u + self._Ssp @ (self._L @ c)

    def rank(self, query, top_k=10, accept=0.9):
        """Fast top-k readout: run the attractor ONCE.

        1. The attractor settles from the cue and picks a winner. If it
           converged cleanly (overlap >= accept) the winner goes first.
        2. The remaining places are filled from the cue scores, which keep
           the runner-up memories that the attractor suppresses. If memories
           are linked (see link), the cue first spreads through the links, so
           neighbours of well-matching memories are pulled in as well.
        Returns [(id, score), ...] with score = cue score (comparable across
        memories, used for merging shards).
        """
        u = self.cue(query)
        z, _ = self.settle(u)                       # winner: best direct match
        ov = self.overlaps(z)
        w = int(np.argmax(ov))
        cs = self.cue_scores(self.spread(u))        # the rest: direct + linked
        order = list(np.argsort(-cs)[:top_k + 1])
        if ov[w] >= accept:
            order = [w] + [m for m in order if m != w]
        return [(self.ids[m], float(cs[m])) for m in order[:top_k]]

    # ------------------------------------------------- bridge to spiking
    @staticmethod
    def to_spike_times(z: np.ndarray, period=0.2) -> np.ndarray:
        """Phase-to-timing map: spike time within one cycle (seconds) for
        active units, NaN for silent ones. period=0.2 s is the paper's 5 Hz."""
        t = (np.angle(z) % (2 * np.pi)) / (2 * np.pi) * period
        return np.where(np.abs(z) > 0, t, np.nan)


class ShardedTPAM:
    """Many small TPAM memories instead of one big one.

    Chunks fill the current shard in arrival order; when it holds
    `shard_size` chunks a new shard is opened (like an agent starting a fresh
    memory block). A query goes to every shard in parallel; each returns its
    top-k with normalised cue scores, and the lists are merged by score. Keeping each
    shard below its capacity avoids the crosstalk collapse of one big memory.
    """

    def __init__(self, dim, shard_size=600, **tpam_kw):
        self.dim, self.shard_size, self.kw = dim, shard_size, tpam_kw
        self.shards: list[TPAMMemory] = []

    @property
    def n_neurons(self):
        return sum(m.N for m in self.shards)

    def add(self, embeddings, ids=None):
        E = np.atleast_2d(np.asarray(embeddings, dtype=float))
        ids = list(range(len(E))) if ids is None else list(ids)
        start = 0
        while start < len(E):
            if not self.shards or len(self.shards[-1].ids) >= self.shard_size:
                seed = self.kw.get("seed", 0) + len(self.shards)
                self.shards.append(TPAMMemory(self.dim, **{**self.kw, "seed": seed}))
            room = self.shard_size - len(self.shards[-1].ids)
            self.shards[-1].add(E[start:start + room], ids[start:start + room])
            start += room

    def rank(self, query, top_k=10):
        """Ask every shard, z-score each shard's cue scores (so shards are
        comparable), and merge. Returns [(id, z_score), ...]."""
        hits = []
        for m in self.shards:
            cs = m.cue_scores(m.cue(query))
            z = (cs - cs.mean()) / (cs.std() + 1e-12)
            hits += [(m.ids[i], float(z[i])) for i in np.argsort(-z)[:top_k]]
        hits.sort(key=lambda h: -h[1])
        return hits[:top_k]
