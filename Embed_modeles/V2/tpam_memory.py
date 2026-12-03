"""
Minimal TPAM key-value memory (NumPy only).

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
"""
from __future__ import annotations

import numpy as np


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
    """

    def __init__(self, dim, n_neurons=2000, k_active=20, index="ridge",
                 ridge=0.3, max_iters=20, seed=0, attractor="linear", beta=20.0):
        self.D, self.N, self.K = dim, n_neurons, k_active
        self.attractor, self.beta = attractor, beta
        self.index, self.ridge, self.max_iters = index, ridge, max_iters
        self.rng = np.random.default_rng(seed)
        self.ids: list = []
        self._X = np.zeros((0, dim))                       # raw embeddings, M x D
        self.S = np.zeros((n_neurons, 0), dtype=complex)   # keys, N x M
        self._dirty = True

    # ------------------------------------------------------------- storing
    def _random_key(self) -> np.ndarray:
        s = np.zeros(self.N, dtype=complex)
        idx = self.rng.choice(self.N, self.K, replace=False)
        s[idx] = np.exp(1j * self.rng.uniform(0, 2 * np.pi, self.K))
        return s

    def add(self, embeddings, ids=None):
        """Store a batch of embeddings (M x D). ids default to 0..M-1."""
        E = np.atleast_2d(np.asarray(embeddings, dtype=float))
        if ids is None:
            ids = range(len(self.ids), len(self.ids) + len(E))
        self.ids.extend(ids)
        self._X = np.vstack([self._X, E])
        new_keys = np.stack([self._random_key() for _ in range(len(E))], axis=1)
        self.S = np.hstack([self.S, new_keys])
        self._dirty = True

    def _prep(self, E):
        """Centre on the stored mean and L2-normalise. Centring removes the
        shared direction that makes text embeddings look alike."""
        E = E - self._mean
        return E / np.maximum(np.linalg.norm(E, axis=-1, keepdims=True), 1e-12)

    def _build(self):
        self._mean = self._X.mean(axis=0)
        Xn = self._prep(self._X)                           # M x D
        S = self.S
        if self.attractor == "linear":
            # Recurrent weights: Hebbian conjugate outer product, zero diagonal.
            W = S @ S.conj().T
            np.fill_diagonal(W, 0)
            self.W = np.asfortranarray(W)    # column access is the hot path
        # Sparse read-out: each key has exactly K active units.
        order = np.argsort(S.T != 0, axis=1, kind="stable")[:, -self.K:]   # M x K
        self.key_idx = order
        self.key_conj = np.take_along_axis(S.T, order, axis=1).conj()      # M x K
        # Index weights: embedding (D) -> key space (N).
        if self.index == "ridge":
            G = Xn @ Xn.T + self.ridge * np.eye(len(Xn))   # M x M Gram matrix
            self.A = S @ np.linalg.solve(G, Xn)            # N x D
        elif self.index == "hebbian":
            self.A = S @ Xn
        else:
            raise ValueError(self.index)
        self._dirty = False

    # ----------------------------------------------------------- retrieval
    def cue(self, query) -> np.ndarray:
        """Embedding -> raw (un-thresholded) input to the attractor network."""
        if self._dirty:
            self._build()
        return self.A @ self._prep(np.asarray(query, dtype=float))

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
        u = np.zeros(self.N, dtype=complex)
        np.add.at(u, self.key_idx[top].ravel(),
                  (coef[:, None] * self.key_conj[top].conj()).ravel())
        return u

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
        act = np.flatnonzero(z)
        return np.abs(self.S[act].conj().T @ z[act]) / self.K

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
            s = self.S[:, m]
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

    def rank(self, query, top_k=10, accept=0.9):
        """Fast top-k readout: run the attractor ONCE.

        1. The attractor settles from the cue and picks a winner. If it
           converged cleanly (overlap >= accept) the winner goes first.
        2. The remaining places are filled from the cue scores, which keep
           the runner-up memories that the attractor suppresses.
        Returns [(id, score), ...] with score = cue score (comparable across
        memories, used for merging shards).
        """
        u = self.cue(query)
        cs = self.cue_scores(u)
        z, _ = self.settle(u)
        ov = self.overlaps(z)
        w = int(np.argmax(ov))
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
