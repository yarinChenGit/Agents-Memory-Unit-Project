"""
(d) Learnable population code (query side) and (f) the dense control
(docs/PLAN_STREAM_LEARNING.md section 3).

QueryCodeAdapter
  s_q = k-WTA_{pop_k}( P (I + A) x~_q - b )      chunk codes stay as stored (A = 0 at storage)
  z(s) = P^T s / ||P^T s||                        back-projection of a stored chunk code
  z+ = normalise(sum_{r>0} r z(s_c));  z- = normalise(sum_{r<0} |r| z(s_c))
  x' = (I + A) x~_q
  dA = eta_A [ (z+ - lam_neg z-) - kappa x'/||x'|| ] x~_q^T     (only when some r > 0: with
       negatives alone the delta term would just shrink x')
  bounds: ||A||_F <= a_max (rescaled), decay A <- (1 - lam_A) A,
  homeostasis b_j <- b_j + eta_b (f_j - pop_k / n_pop), f_j = EMA of j winning.
  With A = 0 and b = 0 the code is exactly FeatureSNNMemory.population_code.
DenseAdapter (control f)
  q' = (I + A) q for the dense retriever; the same rule with z_c = the chunk's
  unit embedding; no SNN involved.
"""
from __future__ import annotations

import numpy as np


class QueryCodeAdapter:
    def __init__(self, snn, eta=0.05, a_max=2.0, lam_neg=0.5, kappa=1.0, lam_a=0.0, eta_b=1e-3, ema=0.01):
        self.snn = snn
        self.eta, self.a_max, self.lam_neg, self.kappa, self.lam_a = eta, a_max, lam_neg, kappa, lam_a
        self.eta_b, self.ema = eta_b, ema
        D = snn.D
        self.A = np.zeros((D, D))
        self.b = np.zeros(snn.n_pop)
        self.f = np.full(snn.n_pop, snn.pop_k / snn.n_pop)
        self.active = False                  # False while A = 0 and b = 0 (exact base code)
        self.PT = snn._proj.T.tocsr()        # D x n_pop
        self._z = {}

    def code(self, embedding):
        """(indices, rates) of the pop_k winners, as encode_query's act["population"]."""
        snn = self.snn
        x = snn._norm(embedding)[0]
        if not self.active:
            pidx, pval = snn.population_code(embedding)
            idx, val = pidx[0], pval[0]
        else:
            xp = x + self.A @ x
            H = np.asarray(snn._proj @ xp).ravel() - self.b
            idx = np.argpartition(-H, snn.pop_k - 1)[:snn.pop_k]
            v = H[idx]
            val = np.maximum(v, 0) / max(v.max(), 1e-12)
        return idx, val / max(val.sum(), 1e-12)

    def z(self, cid):
        """back-projected stored code of chunk cid (unit vector in embedding space)"""
        v = self._z.get(cid)
        if v is None:
            col = self.snn._W["population"][:, cid]
            v = np.asarray(self.PT @ col.toarray().ravel()).ravel()
            v = v / max(np.linalg.norm(v), 1e-12)
            self._z[cid] = v
        return v

    def update(self, embedding, rewards, winners=None):
        pos = {c: r for c, r in rewards.items() if r > 0}
        neg = {c: -r for c, r in rewards.items() if r < 0}
        if winners is not None:                                  # homeostasis on every question
            hit = np.zeros(self.snn.n_pop); hit[winners] = 1.0
            self.f += self.ema * (hit - self.f)
            if self.active:
                self.b += self.eta_b * (self.f - self.snn.pop_k / self.snn.n_pop)
        if not pos:
            return 0
        x = self.snn._norm(embedding)[0]
        zp = sum(r * self.z(int(c)) for c, r in pos.items())
        zp = zp / max(np.linalg.norm(zp), 1e-12)
        tgt = zp
        if neg:
            zn = sum(r * self.z(int(c)) for c, r in neg.items())
            tgt = tgt - self.lam_neg * zn / max(np.linalg.norm(zn), 1e-12)
        xp = x + self.A @ x
        d = tgt - self.kappa * xp / max(np.linalg.norm(xp), 1e-12)
        self.A += self.eta * np.outer(d, x)
        self.A *= (1.0 - self.lam_a)
        n = np.linalg.norm(self.A)
        if n > self.a_max:
            self.A *= self.a_max / n
        self.active = True
        return 1

    def frob(self):
        return float(np.linalg.norm(self.A))


class DenseAdapter:
    """Control (f): the same rule on the dense retriever's query vector."""

    def __init__(self, dense, eta=0.05, a_max=2.0, lam_neg=0.5, kappa=1.0, lam_a=0.0):
        self.dense = dense
        self.eta, self.a_max, self.lam_neg, self.kappa, self.lam_a = eta, a_max, lam_neg, kappa, lam_a
        self.D = dense.store.matrix.shape[1]
        self.A = np.zeros((self.D, self.D))
        self.active = False
        self._ids = None

    def query(self, q):
        q = np.asarray(q, dtype=np.float64)
        return q if not self.active else q + self.A @ q

    def _zc(self, cid):
        if self._ids is None:
            self.dense.scores(np.zeros(self.D))                     # builds dense._Xn
            self._pos = {int(c): i for i, c in enumerate(self.dense._ids)}
            self._ids = True
        return self.dense._Xn[self._pos[cid]]

    def update(self, q, rewards):
        pos = {c: r for c, r in rewards.items() if r > 0}
        neg = {c: -r for c, r in rewards.items() if r < 0}
        if not pos:
            return 0
        x = np.asarray(q, dtype=np.float64)
        x = x / max(np.linalg.norm(x), 1e-12)
        zp = sum(r * self._zc(int(c)) for c, r in pos.items())
        tgt = zp / max(np.linalg.norm(zp), 1e-12)
        if neg:
            zn = sum(r * self._zc(int(c)) for c, r in neg.items())
            tgt = tgt - self.lam_neg * zn / max(np.linalg.norm(zn), 1e-12)
        xp = x + self.A @ x
        d = tgt - self.kappa * xp / max(np.linalg.norm(xp), 1e-12)
        self.A += self.eta * np.outer(d, x)
        self.A *= (1.0 - self.lam_a)
        n = np.linalg.norm(self.A)
        if n > self.a_max:
            self.A *= self.a_max / n
        self.active = True
        return 1

    def frob(self):
        return float(np.linalg.norm(self.A))
