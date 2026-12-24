"""
(c) Feature-level association layer (docs/PLAN_STREAM_LEARNING.md section 2).

Pre (question) features x_q, four blocks, each L1-normalised, then divided by
the number of active blocks (so ||x_q||_1 = 1):
  qword    the question's content words                  1/n
  entity   its known entity strings                      the SNN's idf-weighted rates
  concept  its 3 nearest concept prototypes              cosine
  pop      the 64 strongest of its population winners    activation
Post (answer) features y_c, three blocks, each L2-normalised:
  cword    chunk content words with chunk df < delta_df  idf_C(w)
  entity   chunk entities with df < delta_df             stored synapse weight x idf
  concept  its 3 nearest prototypes                      cosine
Update for one question:
  y+ = reward-weighted mean of y_c over r_c > 0;  y- = the same over r_c < 0
  post = top_{K_post}(y+ - lam_neg y-)
  dM[f, g] = eta_M * rho_f * x_q[f] * post[g],  rho_f = 1/sqrt(1 + n_f),  f != g
  then decay M <- (1 - lam_d) M (lazy global scale), cap |M| <= m_max,
  row budget R entries per row, entries below eps deleted.
Forward: a = top_{K_a}(M^T x_q) by |a|;  I_assoc = W_post^T a  (NOT group-normalised:
  starts at 0 and grows only as M fills).
The layer holds feature ids only (no chunk text).
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import sparse

from .snn_memory import content_words


class FeatureAssociation:
    def __init__(self, snn, chunk_texts, eta=0.2, g_a=0.3, delta_df=0.02, lam_d=0.0, lam_neg=0.5,
                 k_pre_pop=64, k_post=64, k_a=256, m_max=1.0, row_budget=256, eps=1e-4, self_assoc=False):
        """snn: the (compiled) FeatureSNNMemory whose fixed synapses are the
        post -> address map. chunk_texts: {chunk_id: text}, used once here to
        build the chunk-word group (only word ids are kept)."""
        self.snn = snn
        self.eta, self.g_a, self.delta_df, self.lam_d, self.lam_neg = eta, g_a, delta_df, lam_d, lam_neg
        self.k_pre_pop, self.k_post, self.k_a = k_pre_pop, k_post, k_a
        self.m_max, self.row_budget, self.eps, self.self_assoc = m_max, row_budget, eps, self_assoc
        if snn._dirty:
            snn._compile()
        M = snn.n_addr
        # ---- chunk-word group: word -> address synapses with weight idf_C(w)
        self.cword_index = {}
        rows, cols = [], []
        for cid, text in chunk_texts.items():
            for w in set(content_words(text)):
                f = self.cword_index.setdefault(w, len(self.cword_index))
                rows.append(f); cols.append(cid)
        n_live = len(chunk_texts)
        df = np.bincount(np.asarray(rows, np.int64), minlength=len(self.cword_index)).astype(float)
        self.cword_df = df / max(n_live, 1)
        self.cword_idf = np.log(1 + (n_live - df + 0.5) / (df + 0.5))
        vals = self.cword_idf[np.asarray(rows, np.int64)]
        self.W_cword = sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.cword_index), M))
        self.W_cword_T = self.W_cword.T.tocsr()                 # chunk -> words
        self.W_ent = snn._W["entity"]
        self.W_ent_T = self.W_ent.T.tocsr()
        self.ent_df = np.asarray(snn.entity_df, float) / max(n_live, 1)
        self.ent_idf = snn._idf
        self.W_con = snn._W["concept"]
        self.W_con_T = self.W_con.T.tocsr()
        # ---- plastic state
        self.rows = defaultdict(dict)        # pre feature -> {post feature: stored value}
        self.scale = 1.0                     # true M = scale * stored
        self.n_f = defaultdict(int)
        self._post_cache = {}
        self.n_updates = 0

    # ------------------------------------------------------------ features
    def pre(self, text, act):
        """x_q as {("w"|"e"|"c"|"p", id): value}; act = the SNN's encode_query output
        (with the population code actually used)."""
        blocks = []
        ws = sorted(set(content_words(text)))
        if ws:
            blocks.append({("w", w): 1.0 / len(ws) for w in ws})
        for g, tag, k in (("entity", "e", None), ("concept", "c", None), ("population", "p", self.k_pre_pop)):
            if g not in act:
                continue
            idx, r = act[g]
            r = np.asarray(r, float)
            if k is not None and len(r) > k:
                top = np.argpartition(-r, k - 1)[:k]
                idx, r = np.asarray(idx)[top], r[top]
            s = r.sum()
            if s > 0:
                blocks.append({(tag, int(i)): float(v / s) for i, v in zip(idx, r) if v > 0})
        x = {}
        for b in blocks:
            for f, v in b.items():
                x[f] = x.get(f, 0.0) + v / len(blocks)
        return x

    def post(self, cid):
        """y_c as {("W"|"E"|"C", id): value}, each block L2-normalised (cached; fixed features)."""
        y = self._post_cache.get(cid)
        if y is not None:
            return y
        y = {}
        for tag, WT, keep in (("W", self.W_cword_T, self.cword_df < self.delta_df),
                              ("E", self.W_ent_T, self.ent_df < self.delta_df),
                              ("C", self.W_con_T, None)):
            row = WT.getrow(cid)
            idx, v = row.indices, row.data.astype(float)
            if tag == "E":
                v = v * self.ent_idf[idx]
            if keep is not None:
                m = keep[idx]
                idx, v = idx[m], v[m]
            n = np.linalg.norm(v)
            if n > 0:
                for i, val in zip(idx, v / n):
                    y[(tag, int(i))] = float(val)
        self._post_cache[cid] = y
        return y

    # -------------------------------------------------------------- update
    def update(self, x, rewards):
        pos = {c: r for c, r in rewards.items() if r > 0}
        neg = {c: -r for c, r in rewards.items() if r < 0}
        if not pos and not neg:
            return 0
        tgt = defaultdict(float)
        for d, sign in ((pos, 1.0), (neg, -self.lam_neg)):
            tot = sum(d.values())
            for c, r in d.items():
                for g, v in self.post(int(c)).items():
                    tgt[g] += sign * r * v / tot
        if not tgt:
            return 0
        post = sorted(tgt.items(), key=lambda kv: -abs(kv[1]))[:self.k_post]
        cap = self.m_max / self.scale
        changed = 0
        same = {"w": "W", "e": "E", "c": "C"}
        for f, xf in x.items():
            rho = 1.0 / math.sqrt(1 + self.n_f[f])
            self.n_f[f] += 1
            row = self.rows[f]
            for g, pg in post:
                if not self.self_assoc and same.get(f[0]) == g[0] and self._same_feature(f, g):
                    continue
                v = row.get(g, 0.0) + self.eta * rho * xf * pg / self.scale
                row[g] = min(cap, max(-cap, v))
                changed += 1
            if len(row) > self.row_budget or any(abs(v) * self.scale < self.eps for v in row.values()):
                keep = sorted(row.items(), key=lambda kv: -abs(kv[1]))[:self.row_budget]
                self.rows[f] = {g: v for g, v in keep if abs(v) * self.scale >= self.eps}
        self.scale *= (1.0 - self.lam_d)
        if self.scale < 1e-3:                               # fold the lazy decay back in
            for row in self.rows.values():
                for g in row:
                    row[g] *= self.scale
            self.scale = 1.0
        self.n_updates += 1
        return changed

    def _same_feature(self, f, g):
        if f[0] == "w":                                     # question word vs the same chunk word
            return self.cword_index.get(f[1]) == g[1]
        return f[1] == g[1]                                 # same entity / concept neuron

    # ------------------------------------------------------------- forward
    def current(self, x):
        """I_assoc over the address neurons (natural scale; multiply by g_a outside)."""
        a = defaultdict(float)
        for f, xf in x.items():
            row = self.rows.get(f)
            if row:
                for g, v in row.items():
                    a[g] += xf * v * self.scale
        I = np.zeros(self.snn.n_addr)
        if not a:
            return I
        top = sorted(a.items(), key=lambda kv: -abs(kv[1]))[:self.k_a]
        for tag, W in (("W", self.W_cword), ("E", self.W_ent), ("C", self.W_con)):
            sel = [(g[1], v) for g, v in top if g[0] == tag]
            if sel:
                idx = np.array([s[0] for s in sel]); val = np.array([s[1] for s in sel])
                I += np.asarray(W[idx].T @ val).ravel()
        return I

    # -------------------------------------------------------------- checks
    def nnz(self):
        return sum(len(r) for r in self.rows.values())

    def max_abs(self):
        return max((abs(v) * self.scale for r in self.rows.values() for v in r.values()), default=0.0)

    def max_row(self):
        return max((len(r) for r in self.rows.values()), default=0)
