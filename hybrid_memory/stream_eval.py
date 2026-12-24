"""
Prequential stream experiment on pooled LoCoMo (docs/PLAN_STREAM_LEARNING.md
section 6 and its addendum).

    python -m hybrid_memory.stream_eval time            # one run of each mechanism, timed
    python -m hybrid_memory.stream_eval pilot           # the 5-run pilot (5 orders x SNN seed 1)

Per run (start, mechanism, teacher, order, seed):
  build the system (pooled memory, chosen start); nothing learned
  checkpoint 0: measure H_q, H_conv, retention
  for each stream question, in order:
      answer it (BM25, dense, SNN -> RRF top 30 -> gte_mb rerank of the top 20)
      record its metrics (scored BEFORE it is learned from)
      reward from the teacher; update the enabled mechanism(s)
      every 100 questions and at the end: checkpoint (nothing learned from it)
Splits: tuning = conversations 0-2 (never used here); H_conv = conversation 9;
H_q = 15% of conversations 3-8 (seed 0, stratified); stream = the rest of 3-8;
retention = the first 150 stream questions of the order.
Mechanisms: a (none), b (word R-STDP), c (associations), d (population-code
adapter), e (c + d), e_w (e + adaptive SNN weight), f (dense adapter).
Teachers: gte3 / gte1 (z-scored gte_mb, -1 cap 3 / 1), oracle, minilm (old rule).
Starts: tuned (tuning/locomo.json pooled), weak (SNN_DEFAULTS), blank (tuned,
entity and concept gains 0).
Reranker scores: work/rr_cache_gte_mb.npz (read only) + live laptop scoring of
misses (results/stream/live_*.npz, logged; a run stops past 300 live pairs).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from . import bench_data
from .adaptive_fusion import AdaptiveWeight
from .assoc_layer import FeatureAssociation
from .fusion import rrf
from .hybrid_benchmark import RERANK_MAXLEN, snn_kwargs
from .learned_code import DenseAdapter, QueryCodeAdapter
from .learning import fresh_copy
from .live_cache import LiveCache
from .plastic_snn import PlasticSNN
from .rerank import BenchReranker
from .retrievers import bm25_for, dense_for, snn_for
from .reward import oracle_rewards, reranker_rewards

OUT = "results/stream"
ANSWER_DEPTH, FUSED_DEPTH, N_EACH, CHECK_EVERY, RETENTION = 20, 30, 50, 100, 150
DEFAULT_PARAMS = {
    "c": {"eta": 0.2, "g_a": 0.3, "delta_df": 0.02, "lam_d": 0.0, "lam_neg": 0.5},
    "d": {"eta": 0.05, "a_max": 2.0, "lam_neg": 0.5},
    "f": {"eta": 0.05, "a_max": 2.0, "lam_neg": 0.5},
    "b": {"word_gain": 0.1, "eta": 0.5},
    "fusion": {"w_snn_mult": 1.0},
}


# ------------------------------------------------------------------ shared state
class World:
    """Everything that is fixed across runs: data, splits, BM25, dense, the
    untouched SNNs per (start, seed), caches, BM25/dense lists."""

    def __init__(self):
        self.ds = bench_data.load("locomo")
        self.s = self.ds.settings["pooled"][0]
        self.tuned = json.load(open("tuning/locomo.json"))["pooled"]
        self.w = self.tuned["rrf_weights"]
        self.bm = bm25_for(self.ds, self.s, self.tuned["bm25_k1"], self.tuned["bm25_b"])
        self.de = dense_for(self.ds, self.s)
        self.texts = {int(c): self.ds.chunks[int(c)]["text"] for c in self.s.chunk_ids}
        self._snn, self._bl, self._dl = {}, {}, {}
        self.teacher_p = json.load(open("results/reranker_choice/teacher_final.json"))
        os.makedirs(OUT, exist_ok=True)
        self.gte = LiveCache(self.ds, "gte_mb", f"{OUT}/live_gte_mb.npz")
        self._mini = None
        conv = {i: self.s.conv[i] for i in self.s.q_index}
        rng = np.random.default_rng(0)
        self.h_q = []
        for cv in range(3, 9):
            qs = sorted(i for i in self.s.q_index if conv[i] == cv)
            self.h_q += sorted(rng.choice(qs, int(round(0.15 * len(qs))), replace=False).tolist())
        self.h_q = sorted(self.h_q)
        hq = set(self.h_q)
        self.h_conv = sorted(i for i in self.s.q_index if conv[i] == 9)
        self.stream = sorted(i for i in self.s.q_index if 3 <= conv[i] <= 8 and i not in hq)
        self.tune_stream = sorted(i for i in self.s.q_index if conv[i] in (0, 1))
        self.tune_held = sorted(i for i in self.s.q_index if conv[i] == 2)
        # within-conversation tuning split: 15% of conversations 0-2 held out (seed 0, stratified)
        rng = np.random.default_rng(0)
        self.tw_held = []
        for cv in range(0, 3):
            qs = sorted(i for i in self.s.q_index if conv[i] == cv)
            self.tw_held += sorted(rng.choice(qs, int(round(0.15 * len(qs))), replace=False).tolist())
        self.tw_held = sorted(self.tw_held)
        self.tw_stream = sorted(i for i in self.s.q_index if conv[i] <= 2 and i not in set(self.tw_held))

    def minilm(self):
        if self._mini is None:
            old = BenchReranker(self.ds.work, self.ds.chunks, self.ds.qs, max_length=RERANK_MAXLEN["locomo"]).scores
            self._mini = LiveCache(self.ds, "minilm6", f"{OUT}/live_minilm6.npz", preload=old)
        return self._mini

    def snn(self, start, seed):
        key = (start, seed)
        if key not in self._snn:
            kw = snn_kwargs(self.tuned)
            if start == "weak":
                kw = {}
            elif start == "blank":
                kw = dict(kw)
                kw["gains"] = {**kw["gains"], "entity": 0.0, "concept": 0.0}
            self._snn[key] = snn_for(self.ds, self.s, seed=seed, **kw)
        return self._snn[key]

    def bl(self, i):
        if i not in self._bl:
            self._bl[i] = [c for c, _ in self.bm.search(self.ds.qs[i]["question"], N_EACH)]
        return self._bl[i]

    def dl_static(self, i):
        if i not in self._dl:
            self._dl[i] = [c for c, _ in self.de.search(self.ds.Q[i], N_EACH)]
        return self._dl[i]


# ------------------------------------------------------------------ one system
class System:
    def __init__(self, world, start, seed, mech, params=None):
        p = {k: dict(v) for k, v in DEFAULT_PARAMS.items()}
        for k, v in (params or {}).items():
            p[k].update(v)
        self.W, self.mech, self.p = world, mech, p
        base = fresh_copy(world.snn(start, seed))
        assoc = adapter = None
        word = False
        if mech == "b":
            base.gains["word"], base.eta = p["b"]["word_gain"], p["b"]["eta"]
            word = True
        if mech in ("c", "e", "e_w"):
            assoc = FeatureAssociation(base, world.texts, **p["c"])
        if mech in ("d", "e", "e_w"):
            adapter = QueryCodeAdapter(base, **p["d"])
        self.snn = PlasticSNN(base, assoc, adapter, word_learning=word)
        self.dense_ad = DenseAdapter(world.de, **p["f"]) if mech == "f" else None
        self.adaptive = AdaptiveWeight(w0=world.w["snn"] * p["fusion"]["w_snn_mult"]) if mech == "e_w" else None

    def answer(self, i):
        W, ds = self.W, self.W.ds
        text, emb = ds.qs[i]["question"], ds.Q[i]
        bl = W.bl(i)
        if self.dense_ad is not None and self.dense_ad.active:
            dl = [c for c, _ in W.de.search(self.dense_ad.query(emb), N_EACH)]
        else:
            dl = W.dl_static(i)
        fired = self.snn.retrieve(text, emb, top_k=N_EACH)
        sl = [c for c, _ in fired]
        w_snn = self.adaptive.weight() if self.adaptive is not None else W.w["snn"] * self.p["fusion"]["w_snn_mult"]
        fused = [c for c, _ in rrf([bl, dl, sl], weights=[W.w["bm25"], W.w["dense"], w_snn], top=FUSED_DEPTH)]
        W.gte.ensure([(i, int(c)) for c in fused[:ANSWER_DEPTH]], q=i)
        final = sorted(fused[:ANSWER_DEPTH], key=lambda c: (-W.gte.scores[(i, int(c))], c))
        g = W.s.gold[i]
        rec = lambda L, k: len(g & set(L[:k])) / len(g)
        m = {"snn_r10": rec(sl, 10), "fused_r10": rec(fused, 10), "fused_r20": rec(fused, 20), "fused_r30": rec(fused, 30),
             "hit1": float(final[0] in g) if final else 0.0, "r5": rec(final, 5), "r10": rec(final, 10)}
        return m, {"sl": sl, "dl": dl, "fused": fused, "fired": fired}

    def rewards(self, i, lists, teacher):
        W = self.W
        g = W.s.gold[i]
        if teacher == "oracle":
            return oracle_rewards(g, lists["sl"])
        judge = list(dict.fromkeys(lists["fused"] + lists["sl"][:10]))
        if teacher == "minilm":
            mc = W.minilm()
            mc.ensure([(i, int(c)) for c in judge], q=i)
            return reranker_rewards({c: mc.scores[(i, int(c))] for c in judge}, lists["sl"])
        cap = {"gte3": 3, "gte1": 1}[teacher]
        W.gte.ensure([(i, int(c)) for c in judge], q=i)
        p = W.teacher_p
        raw = np.array([W.gte.scores[(i, int(c))] for c in judge])
        z = (raw - raw.mean()) / (raw.std() + 1e-9)
        pos = (z > p["t_pos"]) & (raw > p["floor"])
        snn10 = set(lists["sl"][:10])
        cand = [j for j, c in enumerate(judge) if c in snn10 and z[j] < p["t_neg"] and not pos[j]]
        cand = sorted(cand, key=lambda j: (z[j], judge[j]))[:cap]
        out = {int(judge[j]): 1 for j in np.flatnonzero(pos)}
        out.update({int(judge[j]): -1 for j in cand})
        return out

    def learn(self, i, lists, rewards):
        if self.mech == "a" or not rewards:
            return
        ds = self.W.ds
        if self.mech == "f":
            self.dense_ad.update(ds.Q[i], rewards)
            return
        # the plastic SNN's last retrieve must be this question's (answer() just did it)
        self.snn.feedback(ds.qs[i]["question"], ds.Q[i], lists["fired"], rewards)
        if self.adaptive is not None:
            self.adaptive.update(rewards, lists["sl"], lists["dl"])

    def measure(self, qidx):
        rows = [self.answer(i)[0] for i in qidx]
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}, rows

    def stats(self):
        out = {}
        if self.snn.assoc is not None:
            a = self.snn.assoc
            out.update(m_nnz=a.nnz(), m_max_abs=a.max_abs(), m_max_row=a.max_row())
        if self.snn.adapter is not None:
            ad = self.snn.adapter
            out.update(a_frob=ad.frob(), f_max_over_mean=float(ad.f.max() / ad.f.mean()))
        if self.dense_ad is not None:
            out.update(a_frob=self.dense_ad.frob())
        if self.adaptive is not None:
            out.update(w_snn=self.adaptive.weight())
        return out


# ------------------------------------------------------------------ one run
def run(world, start, mech, teacher, order, seed, params=None, mode="main", save=True):
    label = f"{start}|{mech}|{teacher}|o{order}|s{seed}" + ("" if mode == "main" else f"|{mode}")
    world.gte.new_run(label)
    if world._mini is not None:
        world._mini.new_run(label)
    t0 = time.time()
    sysm = System(world, start, seed, mech, params)
    rng = np.random.default_rng(1000 + order)
    if mode == "main":
        stream = rng.permutation(world.stream).tolist()
        sets = {"H_q": world.h_q, "H_conv": world.h_conv, "retention": stream[:RETENTION]}
    elif mode == "tune_w":                                    # tuning within conversations 0-2
        stream = rng.permutation(world.tw_stream).tolist()
        sets = {"held": world.tw_held}
    else:                                                     # tuning: conversations 0-1 -> 2
        stream = rng.permutation(world.tune_stream).tolist()
        sets = {"held": world.tune_held}
    checkpoints, preq, err = [], [], np.zeros(5)

    def checkpoint(t):
        cp = {"t": t, **sysm.stats()}
        for name, qs in sets.items():
            m, rows = sysm.measure(qs)
            cp[name] = m
            cp[name + "_perq"] = {str(q): r for q, r in zip(qs, rows)} if t == len(stream) else None
        checkpoints.append(cp)

    checkpoint(0)
    for t, i in enumerate(stream):
        m, lists = sysm.answer(i)
        preq.append({"q": int(i), **m})
        if mech != "a":
            rw = sysm.rewards(i, lists, teacher)
            g = world.s.gold[i]
            pos = [c for c, r in rw.items() if r > 0]
            neg = [c for c, r in rw.items() if r < 0]
            err += (len(pos), sum(c not in g for c in pos), len(neg), sum(c in g for c in neg),
                    sum(c in g for c in pos))
            sysm.learn(i, lists, rw)
        if (t + 1) % CHECK_EVERY == 0 or t + 1 == len(stream):
            if mech == "a":                                   # nothing changes: reuse checkpoint 0
                cp = dict(checkpoints[0]); cp["t"] = t + 1
                if t + 1 == len(stream):
                    for name, qs in sets.items():
                        cp[name + "_perq"] = {str(q): r for q, r in zip(qs, sysm.measure(qs)[1])}
                checkpoints.append(cp)
            else:
                checkpoint(t + 1)
    res = {"label": label, "start": start, "mech": mech, "teacher": teacher, "order": order, "seed": seed,
           "mode": mode, "params": sysm.p, "n_stream": len(stream), "checkpoints": checkpoints,
           "prequential": preq, "seconds": time.time() - t0,
           "rewards": {"plus": int(err[0]), "wrong_plus": int(err[1]), "minus": int(err[2]),
                       "wrong_minus": int(err[3]), "correct_plus": int(err[4])},
           "live_misses": {"gte_mb": world.gte.n_live,
                           "minilm6": world._mini.n_live if world._mini is not None else 0}}
    world.gte.save()
    if world._mini is not None:
        world._mini.save()
    if not save:
        res["system"] = sysm
    if save:
        os.makedirs(f"{OUT}/runs", exist_ok=True)
        json.dump(res, open(f"{OUT}/runs/{label.replace('|', '__')}.json", "w"))
    return res


PILOT = ([("tuned", "a", "none")] +
         [("tuned", m, t) for m in ("b", "c", "d", "e", "f") for t in ("gte3", "gte1", "oracle")] +
         [("tuned", m, "minilm") for m in ("b", "e")] +
         [("tuned", "e_w", t) for t in ("gte3", "oracle")] +
         [(st, "a", "none") for st in ("blank", "weak")] +
         [(st, "e", t) for st in ("blank", "weak") for t in ("gte3", "oracle")])


def main(cmd):
    world = World()
    params = json.load(open("tuning/locomo_stream.json"))["params"] if os.path.exists("tuning/locomo_stream.json") else None
    if cmd == "time":
        for st, m, t in (("tuned", "a", "none"), ("tuned", "b", "gte3"), ("tuned", "c", "gte3"),
                         ("tuned", "d", "gte3"), ("tuned", "e", "gte3"), ("tuned", "f", "gte3"),
                         ("tuned", "e", "minilm")):
            r = run(world, st, m, t, order=1, seed=1, params=params, save=False)
            last = r["checkpoints"][-1]
            print(f"{st}/{m}/{t}: {r['seconds']:.0f}s, live misses {r['live_misses']}, rewards {r['rewards']}, "
                  f"H_q fused_r30 {r['checkpoints'][0]['H_q']['fused_r30']:.3f} -> {last['H_q']['fused_r30']:.3f}",
                  flush=True)
        return
    if cmd == "pilot":
        if params is None:
            raise SystemExit("run stream_tune first (tuning/locomo_stream.json)")
        done = set(os.listdir(f"{OUT}/runs")) if os.path.exists(f"{OUT}/runs") else set()
        for st, m, t in PILOT:
            for k in range(1, 6):
                lab = f"{st}__{m}__{t}__o{k}__s1.json"
                if lab in done:
                    continue
                r = run(world, st, m, t, order=k, seed=1, params=params)
                last = r["checkpoints"][-1]
                print(f"{r['label']}: {r['seconds']:.0f}s misses {r['live_misses']} | H_q fused_r30 "
                      f"{r['checkpoints'][0]['H_q']['fused_r30']:.3f} -> {last['H_q']['fused_r30']:.3f} "
                      f"hit1 {r['checkpoints'][0]['H_q']['hit1']:.3f} -> {last['H_q']['hit1']:.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
