"""
Learning experiment: the proposed system (BM25 + dense + SNN, RRF, reranker)
with reward-modulated STDP on the word -> address synapses.

    python -m hybrid_memory.learning limit_small
    python -m hybrid_memory.learning locomo
    python -m hybrid_memory.learning limit
  options: seeds=3

Protocol (no leakage)
  feedback half A, test half B
    LoCoMo : pooled memory; A = questions of conversations 1-3, B = 4-10
             (with one memory per conversation, feedback on 1-3 could not
             reach the memories of 4-10 at all)
    LIMIT  : A / B = the two random halves of the 800 report queries
             (split.json, seed 1); the 200 tuning queries are not used
  1. measure A and B; 2. one pass over A with query(..., learn=True), one
  question after the other, reward from the reranker only; 3. measure again.
  The same from a fresh memory with the ORACLE reward (gold labels) = upper
  bound, clearly labelled. Reward errors: +1 on a non-evidence chunk, -1 on an
  evidence chunk.
  LIMIT paraphrase test: feedback on the A queries as written ("Who likes X?"),
  test on rewordings of the same A queries ("Which people like X?", "Who is
  fond of X?"), embedded with the same model. Measured before reranking
  (SNN alone and the fused list), since the reranker cache holds only the
  original wording.
Writes results/<dataset>_learning.json.
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
import time

import numpy as np

from . import bench_data
from .bench_data import metrics, metric_names
from .fusion import rrf
from .rerank import BenchReranker
from .retrievers import bm25_for, dense_for, snn_for
from .reward import oracle_rewards, reranker_rewards, reward_errors
from .hybrid_benchmark import RERANK_MAXLEN, snn_kwargs

_BUILT = {}            # shared, read-only retrievers and untouched SNNs (see System)


def fresh_copy(snn):
    """A copy of an untouched SNN that can learn without affecting the
    original: the large fixed synapse matrices (entity, concept, population)
    are shared, everything learning or retrieval settings change is copied."""
    from collections import defaultdict
    snn._compile() if snn._dirty else None
    m = copy.copy(snn)
    m._plastic = defaultdict(float, snn._plastic)
    m.word_index = dict(snn.word_index)
    m.gains = dict(snn.gains)
    m.live = snn.live.copy()
    m._W = dict(snn._W)                    # the "word" entry is rebuilt by _compile_plastic
    m._plastic_dirty = True
    return m

PARAPHRASES = (("Which people like {x}?", "which"), ("Who is fond of {x}?", "fond"))


def paraphrase_set(ds, qidx):
    """{template tag: (texts, embeddings)}; embeddings cached in the work folder."""
    path = f"{ds.work}/paraphrases.json"
    epath = f"{ds.work}/paraphrases_emb.f32"
    want = []
    for i in qidx:
        m = re.match(r"Who likes (.+)\?$", ds.qs[i]["question"])
        x = m.group(1) if m else ds.qs[i]["question"]
        for tpl, tag in PARAPHRASES:
            want.append({"q": i, "tag": tag, "text": tpl.format(x=x)})
    if os.path.exists(path) and os.path.exists(epath) and json.load(open(path)) == want:
        E = np.fromfile(epath, dtype=np.float32).reshape(len(want), -1)
    else:
        from sentence_transformers import SentenceTransformer
        print(f"embedding {len(want)} paraphrases with BGE-large ...", flush=True)
        model = SentenceTransformer("BAAI/bge-large-en-v1.5")
        E = model.encode(["Represent this sentence for searching relevant passages: " + w["text"]
                          for w in want], batch_size=16, normalize_embeddings=True).astype(np.float32)
        json.dump(want, open(path, "w"))
        E.tofile(epath)
    out = {}
    for tag in (t for _, t in PARAPHRASES):
        sel = [j for j, w in enumerate(want) if w["tag"] == tag]
        out[tag] = ([want[j]["q"] for j in sel], [want[j]["text"] for j in sel], E[sel])
    return out


class System:
    """The proposed system on one benchmark memory, with the benchmark's
    cached reranker scores (keyed by question index)."""

    def __init__(self, ds, s, tuned, seed, rr, count=None):
        """count: None = score missing reranker pairs; a set = do not score them,
        record them in the set and treat them as irrelevant (estimate only)."""
        self.ds, self.s, self.t, self.rr, self.count = ds, s, tuned, rr, count
        # BM25 and dense never change: build once and share. The SNN learns:
        # build once per seed, and give every System its own fresh copy.
        key = (ds.work, s.name, json.dumps(tuned, sort_keys=True))
        if key not in _BUILT:
            _BUILT[key] = {"bm": bm25_for(ds, s, tuned["bm25_k1"], tuned["bm25_b"]),
                           "de": dense_for(ds, s), "snn": {}}
        b = _BUILT[key]
        if seed not in b["snn"]:
            b["snn"][seed] = snn_for(ds, s, seed=seed, **snn_kwargs(tuned))
        self.bm, self.de = b["bm"], b["de"]
        self.snn = fresh_copy(b["snn"][seed])
        self._base = {}

    def lists(self, i, text=None, emb=None):
        ds, w = self.ds, self.t["rrf_weights"]
        text = ds.qs[i]["question"] if text is None else text
        emb = ds.Q[i] if emb is None else emb
        key = (i, text)
        if key not in self._base:
            self._base[key] = ([c for c, _ in self.bm.search(text, ds.n_each)],
                               [c for c, _ in self.de.search(emb, ds.n_each)])
        bl, dl = self._base[key]
        fired = self.snn.retrieve(text, emb, top_k=ds.n_each)
        sl = [c for c, _ in fired]
        fused = [c for c, _ in rrf([bl, dl, sl], weights=[w["bm25"], w["dense"], w["snn"]],
                                   top=ds.rerank_depth)]
        return sl, fused, fired

    def _ensure(self, keys):
        if self.count is None:
            self.rr.ensure(keys)
        else:
            self.count.update(k for k in keys if k not in self.rr.scores)

    def _score(self, i, c):
        s = self.rr.scores.get((i, c))
        return -1e9 if s is None else s

    def measure(self, qidx, rerank=True, texts=None, embs=None):
        ks, rows = self.ds.ks, {"SNN all groups": [], "system (fused, before rerank)": []}
        if rerank:
            rows["system + rerank"] = []
            self._ensure([(i, c) for i in qidx for c in self.lists(i)[1]])
        for j, i in enumerate(qidx):
            sl, fused, _ = self.lists(i, None if texts is None else texts[j], None if embs is None else embs[j])
            g = self.s.gold[i]
            rows["SNN all groups"].append(metrics(sl, g, ks))
            rows["system (fused, before rerank)"].append(metrics(fused, g, ks))
            if rerank:
                order = sorted(fused, key=lambda c: (-self._score(i, c), c))
                rows["system + rerank"].append(metrics(order, g, ks))
        return {k: {m: float(np.mean([r[m] for r in v])) for m in metric_names(ks)} for k, v in rows.items()}

    def learn(self, qidx, oracle=False, rp=None):
        """One pass over qidx, in order. Returns reward error counts."""
        rp = rp or {}
        err = np.zeros(4, int)
        changed = 0
        for i in qidx:
            text = self.ds.qs[i]["question"]
            sl, fused, fired = self.lists(i)
            judge = list(dict.fromkeys(fused + sl[:10]))
            self._ensure([(i, c) for c in judge])
            if oracle:
                rewards = oracle_rewards(self.s.gold[i], sl)
            else:
                rewards = reranker_rewards({c: self._score(i, c) for c in judge}, sl, **rp)
            err += reward_errors(rewards, self.s.gold[i])
            changed += self.snn.feedback(text, fired, rewards)
        return {"wrong_plus": int(err[0]), "wrong_minus": int(err[1]), "n_plus": int(err[2]),
                "n_minus": int(err[3]), "synapses_changed": int(changed),
                "wrong_plus_rate": float(err[0] / max(err[2], 1)),
                "wrong_minus_rate": float(err[1] / max(err[3], 1))}


def _setting(ds, name, tuned_all):
    if name == "locomo":
        return ds.settings["pooled"][0], tuned_all["pooled"]
    return ds.settings["limit"][0], tuned_all["limit"]


def tune(name, seed=1, count=None):
    """Choose the word gain and eta of R-STDP on TUNING questions only: the
    tuning questions are split in half (seed 2); feedback (reranker reward)
    on one half A', measure both halves before and after. Criterion: mean of
    A' and B' after learning, of the fused list's recall at the reranker
    depth (recall@2 on limit-small). Word gain 0 = no learning."""
    ds = bench_data.load(name)
    s, tuned = _setting(ds, name, json.load(open(f"tuning/{name}.json")))
    tq = np.random.default_rng(2).permutation([i for i in s.q_index if s.split[i] == "tune"])
    A2, B2 = sorted(tq[:len(tq) // 2].tolist()), sorted(tq[len(tq) // 2:].tolist())
    k = {"locomo": "recall@30", "limit_small": "recall@2", "limit": "recall@100"}[name]
    kk = int(k.split("@")[1])
    ds_ks = ds.ks
    ds.ks = tuple(sorted(set(ds.ks) | {kk}))
    rr = BenchReranker(ds.work, ds.chunks, ds.qs, max_length=RERANK_MAXLEN[name])
    print(f"learning tuning on {len(A2)} + {len(B2)} tuning questions; criterion {k} of the fused list")
    scores = {}
    for g in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0):
        for eta in ((0.5,) if g == 0 else (0.5, 0.1, 0.02)):
            sysm = System(ds, s, tuned, seed, rr, count)
            sysm.snn.gains["word"], sysm.snn.eta = g, eta
            b = (sysm.measure(A2, rerank=False)["system (fused, before rerank)"][k],
                 sysm.measure(B2, rerank=False)["system (fused, before rerank)"][k])
            if g > 0:
                sysm.learn(A2)
            a = (sysm.measure(A2, rerank=False)["system (fused, before rerank)"][k],
                 sysm.measure(B2, rerank=False)["system (fused, before rerank)"][k])
            scores[(g, eta)] = (a[0] + a[1]) / 2
            print(f"  word gain {g:5.2f} eta {eta:4.2f}: A' {b[0]:.3f} -> {a[0]:.3f}   "
                  f"B' {b[1]:.3f} -> {a[1]:.3f}", flush=True)
    rr.flush()
    g, eta = max(scores, key=lambda x: (round(scores[x], 6), -x[0]))
    ds.ks = ds_ks
    if count is not None:
        print(f"  (count mode) tuning would choose word gain {g}, eta {eta}")
        return g, eta
    json.dump({"word_gain": g, "eta": eta, "criterion": k, "scores": {f"{a}|{b}": v for (a, b), v in scores.items()}},
              open(f"tuning/{name}_learning.json", "w"), indent=1)
    print(f"  -> word gain {g}, eta {eta}  (saved tuning/{name}_learning.json)")


def main(name, seeds=3, word_gain=None, eta=None, count=None):
    ds = bench_data.load(name)
    tuned_all = json.load(open(f"tuning/{name}.json"))
    lt = json.load(open(f"tuning/{name}_learning.json")) if os.path.exists(f"tuning/{name}_learning.json") else None
    if word_gain is not None:                      # explicit override (reported as such)
        lt = {"word_gain": word_gain, "eta": eta if eta is not None else (lt or {}).get("eta", 0.5)}
    if name == "locomo":
        s = ds.settings["pooled"][0]
        tuned = tuned_all["pooled"]
        A = [i for i in s.q_index if s.conv[i] < bench_data.TUNING_CONVS]
        B = [i for i in s.q_index if s.conv[i] >= bench_data.TUNING_CONVS]
    else:
        s = ds.settings["limit"][0]
        tuned = tuned_all["limit"]
        A, B = s.learn_A, s.learn_B
    rr = BenchReranker(ds.work, ds.chunks, ds.qs, max_length=RERANK_MAXLEN[name])
    para = paraphrase_set(ds, A) if name != "locomo" else None
    out = {"A": len(A), "B": len(B), "seeds": seeds, "runs": []}
    t0 = time.time()
    for seed in range(1, seeds + 1):
        for oracle in (False, True):
            sysm = System(ds, s, tuned, seed, rr, count)
            if lt is not None:
                sysm.snn.gains["word"], sysm.snn.eta = lt["word_gain"], lt["eta"]
            run = {"seed": seed, "reward": "oracle (gold labels, upper bound)" if oracle else "reranker",
                   "word_gain": sysm.snn.gains["word"], "eta": sysm.snn.eta}
            run["before"] = {"A": sysm.measure(A), "B": sysm.measure(B)}
            if para:
                run["before"]["A paraphrased"] = {tag: sysm.measure(q, rerank=False, texts=t, embs=e)
                                                  for tag, (q, t, e) in para.items()}
            run["learning"] = sysm.learn(A, oracle=oracle)
            run["after"] = {"A": sysm.measure(A), "B": sysm.measure(B)}
            if para:
                run["after"]["A paraphrased"] = {tag: sysm.measure(q, rerank=False, texts=t, embs=e)
                                                 for tag, (q, t, e) in para.items()}
            out["runs"].append(run)
            ks = metric_names(ds.ks)
            print(f"\nseed {seed}, reward = {run['reward']}  [{time.time() - t0:.0f}s]")
            for part in ("A", "B"):
                for meth in run["before"][part]:
                    b, a = run["before"][part][meth], run["after"][part][meth]
                    print(f"  {part} {meth:32s} " + "  ".join(f"{m} {b[m]:.3f} -> {a[m]:.3f}" for m in ks))
            if para:
                for tag in run["before"]["A paraphrased"]:
                    for meth in run["before"]["A paraphrased"][tag]:
                        b, a = run["before"]["A paraphrased"][tag][meth], run["after"]["A paraphrased"][tag][meth]
                        print(f"  A paraphrase '{tag}' {meth:22s} "
                              + "  ".join(f"{m} {b[m]:.3f} -> {a[m]:.3f}" for m in ks))
            L = run["learning"]
            print(f"  rewards: {L['n_plus']} x +1 ({L['wrong_plus']} on non-evidence, "
                  f"{L['wrong_plus_rate']:.1%}), {L['n_minus']} x -1 ({L['wrong_minus']} on evidence, "
                  f"{L['wrong_minus_rate']:.1%}); {L['synapses_changed']} synapse updates")
    rr.flush()
    if count is not None:
        return
    os.makedirs("results", exist_ok=True)
    tag = "" if word_gain is None else f"_wg{word_gain:g}_eta{lt['eta']:g}"
    json.dump(out, open(f"results/{name}_learning{tag}.json", "w"), indent=1)
    print(f"\nsaved results/{name}_learning{tag}.json")


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    if "count" in sys.argv[2:]:
        # estimate of the reranker pairs the learning test needs (nothing is scored or saved)
        import time as _t
        t0 = _t.time()
        tune_set, main_set = set(), set()
        if "word_gain" in opts:                    # count one given setting, skip the tuning grid
            g, e = float(opts["word_gain"]), float(opts.get("eta", 0.5))
        else:
            g, e = tune(sys.argv[1], count=tune_set)
        main(sys.argv[1], seeds=int(opts.get("seeds", 3)), word_gain=g, eta=e, count=main_set)
        n = len(tune_set | main_set)
        print(f"\nCOUNT: learning tune needs {len(tune_set):,} new pairs, the learning runs "
              f"{len(main_set - tune_set):,} more; total {n:,} new reranker pairs "
              f"(about {n / 45 / 60:.0f} min on the laptop at ~45 pairs/s). [{_t.time() - t0:.0f}s]")
    elif "tune" in sys.argv[2:]:
        tune(sys.argv[1])
    else:
        main(sys.argv[1], seeds=int(opts.get("seeds", 3)),
             word_gain=float(opts["word_gain"]) if "word_gain" in opts else None,
             eta=float(opts["eta"]) if "eta" in opts else None)
