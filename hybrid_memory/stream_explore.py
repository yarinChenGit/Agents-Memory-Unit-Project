"""
Teacher exploration: the teacher also grades chunks outside the merged list.

    python -m hybrid_memory.stream_explore check     # re-run (a), order 1; must equal the saved confirmation run
    python -m hybrid_memory.stream_explore run       # (b) and (d), orders 1-5, resumable
    python -m hybrid_memory.stream_explore report    # paired tests -> results/stream/explore_summary.json
    python -m hybrid_memory.stream_explore count_c   # pairs that (c) would need; scores nothing

Setup as in stream_confirm: same stream, orders 1-5, SNN seed 1, re-tuned (e)
settings, SNN weight x2, tests on H_q and H_conv at the end of the stream.
The answer path is unchanged: gte_mb reranks the fused top 20.

  a  gte3, judged set = fused top 30 + SNN top 10 (saved run: confirm/e_x2)
  b  a's rewards, plus +1 for explored chunks that pass the same rule
  c  20 random chunks per question: NOT run, only counted
  d  oracle on exactly the chunks (b) can see. (The confirmation's oracle,
     e_x2o, rewards every gold chunk wherever it is, so it already explores.)

Explored chunks: ranks 21-100 of BM25, dense and the current (learned) SNN,
minus the judged set, cached gte_mb scores only (uncached ones are skipped and
counted; exploration never scores live).
  - z uses the mean and std of the ORDINARY judged set, so a's rewards do not
    change; chosen on tuning questions (conversations 0-2).
  - An explored chunk can only get +1: the -1 rule is for the SNN's top 10,
    which is always in the ordinary judged set.
Uncached pairs of the ordinary path are scored live within the total budget
(live_budget.py). The stream's own metrics and the retention set are not
measured here, which saves time and live pairs.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from .fusion import rrf
from .reward import oracle_rewards
from .rr_choice import _paired_p
from .stream_confirm import MET, SETS, boot, conditions
from .stream_eval import FUSED_DEPTH, N_EACH, System, World

CONF, OUT, SUMMARY = "results/stream/confirm", "results/stream/explore", "results/stream/explore_summary.json"
LO, HI = 20, 100                                        # ranks 21-100
N_RANDOM = 20


class Explorer:
    def __init__(self, w):
        self.w, self.deep = w, {}

    def lists(self, sysm, i):
        """System.answer's lists without the rerank, plus the explored chunks"""
        W, text, emb = self.w, self.w.ds.qs[i]["question"], self.w.ds.Q[i]
        fired = sysm.snn.retrieve(text, emb, top_k=HI)
        sl100 = [c for c, _ in fired]
        bl, dl, sl = W.bl(i), W.dl_static(i), sl100[:N_EACH]
        fused = [c for c, _ in rrf([bl, dl, sl], weights=[W.w["bm25"], W.w["dense"],
                                                        W.w["snn"] * sysm.p["fusion"]["w_snn_mult"]], top=FUSED_DEPTH)]
        if i not in self.deep:
            self.deep[i] = ([int(c) for c, _ in W.bm.search(text, HI)][LO:] +
                            [int(c) for c, _ in W.de.search(emb, HI)][LO:])
        judge = list(dict.fromkeys(fused + sl[:10]))
        js = set(judge)
        pool = [c for c in dict.fromkeys(self.deep[i] + sl100[LO:]) if c not in js]
        cached = [c for c in pool if (i, c) in W.gte.scores]
        return {"sl": sl, "dl": dl, "fused": fused, "fired": fired[:N_EACH]}, judge, cached, len(pool) - len(cached)

    def explored_plus(self, i, judge, cached):
        S, p = self.w.gte.scores, self.w.teacher_p
        raw = np.array([S[(i, int(c))] for c in judge])
        m, sd = raw.mean(), raw.std() + 1e-9
        return [c for c in cached if (S[(i, c)] - m) / sd > p["t_pos"] and S[(i, c)] > p["floor"]]


def one_run(w, ex, cond, order, base_lists):
    _, _, params = conditions()["e_x2"]
    label = f"explore|{cond}|o{order}"
    w.gte.new_run(label)
    t0 = time.time()
    sysm = System(w, "tuned", 1, "e", params)
    c = dict.fromkeys(("plus", "wrong_plus", "minus", "wrong_minus", "explored", "uncached_skipped", "explored_plus",
                       "explored_wrong_plus", "explored_gold", "q_with_explored_plus"), 0)
    for i in np.random.default_rng(1000 + order).permutation(w.stream).tolist():
        L, judge, cached, skipped = ex.lists(sysm, i)
        g = w.s.gold[i]
        if cond == "d":
            seen = set(judge) | set(cached)
            rw = oracle_rewards(g & seen, L["sl"])
            new = [x for x in cached if x in g]
        else:
            rw = sysm.rewards(i, L, "gte3")
            new = ex.explored_plus(i, judge, cached) if cond == "b" else []
            rw.update({x: 1 for x in new})
        pos, neg = [x for x, r in rw.items() if r > 0], [x for x, r in rw.items() if r < 0]
        for k, v in (("plus", len(pos)), ("wrong_plus", sum(x not in g for x in pos)), ("minus", len(neg)),
                     ("wrong_minus", sum(x in g for x in neg)), ("explored", len(cached)), ("uncached_skipped", skipped),
                     ("explored_plus", len(new)), ("explored_wrong_plus", sum(x not in g for x in new)),
                     ("explored_gold", len(g & set(cached))), ("q_with_explored_plus", bool(new))):
            c[k] += int(v)
        sysm.learn(i, L, rw)
    res = {"label": label, "params": sysm.p, "order": order, "rewards": c, "perq": {}, "new_gold": {}}
    for s, qs in (("H_q", w.h_q), ("H_conv", w.h_conv)):
        res["perq"][s], res["new_gold"][s] = {}, 0
        for i in qs:
            m, L = sysm.answer(i)
            res["perq"][s][str(i)] = m
            sl0, f0 = base_lists[i]
            res["new_gold"][s] += len((w.s.gold[i] & set(L["sl"][:10])) - sl0 - f0)
    res.update(seconds=time.time() - t0, live=w.gte.n_live)
    return res


def setup():
    w = World()
    base, bl = System(w, "tuned", 1, "a"), {}
    for i in w.h_q + w.h_conv:
        _, L = base.answer(i)
        bl[i] = (set(L["sl"][:10]), set(L["fused"][:20]))
    return w, Explorer(w), bl


def check():
    w, ex, bl = setup()
    r = one_run(w, ex, "a", 1, bl)
    old = json.load(open(f"{CONF}/e_x2__o1.json"))
    for s in SETS:
        assert r["perq"][s] == old["checkpoints"][-1][s + "_perq"], f"{s}: per-question metrics differ"
    assert r["new_gold"] == old["new_gold_outside_base_fused20"]
    assert {k: r["rewards"][k] for k in ("plus", "wrong_plus", "minus", "wrong_minus")} == \
           {k: old["rewards"][k] for k in ("plus", "wrong_plus", "minus", "wrong_minus")}
    print(f"check OK: identical to {CONF}/e_x2__o1.json; {r['seconds']:.0f}s, live pairs {r['live']}")


def run_all():
    os.makedirs(OUT, exist_ok=True)
    w, ex, bl = setup()
    for o in range(1, 6):
        for cond in ("b", "d"):
            f = f"{OUT}/{cond}__o{o}.json"
            if os.path.exists(f):
                continue
            r = one_run(w, ex, cond, o, bl)
            json.dump(r, open(f, "w"))
            avg = {s: [round(float(np.mean([m[k] for m in r["perq"][s].values()])), 3) for k in ("fused_r20", "hit1")]
                   for s in SETS}
            print(f"{cond} o{o}: {r['seconds']:.0f}s live {r['live']} (total {w.gte.budget.used()}/{w.gte.budget.limit}) "
                  f"[R@20, hit1] {avg} new {r['new_gold']} rewards {r['rewards']}", flush=True)


def report():
    def conf(n):
        return [json.load(open(f"{CONF}/{n}__o{o}.json")) for o in range(1, 6)]
    P, new, rew = {}, {}, {}
    for n, f in (("ref", "ref"), ("a", "e_x2"), ("oracle_all", "e_x2o")):
        R = conf(f)
        P[n] = {s: [r["checkpoints"][-1][s + "_perq"] for r in R] for s in SETS}
        new[n] = {s: [r["new_gold_outside_base_fused20"][s] for r in R] for s in SETS}
        rew[n] = [r["rewards"] for r in R]
    for n in ("b", "d"):
        R = [json.load(open(f"{OUT}/{n}__o{o}.json")) for o in range(1, 6)]
        P[n] = {s: [r["perq"][s] for r in R] for s in SETS}
        new[n] = {s: [r["new_gold"][s] for r in R] for s in SETS}
        rew[n] = [r["rewards"] for r in R]
    out = {"new_gold_per_run": {n: {s: float(np.mean(v[s])) for s in SETS} for n, v in new.items()},
           "rewards_sum_5_orders": {n: {k: sum(r[k] for r in v) for k in v[0]} for n, v in rew.items()},
           "abs": {n: {s: {m: float(np.mean([x[m] for r in P[n][s] for x in r.values()])) for m in MET} for s in SETS}
                   for n in P}, "tests": {}}
    for A, B in (("a", "ref"), ("b", "ref"), ("d", "ref"), ("b", "a"), ("d", "a"), ("d", "oracle_all")):
        for s in SETS:
            for m in MET:
                d = np.mean([[P[A][s][k][q][m] - P[B][s][k][q][m] for q in sorted(P[B][s][k])] for k in range(5)], axis=0)
                lo, hi = boot(d)
                p = _paired_p(d, np.zeros_like(d))
                out["tests"][f"{A}-{B}|{s}|{m}"] = {"delta": float(d.mean()), "lo": lo, "hi": hi, "p": p,
                                                    "sig": bool((lo > 0 or hi < 0) and p < 0.05)}
    json.dump(out, open(SUMMARY, "w"), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("abs", "new_gold_per_run", "rewards_sum_5_orders")}, indent=1))
    for k, v in out["tests"].items():
        print(f"{k:28s} {v['delta']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] p {v['p']:.4f}{' SIG' if v['sig'] else ''}")


def count_c():
    w = World()
    ids = np.array(sorted(int(c) for c in w.s.chunk_ids))

    def draw(seed):
        return {(i, int(c)) for i in w.stream
                for c in np.random.default_rng([seed, i]).choice(ids, N_RANDOM, replace=False)}
    one, five = draw(0), set().union(*(draw(o) for o in range(1, 6)))
    for n, k in (("same 20 per question in every order", one), ("new draw in each of 5 orders", five)):
        print(f"{n}: {len(k):,} pairs, {len(k - w.gte.scores.keys()):,} not cached, "
              f"{sum(c in w.s.gold[i] for i, c in k)} of them right chunks")


if __name__ == "__main__":
    {"check": check, "run": run_all, "report": report, "count_c": count_c}[sys.argv[1]]()
