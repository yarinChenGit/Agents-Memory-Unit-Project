"""
Trace one question through the whole memory unit, with the real numbers.

Usage (cmd, from the project folder):
    python -m hybrid_memory.trace limit 17
    python -m hybrid_memory.trace limit_small 5
    python -m hybrid_memory.trace locomo 600                    (memory = the question's conversation)
    python -m hybrid_memory.trace locomo 600 setting=pooled     (memory = all 5,882 turns)
  options: seed=1 (the SNN's random seed; the benchmark used 1, 2, 3)   top=10 (rows shown)

What it prints, in pipeline order:
  1. the question, its gold chunks, and the settings (from tuning/<dataset>.json)
  2. the feature neurons the question activates, per group, with their rates
  3. the address neurons with the largest input current: the current split by group
     (after the per-group normalisation and gains, exactly as input_current computes it),
     the normalised current, the first-spike time, and whether the neuron fired, was
     silent (below theta) or was stopped by the global inhibition (after n_each spikes)
  4. BM25, dense and SNN ranks of the candidates, their RRF score (with each list's
     share), the reranker score (from the benchmark's cache) and the final order
  5. for every gold chunk: where it ended up and why

Learning examples:
    python -m hybrid_memory.trace locomo learn
    python -m hybrid_memory.trace limit learn word_gain=0.01 eta=0.5
  options: reward=reranker|oracle  n=<questions of half A to learn from, default all>  show=8
  Runs one feedback pass over the learning experiment's half A (seed 1), then prints the
  synapses that changed most, the reward of each, and questions whose rankings moved.

Nothing is written to disk. Reranker scores come from the cache only (pairs the
benchmark never scored are shown as "-").
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from . import bench_data
from .fusion import rrf
from .hybrid_benchmark import RERANK_MAXLEN, snn_kwargs
from .rerank import BenchReranker
from .retrievers import bm25_for, dense_for, snn_for
from .snn_memory import content_words, entities

GROUPS = ("entity", "concept", "population", "word")


def short(text, n=90):
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def find_setting(ds, q, setting):
    sname = setting or ("per_conversation" if ds.name == "locomo" else "limit")
    for s in ds.settings[sname]:
        if q in s.gold:
            return sname, s
    raise SystemExit(f"question {q} is not answerable in setting {sname}")


def group_currents(snn, act):
    """Per-group contribution to every address neuron, exactly as input_current
    adds them (after the entity length scale, group normalisation and gain)."""
    out = {}
    for g, (idx, rates) in act.items():
        contrib = np.asarray(snn._W[g][idx].T @ rates).ravel()
        if g == "entity":
            contrib = contrib * snn._ent_scale
        if snn.group_norm:
            mx = contrib[snn.live].max() if snn.live.any() else 0.0
            if mx <= 0:
                continue
            contrib = contrib / mx
        contrib = snn.gains[g] * contrib
        contrib[~snn.live] = 0.0
        out[g] = contrib
    return out


def trace(name, q, setting=None, seed=1, top=10):
    t0 = time.time()
    ds = bench_data.load(name)
    sname, s = find_setting(ds, q, setting)
    tuned_all = json.load(open(f"tuning/{name}.json"))
    tuned = tuned_all[sname] if sname in tuned_all else next(iter(tuned_all.values()))
    text, emb, gold = ds.qs[q]["question"], ds.Q[q], s.gold[q]
    w = tuned["rrf_weights"]

    print("=" * 100)
    print(f"{name} question {q} ({s.split[q]} split), memory '{s.name}' of setting '{sname}': "
          f"{len(s.chunk_ids):,} chunks; SNN seed {seed}")
    print(f"Q: {text}")
    for g in sorted(gold):
        print(f"   gold chunk {g}: {short(ds.chunks[g]['text'], 120)}")
    print(f"settings (tuning/{name}.json [{sname}]): {json.dumps(tuned)}")

    bm = bm25_for(ds, s, tuned["bm25_k1"], tuned["bm25_b"])
    de = dense_for(ds, s)
    snn = snn_for(ds, s, seed=seed, **snn_kwargs(tuned))
    print(f"(built BM25, dense and SNN in {time.time() - t0:.0f}s)")

    # ------------------------------------------------ 1. feature neurons
    act = snn.encode_query(text, emb)
    print("\n1. FEATURE NEURONS THE QUESTION ACTIVATES (rates sum to 1 within a group)")
    ents = entities(text)
    inv_ent = {v: k for k, v in snn.entity_index.items()}
    print(f"   entity   : the question's entity strings {dict(ents)}")
    if "entity" in act:
        for f, r in zip(*act["entity"]):
            e = inv_ent[int(f)]
            print(f"      neuron {int(f):6d} '{e}': query weight {ents[e]:.1f} x idf {snn._idf[f]:.3f} "
                  f"-> rate {r:.4f}  (in {snn.entity_df[f]:,} chunks)")
    else:
        print("      none known to the memory")
    unknown = [e for e in ents if e not in snn.entity_index]
    if unknown:
        print(f"      not in any stored chunk (no neuron): {unknown}")
    pidx, prate = act["population"]
    o = np.argsort(-prate)
    print(f"   population: {int((prate > 0).sum())} of {snn.n_pop:,} neurons active (k-WTA keeps "
          f"{snn.pop_k}); largest rates: " + ", ".join(f"#{pidx[j]} {prate[j]:.4f}" for j in o[:6]))
    cidx, cval = act["concept"]
    print(f"   concept  : {len(snn.concepts)} prototypes; nearest {snn.concept_k}: "
          + ", ".join(f"#{c} sim {v:.3f}" for c, v in sorted(zip(cidx, cval), key=lambda x: -x[1])))
    words = content_words(text)
    print(f"   word     : content words {words}; learned word neurons active: "
          f"{0 if 'word' not in act else len(act['word'][0])} (synapses start at zero)")
    print(f"   gains used: {snn.gains}; group_norm = {snn.group_norm}")

    # ------------------------------------------------ 2. address neurons
    parts = group_currents(snn, act)
    I = snn.input_current(act)
    assert np.allclose(sum(parts.values()), I)
    In = snn.normalised_current(I)
    t = snn.spike_times(I)
    depth = ds.n_each
    fired = snn.retrieve(text, emb, top_k=depth)
    fired_rank = {c: r + 1 for r, (c, _) in enumerate(fired)}
    above = int(np.isfinite(t).sum())
    live = np.flatnonzero(snn.live)
    pos = int((I[live] > 0).sum())
    print(f"\n2. ADDRESS NEURONS (one per chunk). theta = {snn.theta} of the largest input; "
          f"tau = {snn.tau * 1000:.0f} ms; readout stops after {depth} spikes")
    print(f"   {pos:,} of {len(live):,} neurons get input > 0; {above:,} are above theta "
          f"(the rest stay silent); {len(fired):,} fire before the inhibition stops the readout; "
          f"{max(above - len(fired), 0):,} above theta are stopped by the inhibition")
    order = live[np.lexsort((live, -I[live]))]
    show = list(order[:top]) + [g for g in sorted(gold) if g not in order[:top]]
    print(f"   {'chunk':>7s} {'gold':4s} " + " ".join(f"{g:>10s}" for g in GROUPS)
          + f" {'I total':>9s} {'I/max':>7s} {'spike':>9s} {'status':>22s}")
    for c in show:
        st = (f"fired #{fired_rank[c]}" if c in fired_rank else
              "silent (< theta)" if not np.isfinite(t[c]) else "stopped by inhibition")
        sp = f"{t[c] * 1000:7.2f}ms" if np.isfinite(t[c]) else "      -  "
        mark = " *" if c in gold else ""
        print(f"   {c:7d} {mark:4s} " + " ".join(f"{(parts[g][c] if g in parts else 0.0):10.3g}"
                                              for g in GROUPS)
              + f" {I[c]:9.3g} {In[c]:7.4f} {sp:>9s} {st:>22s}")
        if c == order[top - 1] and len(show) > top:
            print("   ... (gold chunks outside the top rows:)")

    # ------------------------------------------------ 3. fusion and reranking
    bl = [c for c, _ in bm.search(text, depth)]
    dl = [c for c, _ in de.search(emb, depth)]
    sl = [c for c, _ in fired]
    fused_all = rrf([bl, dl, sl], weights=[w["bm25"], w["dense"], w["snn"]])
    fused = fused_all[:ds.rerank_depth]
    std_all = rrf([bl, dl], weights=[w["bm25"], w["dense"]])          # the standard hybrid, no SNN
    std_rank = {c: i + 1 for i, (c, _) in enumerate(std_all)}
    rk = {n: {c: i + 1 for i, c in enumerate(l)} for n, l in (("bm25", bl), ("dense", dl), ("snn", sl))}
    rr = BenchReranker(ds.work, ds.chunks, ds.qs, max_length=RERANK_MAXLEN[name])
    rs = {c: rr.scores.get((q, int(c))) for c, _ in fused}
    have = all(v is not None for v in rs.values())
    final = sorted([c for c, _ in fused], key=lambda c: (-rs[c], c)) if have else [c for c, _ in fused]
    fin_rank = {c: i + 1 for i, c in enumerate(final)}
    print(f"\n3. FUSION AND RERANKING. RRF: score = sum_r w_r / (60 + rank_r), weights {w}; "
          f"each retriever gives its top {depth}; shortlist = top {ds.rerank_depth}")
    print(f"   {'chunk':>7s} {'gold':4s} {'BM25':>5s} {'dense':>5s} {'SNN':>5s} {'RRF score':>10s} "
          f"{'= bm25 + dense + snn':>26s} {'RRF #':>5s} {'rerank':>8s} {'FINAL':>5s}  text")
    rows = [c for c, _ in fused[:top]] + [g for g in sorted(gold) if g not in [c for c, _ in fused[:top]]]
    fsc = dict(fused_all)
    frank = {c: i + 1 for i, (c, _) in enumerate(fused_all)}
    for c in sorted(set(rows) | set(final[:top]), key=lambda c: (fin_rank.get(c, 10 ** 6), frank.get(c, 10 ** 6))):
        share = [w[n] / (60 + rk[n][c]) if c in rk[n] else 0.0 for n in ("bm25", "dense", "snn")]
        f = lambda n: f"{rk[n][c]:5d}" if c in rk[n] else "    -"
        r = f"{rs[c]:8.3f}" if rs.get(c) is not None else "       -"
        print(f"   {c:7d} {' *' if c in gold else '':4s} {f('bm25')} {f('dense')} {f('snn')} "
              f"{fsc.get(c, 0):10.5f}   {share[0]:.5f} + {share[1]:.5f} + {share[2]:.5f} "
              f"{frank.get(c, '-'):>5} {r} {fin_rank.get(c, '-'):>5}  {short(ds.chunks[c]['text'], 48)}")
    if not have:
        print("   (some reranker scores are not cached: the FINAL column is the RRF order)")

    # ------------------------------------------------ 4. verdict
    print("\n4. WHAT HAPPENED TO EACH GOLD CHUNK")
    m = bench_data.metrics(final, gold, ds.ks)
    print(f"   metrics of the final list: " + ", ".join(f"{k} {v:.3f}" for k, v in m.items()))
    for g in sorted(gold):
        where = []
        for n in ("bm25", "dense", "snn"):
            where.append(f"{n} #{rk[n][g]}" if g in rk[n] else f"{n} not in top {depth}")
        snn_state = (f"SNN fired it #{fired_rank[g]}" if g in fired_rank else
                     "SNN: below theta (silent)" if not np.isfinite(t[g]) else "SNN: stopped by inhibition")
        gp = {gg: f"{parts[gg][g]:.3g}" for gg in parts}
        line = f"   gold {g}: " + ", ".join(where) + f"; {snn_state}; SNN input by group {gp}"
        print(line)
        sr = std_rank.get(g)
        sscore = rr.scores.get((q, int(g)))
        print(f"      without the SNN (BM25 + dense RRF): #{sr if sr else '-'}"
              f"{' (inside' if sr and sr <= ds.rerank_depth else ' (outside'} the top-{ds.rerank_depth} shortlist)"
              + (f"; its reranker score {sscore:.3f}" if sscore is not None else ""))
        if g in fin_rank:
            top1 = final[0]
            why = (f"RRF #{frank[g]} ({fsc[g]:.5f}); reranker {rs[g]:.3f} -> final #{fin_rank[g]}"
                   if rs.get(g) is not None else f"RRF #{frank[g]}")
            if fin_rank.get(g, 99) > 1 and rs.get(g) is not None and rs.get(top1) is not None:
                why += (f"; the final #1 is chunk {top1} with reranker {rs[top1]:.3f}"
                        f"{' (also gold)' if top1 in gold else ' (not gold)'}")
            print(f"      {why}")
        else:
            th = fused[-1][1] if fused else 0.0
            print(f"      RRF #{frank.get(g, '-')} with {fsc.get(g, 0):.5f}: below the shortlist's last score "
                  f"{th:.5f} (#{ds.rerank_depth}), so the reranker never saw it")
    print(f"\n[{time.time() - t0:.0f}s]")


def learn_examples(name, reward="reranker", n=None, word_gain=None, eta=None, show=8, seed=1):
    from .learning import System, _setting
    ds = bench_data.load(name)
    s, tuned = _setting(ds, name, json.load(open(f"tuning/{name}.json")))
    if name == "locomo":
        A = [i for i in s.q_index if s.conv[i] < bench_data.TUNING_CONVS]
    else:
        A = s.learn_A
    A = A[:n] if n else A
    lt = json.load(open(f"tuning/{name}_learning.json")) if word_gain is None else {}
    wg = word_gain if word_gain is not None else lt.get("word_gain", 1.0)
    et = eta if eta is not None else lt.get("eta", 0.5)
    rr = BenchReranker(ds.work, ds.chunks, ds.qs, max_length=RERANK_MAXLEN[name])
    sysm = System(ds, s, tuned, seed, rr)
    sysm.snn.gains["word"], sysm.snn.eta = wg, et
    print(f"{name}: one feedback pass over {len(A)} questions of half A, reward = {reward}, "
          f"word gain {wg}, eta {et}, seed {seed}")
    before = {i: sysm.lists(i)[:2] for i in A}
    err = sysm.learn(A, oracle=(reward == "oracle"))
    after = {i: sysm.lists(i)[:2] for i in A}
    print(f"rewards: {err}")
    inv = {v: k for k, v in sysm.snn.word_index.items()}
    syn = sorted(sysm.snn._plastic.items(), key=lambda kv: -abs(kv[1]))
    gold_any = set().union(*(s.gold[i] for i in A))
    print(f"\n{len(syn):,} plastic synapses exist ({sum(v > 0 for _, v in syn):,} positive, "
          f"{sum(v < 0 for _, v in syn):,} negative). Largest |weight|:")
    for (f, c), v in syn[:show]:
        print(f"   word '{inv[f]}' -> chunk {c} {'(an evidence chunk of some A question)' if c in gold_any else ''}: "
              f"{v:+.4f}   {short(ds.chunks[c]['text'], 70)}")
    moved = []
    for i in A:
        g = s.gold[i]
        rank = lambda l: min([l.index(c) + 1 for c in g if c in l] or [999])
        b, a = rank(before[i][1]), rank(after[i][1])
        bs, as_ = rank(before[i][0]), rank(after[i][0])
        if (b, bs) != (a, as_):
            moved.append((abs(b - a) + abs(bs - as_), i, bs, as_, b, a))
    moved.sort(reverse=True)
    up = sum(1 for m in moved if m[5] < m[4])
    down = sum(1 for m in moved if m[5] > m[4])
    print(f"\nquestions whose best gold rank moved: {len(moved)} of {len(A)} "
          f"(fused list: {up} up, {down} down; 999 = not in the list)")
    for _, i, bs, as_, b, a in moved[:show]:
        print(f"   q {i}: '{short(ds.qs[i]['question'], 60)}'  SNN #{bs} -> #{as_}, fused #{b} -> #{a}")


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    pos = [a for a in args if "=" not in a]
    if len(pos) < 2:
        sys.exit(__doc__)
    if pos[1] == "learn":
        learn_examples(pos[0], reward=opts.get("reward", "reranker"),
                       n=int(opts["n"]) if "n" in opts else None,
                       word_gain=float(opts["word_gain"]) if "word_gain" in opts else None,
                       eta=float(opts["eta"]) if "eta" in opts else None,
                       show=int(opts.get("show", 8)), seed=int(opts.get("seed", 1)))
    else:
        trace(pos[0], int(pos[1]), setting=opts.get("setting"), seed=int(opts.get("seed", 1)),
              top=int(opts.get("top", 10)))
