"""
Free test of chunk-to-chunk links (docs/PLAN_CONTEXT_RERANK.md, section 4, step a).
LoCoMo tuning questions only (conversations 0-2, pooled memory). Nothing is scored.

    python -m hybrid_memory.link_test        # -> results/links/link_test.json (about a minute)

Bonus, the same everywhere: x'_c = x_c + g * max over the first 20 chunks A of
link(A, c) * x_A, where x is the list's own strength divided by its maximum.
  SNN-T, SNN-F  x = SNN input current; the boosted SNN list is merged as usual
  MERGED-T      control: x = merged (RRF) score of BM25 + dense + SNN; the SNN
                itself gets no links
  NOSNN-T       control: x = merged score of BM25 + dense only
Links: T = turns 1 before / 1 after in the same session; F = the 3 chunks that
fire first when A itself is the cue in the tuned SNN (seed 1).
g comes from GRID, chosen by recall@20 on one half of the questions and judged
on the other (Phase A halves; tie: the smaller g). The bootstrap repeats that
choice in every resample. WIDE is a sensitivity check and decides nothing.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import bench_data
from .fusion import rrf
from .hybrid_benchmark import snn_kwargs
from .retrievers import bm25_for, dense_for, snn_for
from .rr_choice import _load_sl, _paired_p

RES, GRID, WIDE, B = "results/links", (0.1, 0.2, 0.4), (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0), 5000
DEPTH, SENDERS, N_EACH = 20, 20, 50


def boost(x, first, links, g):
    """x: strengths with maximum 1 (dense array); first: the sending chunks"""
    extra = np.zeros_like(x)
    for a in first:
        for c in links[a]:
            extra[c] = max(extra[c], x[a])
    return x + g * extra


def turn_links(chunks):
    ses = [(c["conv"], c["dia_id"].split(":")[0]) for c in chunks]
    return [[j for j in (i - 1, i + 1) if 0 <= j < len(chunks) and ses[j] == ses[i]] for i in range(len(chunks))]


def related(ds, snn, cids):
    """{chunk: its 3 most related chunks}"""
    return {c: [x for x, _ in snn.retrieve(ds.chunks[c]["text"], ds.X[c], top_k=4) if x != c][:3] for c in cids}


def world():
    ds = bench_data.load("locomo")
    s = ds.settings["pooled"][0]
    t = json.load(open("tuning/locomo.json"))["pooled"]
    return ds, s, t, snn_for(ds, s, seed=1, **snn_kwargs(t))


def main():
    ds, s, t, snn = world()
    bm, de = bm25_for(ds, s, t["bm25_k1"], t["bm25_b"]), dense_for(ds, s)
    qs = [q for q in s.q_index if s.split[q] == "tune"]
    assert len(qs) == 383 and all(ds.qs[q]["conv"] <= 2 for q in qs)
    M, w = len(ds.chunks), t["rrf_weights"]
    links = {"T": turn_links(ds.chunks), "F": [v for _, v in sorted(related(ds, snn, range(M)).items())]}
    arms = {"SNN-T": "T", "SNN-F": "F", "MERGED-T": "T", "NOSNN-T": "T", "MERGED-F": "F"}
    saved = _load_sl()[("locomo", "pooled")]
    top = {("base", 0): [], ("nosnn", 0): []}
    order = lambda x, n: [int(c) for c in np.lexsort((np.arange(M), -x))[:n] if x[c] > 0]

    def merged(lists, ws):
        fused = rrf(lists, weights=ws)
        x = np.zeros(M)
        for c, v in fused:
            x[c] = v / fused[0][1]
        return [int(c) for c, _ in fused], x

    def rebuilt(fused, y):                     # keep the merged tie order, new chunks after it by id
        pos = {c: i for i, c in enumerate(fused)}
        c = np.flatnonzero(y > 0)
        return [int(v) for v in sorted(c, key=lambda c: (-y[c], pos.get(int(c), M + c)))[:DEPTH]]
    for q in qs:
        text, emb = ds.qs[q]["question"], ds.Q[q]
        bl, dl = [c for c, _ in bm.search(text, N_EACH)], [c for c, _ in de.search(emb, N_EACH)]
        x = snn.normalised_current(snn.input_current(snn.encode_query(text, emb)))
        x = np.where(x > snn.theta, x, 0.0)
        sl = order(x, N_EACH)
        assert sl == [c for c, _ in snn.retrieve(text, emb, top_k=N_EACH)]
        W3 = [w["bm25"], w["dense"], w["snn"]]
        f3, x3 = merged([bl, dl, sl], W3)
        f2, x2 = merged([bl, dl], W3[:2])
        assert f3[:DEPTH] == saved[q]["fused"][:DEPTH]
        top["base", 0].append(f3[:DEPTH]); top["nosnn", 0].append(f2[:DEPTH])
        for g in sorted(set(GRID + WIDE)):
            for a, l in arms.items():
                if a.startswith("SNN"):
                    n = order(boost(x, sl[:SENDERS], links[l], g), N_EACH)
                    r = merged([bl, dl, n], W3)[0][:DEPTH]
                elif a.startswith("MERGED"):
                    r = rebuilt(f3, boost(x3, f3[:SENDERS], links[l], g))
                else:
                    r = rebuilt(f2, boost(x2, f2[:SENDERS], links[l], g))
                top.setdefault((a, g), []).append(r)
    gold = [s.gold[q] for q in qs]
    R = {k: np.array([len(g & set(r)) / len(g) for g, r in zip(gold, v)]) for k, v in top.items()}
    cal = set(np.random.default_rng(0).choice(sorted(qs), len(qs) // 2, replace=False).tolist())
    H = [np.array([i for i, q in enumerate(qs) if (q in cal) == h]) for h in (True, False)]
    base, b0 = top["base", 0], R["base", 0]
    any0 = np.array([bool(g & set(r)) for g, r in zip(gold, base)])

    def summary(lists, ref_lists):
        hit = np.array([bool(g & set(r)) for g, r in zip(gold, lists)])
        ref = np.array([bool(g & set(r)) for g, r in zip(gold, ref_lists)])
        rr = np.array([len(g & set(r)) / len(g) for g, r in zip(gold, lists)])
        r0 = np.array([len(g & set(r)) / len(g) for g, r in zip(gold, ref_lists)])
        return {"recall@20": float(rr.mean()), "gain": float((rr - r0).mean()), "p": float(_paired_p(rr, r0)),
                "questions_with_right_chunk": int(hit.sum()), "missing_fixed": int((hit & ~ref).sum()),
                "questions_lost": int((ref & ~hit).sum()),
                "right_chunks_in": sum(len((g & set(r)) - set(o)) for g, r, o in zip(gold, lists, ref_lists)),
                "right_chunks_out": sum(len((g & set(o)) - set(r)) for g, r, o in zip(gold, lists, ref_lists)),
                "chunks_changed_per_q": float(np.mean([len(set(r) - set(o)) for r, o in zip(lists, ref_lists)]))}
    out = {"n_q": len(qs), "missing_questions": int((~any0).sum()), "right_chunks": sum(map(len, gold)),
           "base": {"recall@20": float(b0.mean()), "questions_with_right_chunk": int(any0.sum())},
           "BM25+dense, no links": summary(top["nosnn", 0], base), "arms": {}, "wide": {}}
    rng = np.random.default_rng(1)
    draws = [[h[rng.integers(0, len(h), len(h))] for h in H] for _ in range(B)]
    pick = lambda a, i: max(GRID, key=lambda g: (round(R[a, g][i].mean(), 12), -g))
    ci = lambda v: [float(x) for x in np.quantile(v, [.025, .975])]
    boot = {}
    for a in arms:
        g = [pick(a, h) for h in H]
        lists = [None] * len(qs)
        for h, gg in zip(H, g[::-1]):
            for i in h:
                lists[i] = top[a, gg][i]
        r = out["arms"][a] = {"g_chosen_cal_half": g[0], "g_chosen_other_half": g[1], **summary(lists, base)}
        boot[a] = []
        for d in draws:
            gg = [pick(a, h) for h in d]
            boot[a].append(np.concatenate([R[a, gg[1 - k]][d[k]] - b0[d[k]] for k in (0, 1)]).mean())
        boot[a] = np.array(boot[a])
        r["gain_ci"] = ci(boot[a])
        r["passes_step_a"] = bool(r["gain_ci"][0] > 0 and r["questions_with_right_chunk"] >= any0.sum())
        if a == "NOSNN-T":
            r["against_BM25+dense"] = summary(lists, top["nosnn", 0])
        out["wide"][a] = {str(g): summary(top[a, g], base) for g in WIDE}
    out["differences"] = {f"{a} minus {b}": {"gain": out["arms"][a]["gain"] - out["arms"][b]["gain"], "ci": ci(boot[a] - boot[b])}
                          for a, b in (("SNN-T", "MERGED-T"), ("SNN-T", "NOSNN-T"), ("MERGED-T", "NOSNN-T"), ("SNN-F", "MERGED-F"))}
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(f"{RES}/link_test.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "wide"}, indent=1))
    for a, v in out["wide"].items():
        print(a, " ".join(f"g{g}: {x['gain']:+.3f} fix{x['missing_fixed']} lost{x['questions_lost']} in{x['right_chunks_in']} out{x['right_chunks_out']};" for g, x in v.items()))


if __name__ == "__main__":
    main()
