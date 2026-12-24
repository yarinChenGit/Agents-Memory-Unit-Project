"""
Reranking the merged top 20 with context (docs/PLAN_CONTEXT_RERANK.md).
LoCoMo tuning questions only; export refuses any other question.

    python -m hybrid_memory.context_rerank step1     # cached Phase A scores -> results/context_rerank/step1.json
    python -m hybrid_memory.context_rerank export    # colab_ctx_rerank/ + zip (scores nothing)
    python -m hybrid_memory.context_rerank merge     # colab_ctx_rerank/out -> results/context_rerank/, hashes checked

Formats, all starting with [session date of A]:
  W1  [Before] the turn before | A | [After] the turn after
  W2  the same with 2 turns on each side
  R3  A | [Related] the 3 chunks most related to A by the SNN's features
Turns come from A's own session; a missing side is left out. A is never changed.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import zipfile

import numpy as np

from .colab_ctx_rerank import file_sha
from .context_teacher import SCORES, SETS
from .context_text import ContextText
from .reranker_zoo import MODELS, ZooCache
from .rr_choice import _load_sl, _paired_p

OUT, RES, NEW = "colab_ctx_rerank", "results/context_rerank", ("W1", "W2", "R3")


def tops():
    """{question: merged top 20}; tuning questions only"""
    return {q: r["fused"][:20] for q, r in sorted(_load_sl()[("locomo", "pooled")].items())}


def build(ctx, ses, rel, c, fmt):
    one = lambda i: " ".join(ctx.text[i].split())
    date = f"[{ctx.date[c]}] "
    if fmt == "R3":
        return date + ctx.text[c] + " | [Related] " + " | ".join(one(i) for i in rel[c])
    k = int(fmt[1])
    near = lambda js: [j for j in js if 0 <= j < len(ses) and ses[j] == ses[c]]
    before, after = near(range(c - k, c)), near(range(c + 1, c + k + 1))
    return (date + ("[Before] " + " ".join(map(one, before)) + " | " if before else "") + ctx.text[c] +
            (" | [After] " + " ".join(map(one, after)) if after else ""))


def step1():
    from . import bench_data
    ds, top, sets = bench_data.load("locomo"), tops(), json.load(open(SETS))
    z = np.load(SCORES)
    keys = list(zip(z["q"].tolist(), z["c"].tolist()))
    S = {"A0": ZooCache(ds.work, ds.chunks, ds.qs, "gte_mb").scores, **{f: dict(zip(keys, z[f].tolist())) for f in ("A1", "A2", "A3")}}
    gold = {q: set(sets[str(q)]["gold"]) for q in top}
    norm = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    V = {f: {q: np.array([S[f][q, c] for c in t], float) for q, t in top.items()} for f in S}
    V.update({f"A0+{f}": {q: (norm(V["A0"][q]) + norm(V[f][q])) / 2 for q in top} for f in ("A1", "A2", "A3")})
    H, R = {}, {}
    for m, v in V.items():
        o = {q: sorted(top[q], key=lambda c: (-v[q][top[q].index(c)], c)) for q in top}
        H[m] = np.array([o[q][0] in gold[q] for q in top], float)
        R[m] = np.array([len(gold[q] & set(o[q][:5])) / len(gold[q]) for q in top])
    inside = np.array([bool(gold[q] & set(top[q])) for q in top])
    ix = np.random.default_rng(1).integers(0, len(top), (5000, len(top)))
    conv = np.array([ds.qs[q]["conv"] for q in top])
    out = {"n_q": len(top), "right_first": int(H["A0"].sum()), "in_top20_not_first": int((inside & (H["A0"] == 0)).sum()),
           "not_in_top20": int((~inside).sum()), "methods": {}}
    for m in V:
        r = out["methods"][m] = {"hit@1_by_conversation": [float(H[m][conv == c].mean()) for c in (0, 1, 2)],
                                 "fixed": int((H[m] > H["A0"]).sum()), "broken": int((H[m] < H["A0"]).sum())}
        for n, X in (("hit@1", H), ("recall@5", R)):
            d = X[m] - X["A0"]
            r[n] = {"value": float(X[m].mean()), "gain": float(d.mean()), "p": float(_paired_p(X[m], X["A0"])),
                    "ci": [float(v) for v in np.quantile(d[ix].mean(1), [.025, .975])]}
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(f"{RES}/step1.json", "w"), indent=1)
    print({k: v for k, v in out.items() if k != "methods"})
    for m, r in out["methods"].items():
        print(m, *(f"{n} {r[n]['value']:.3f} {r[n]['gain']:+.3f} [{r[n]['ci'][0]:+.3f}, {r[n]['ci'][1]:+.3f}] p {r[n]['p']:.4f}" for n in ("hit@1", "recall@5")),
              f"fixed {r['fixed']} broken {r['broken']}")


def export():
    from transformers import AutoTokenizer
    from .link_test import related, world
    ds, _, _, snn = world()
    top = tops()
    assert len(top) == 383 and all(ds.qs[q]["conv"] <= 2 for q in top), "tuning questions only"
    ctx, ses = ContextText(ds.chunks), [(c["conv"], c["dia_id"].split(":")[0]) for c in ds.chunks]
    keys = [(q, int(c)) for q, t in top.items() for c in t]
    assert len(keys) == len(set(keys)) == 7660
    cids = sorted({c for _, c in keys})
    rel = related(ds, snn, cids)
    assert all(len(v) == 3 for v in rel.values())
    texts = {"A0": {str(c): ctx.text[c] for c in cids}, **{f: {str(c): build(ctx, ses, rel, c, f) for c in cids} for f in NEW}}
    tok = AutoTokenizer.from_pretrained(MODELS["gte_mb"][0], revision=MODELS["gte_mb"][1])
    n = lambda xs: [len(x) for x in tok(xs, add_special_tokens=False)["input_ids"]]
    nq = dict(zip(top, n([ds.qs[q]["question"] for q in top])))
    for f in texts:
        nc = dict(zip(cids, n(list(texts[f].values()))))
        L = np.array([nq[q] + nc[c] + 3 for q, c in keys])
        assert L.max() <= MODELS["gte_mb"][3], f"{f}: {(L > 512).sum()} pairs would be cut"
        print(f"{f}: mean {L.mean():.0f} max {L.max()} tokens, total {L.sum() / 1e6:.2f}M")
    os.makedirs(f"{OUT}/out", exist_ok=True)
    json.dump({"questions": {str(q): ds.qs[q]["question"] for q in top}, "chunks": texts}, open(f"{OUT}/texts.json", "w", encoding="utf-8"))
    np.savez(f"{OUT}/pairs.npz", q=np.array([k[0] for k in keys]), c=np.array([k[1] for k in keys]))
    a0 = ZooCache(ds.work, ds.chunks, ds.qs, "gte_mb").scores
    sel = np.random.default_rng(0).choice(len(keys), 500, replace=False)
    json.dump([[*keys[j], a0[keys[j]]] for j in sel], open(f"{OUT}/check.json", "w"))
    man = {f: file_sha(f"{OUT}/{f}") for f in ("texts.json", "pairs.npz", "check.json")}
    json.dump({**man, "rev": MODELS["gte_mb"][1], "pairs_per_format": len(keys)}, open(f"{OUT}/manifest.json", "w"), indent=1)
    for f in ("reranker_zoo.py", "colab_ctx_rerank.py"):
        shutil.copyfile(f"{os.path.dirname(__file__)}/{f}", f"{OUT}/{f}")
    names = ["texts.json", "pairs.npz", "check.json", "manifest.json", "reranker_zoo.py", "colab_ctx_rerank.py"]
    with zipfile.ZipFile(f"{OUT}/colab_ctx_rerank.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in names:
            z.write(f"{OUT}/{f}", f"{OUT}/{f}")
    print(f"{len(keys):,} pairs x {len(NEW)} = {len(keys) * len(NEW):,}")
    for f in NEW:
        print(f"\n{f} example: {texts[f]['72']}")


def merge():
    man = json.load(open(f"{OUT}/manifest.json"))
    P, d = np.load(f"{OUT}/pairs.npz"), {}
    for f in NEW:
        z = np.load(f"{OUT}/out/scores_{f}.npz")
        m = json.loads(str(z["meta"]))
        assert (m["texts"], m["pairs"], m["rev"], m["dtype"], m["format"]) == (man["texts.json"], man["pairs.npz"], man["rev"], "float32", f), f
        assert np.array_equal(z["q"], P["q"]) and np.array_equal(z["c"], P["c"]) and np.isfinite(z["s"]).all(), f
        d[f] = z["s"]
    os.makedirs(RES, exist_ok=True)
    np.savez(f"{RES}/scores.npz", q=P["q"], c=P["c"], **d)
    print(f"hashes match; {len(P['q']):,} pairs x {len(NEW)} -> {RES}/scores.npz")


if __name__ == "__main__":
    {"step1": step1, "export": export, "merge": merge}[sys.argv[1]]()
