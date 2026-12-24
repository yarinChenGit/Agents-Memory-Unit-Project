"""
Does the neighbour bonus on the merged list help when A0+A3 ranks the top 20?
Rule: docs/PLAN_CONTEXT_RERANK.md, section 8 (fixed before any new score).
LoCoMo tuning questions, pooled, SNN seed 1. Lists come from colab_lists (no SNN is built here).

    python -m hybrid_memory.bonus_test lists     # check the lists against the saved ones; free recall@20
    python -m hybrid_memory.bonus_test export    # colab_bonus/ + zip: the pairs without a cached score
    python -m hybrid_memory.bonus_test decide    # colab_bonus/out -> results/bonus/decision.json
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import zipfile

import numpy as np

from . import bench_data
from .colab_ctx_rerank import file_sha
from .context_teacher import SCORES
from .context_text import ContextText
from .link_test import GRID, turn_links
from .reranker_zoo import MODELS, ZooCache
from .rr_choice import _load_sl, _paired_p

LISTS, OUT, RES, B = "colab_lists/out", "colab_bonus", "results/bonus", 5000


def load_lists(sname):
    """{(seed, q): (merged ids, RRF scores)}"""
    z = np.load(f"{LISTS}/lists_{sname}.npz")
    s, q, r, c, x = (z[k] for k in ("seed", "q", "rank", "c", "x"))
    cut = np.append(np.flatnonzero(r == 0), len(r))
    return {(int(s[a]), int(q[a])): (c[a:b].tolist(), x[a:b]) for a, b in zip(cut, cut[1:])}


def bonus(ids, x, links, g, depth=20):
    """top 20 after x'_c = x_c + g * max over the first 20 A of x_A * neighbour(A, c); ties keep the merged order"""
    v = dict(zip(ids, (x / x[0]).tolist()))
    extra = {}
    for a in ids[:20]:
        for c in links[a]:
            extra[c] = max(extra.get(c, 0.0), v[a])
    pos = {c: i for i, c in enumerate(ids)}
    y = {c: v.get(c, 0.0) + g * extra.get(c, 0.0) for c in {*v, *extra}}
    return sorted(y, key=lambda c: (-y[c], pos.get(c, 10 ** 6 + c)))[:depth]


def world():
    ds = bench_data.load("locomo")
    L = {q: v for (s, q), v in load_lists("pooled").items() if s == 1 and ds.qs[q]["conv"] <= 2}
    sl = _load_sl()[("locomo", "pooled")]
    assert set(L) == set(sl) and len(L) == 383 and all(L[q][0][:30] == sl[q]["fused"] for q in L), "lists differ from the saved ones"
    links, qs = turn_links(ds.chunks), sorted(L)
    top = {0: {q: L[q][0][:20] for q in qs}, **{g: {q: bonus(*L[q], links, g) for q in qs} for g in GRID}}
    return ds, qs, top, ds.settings["pooled"][0].gold


def cached(ds):
    z = np.load(SCORES)
    return {"A0": dict(ZooCache(ds.work, ds.chunks, ds.qs, "gte_mb").scores),
            "A3": dict(zip(zip(z["q"].tolist(), z["c"].tolist()), z["A3"].astype(float).tolist()))}


def r20(top, gold, qs):
    return {g: np.array([len(gold[q] & set(top[g][q])) / len(gold[q]) for q in qs]) for g in top}


def halves(qs):
    cal = set(np.random.default_rng(0).choice(sorted(qs), len(qs) // 2, replace=False).tolist())
    return [np.array([i for i, q in enumerate(qs) if (q in cal) == h]) for h in (True, False)]


def pick(R, i):
    return max(GRID, key=lambda g: (round(R[g][i].mean(), 12), -g))


def lists():
    ds, qs, top, gold = world()
    R, H = r20(top, gold, qs), halves(qs)
    g = [pick(R, h) for h in H]
    x = np.empty(len(qs))
    for h, gg in zip(H, g[::-1]):
        x[h] = R[gg][h]
    old = json.load(open("results/links/link_test.json"))
    m = old["arms"]["MERGED-T"]
    assert abs(R[0].mean() - old["base"]["recall@20"]) < 1e-9 and abs(x.mean() - m["recall@20"]) < 1e-9
    assert g == [m["g_chosen_cal_half"], m["g_chosen_other_half"]]
    print("lists equal the saved ones; recall@20", round(R[0].mean(), 4), "->", round(x.mean(), 4), "g", g)


def write_bundle(folder, run, ds, keys, S, check):
    """keys: [(format, q, c)]; S: cached scores; check: [(format, q, c)] scored before"""
    from transformers import AutoTokenizer
    ctx = ContextText(ds.chunks)
    allk = keys + check
    T = {"questions": {str(q): ds.qs[q]["question"] for q in sorted({k[1] for k in allk})},
         "chunks": {f: {str(c): ctx.build(c, f) for c in sorted({k[2] for k in allk if k[0] == f})} for f in ("A0", "A3")}}
    tok = AutoTokenizer.from_pretrained(MODELS["gte_mb"][0], revision=MODELS["gte_mb"][1], local_files_only=True)
    n = lambda d: dict(zip(d, map(len, tok(list(d.values()), add_special_tokens=False)["input_ids"]))) if d else {}
    nq, nc = n(T["questions"]), {f: n(v) for f, v in T["chunks"].items()}
    ln = np.array([nq[str(q)] + nc[f][str(c)] + 3 for f, q, c in keys])
    assert ln.max() <= MODELS["gte_mb"][3], "a pair would be cut"
    os.makedirs(f"{folder}/out", exist_ok=True)
    json.dump(T, open(f"{folder}/texts.json", "w", encoding="utf-8"))
    np.savez(f"{folder}/pairs.npz", f=np.array([k[0] for k in keys]), q=np.array([k[1] for k in keys]), c=np.array([k[2] for k in keys]))
    json.dump([[f, q, c, S[f][q, c]] for f, q, c in check], open(f"{folder}/check.json", "w"))
    json.dump({"run": run, "rev": MODELS["gte_mb"][1], **{x: file_sha(f"{folder}/{x}") for x in ("texts.json", "pairs.npz", "check.json")}},
              open(f"{folder}/manifest.json", "w"), indent=1)
    py = ("reranker_zoo.py", "colab_ctx_rerank.py", "colab_pairs.py")
    for x in py:
        shutil.copyfile(f"{os.path.dirname(__file__)}/{x}", f"{folder}/{x}")
    zf = f"{folder}/{folder}.zip"
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for x in ("texts.json", "pairs.npz", "check.json", "manifest.json", *py):
            z.write(f"{folder}/{x}", f"{folder}/{x}")
    print(f"{len(keys):,} pairs, tokens mean {ln.mean():.0f} max {ln.max()}; {zf} {os.path.getsize(zf):,} bytes sha256 {file_sha(zf)}")


def read_scores(folder):
    man, P = json.load(open(f"{folder}/manifest.json")), np.load(f"{folder}/pairs.npz")
    z = np.load(f"{folder}/out/scores.npz")
    assert json.loads(str(z["meta"])) == {**{k: man[k] for k in ("run", "texts.json", "pairs.npz", "rev")}, "dtype": "float32"}
    assert all(np.array_equal(z[a], P[b]) for a, b in (("fmt", "f"), ("q", "q"), ("c", "c"))) and np.isfinite(z["s"]).all()
    return {(str(f), int(q), int(c)): float(s) for f, q, c, s in zip(z["fmt"], z["q"], z["c"], z["s"])}


def check_pairs(qs, top, S, n=250):
    rng, k = np.random.default_rng(0), [(q, c) for q in qs for c in top[q]]
    return [(f, *k[j]) for f in ("A0", "A3") for j in sorted(rng.choice([i for i in range(len(k)) if k[i] in S[f]], n, replace=False))]


def export():
    ds, qs, top, _ = world()
    S = cached(ds)
    need = sorted({(f, q, c) for g in top for q in qs for c in top[g][q] for f in ("A0", "A3") if (q, c) not in S[f]})
    print({f: sum(k[0] == f for k in need) for f in ("A0", "A3")})
    write_bundle(OUT, "bonus", ds, need, S, check_pairs(qs, top[0], S))


def ranked(cands, *scores):
    """order by the mean of the z-scores (one score: by the score itself); ties by chunk id"""
    if len(scores) == 1:
        v = np.array([scores[0][c] for c in cands])
    else:
        v = np.mean([(a - a.mean()) / (a.std() + 1e-9) for a in (np.array([s[c] for c in cands]) for s in scores)], axis=0)
    return [cands[j] for j in sorted(range(len(cands)), key=lambda j: (-v[j], cands[j]))]


def measure(order, gold):
    return [float(order[0] in gold), *(len(gold & set(order[:k])) / len(gold) for k in (5, 10))]


def decide():
    ds, qs, top, gold = world()
    S = cached(ds)
    for (f, q, c), s in read_scores(OUT).items():
        assert (q, c) not in S[f]
        S[f][q, c] = s
    of = lambda f, q: {c: s for c, s in ((c, S[f].get((q, c))) for c in {c for g in top for c in top[g][q]}) if s is not None}
    M = {g: np.array([measure(ranked(top[g][q], of("A0", q), of("A3", q)), gold[q]) for q in qs]) for g in top}
    a0 = np.array([measure(ranked(top[0][q], of("A0", q)), gold[q]) for q in qs])
    R, H = r20(top, gold, qs), halves(qs)
    conv, g = np.array([ds.qs[q]["conv"] for q in qs]), [pick(R, h) for h in H]
    new = np.empty_like(a0)
    for h, gg in zip(H, g[::-1]):
        new[h] = M[gg][h]
    rng, bt = np.random.default_rng(1), []
    for _ in range(B):
        d = [h[rng.integers(0, len(h), len(h))] for h in H]
        gg = [pick(R, i) for i in d]
        bt.append(np.concatenate([M[gg[1 - k]][d[k]] - M[0][d[k]] for k in (0, 1)]).mean(0))
    ci = np.quantile(bt, [.025, .975], axis=0)
    names = ("hit@1", "recall@5", "recall@10")
    byc = lambda X: [float(X[conv == c, 0].mean()) for c in (0, 1, 2)]
    out = {"n_q": len(qs), "g": g, "values": {n: dict(zip(names, map(float, X.mean(0)))) for n, X in (("A0", a0), ("A0+A3", M[0]), ("A0+A3 + bonus", new))},
           "hit@1_by_conversation": {"A0": byc(a0), "A0+A3": byc(M[0]), "A0+A3 + bonus": byc(new)},
           "bonus gain": {n: {"gain": float((new - M[0])[:, j].mean()), "ci": ci[:, j].tolist(), "p": _paired_p(new[:, j], M[0][:, j]),
                              "better": int((new > M[0])[:, j].sum()), "worse": int((new < M[0])[:, j].sum())} for j, n in enumerate(names)},
           "fixed_g": {str(k): dict(zip(names, map(float, M[k].mean(0)))) for k in GRID},
           "g_all_tuning": pick(R, np.arange(len(qs)))}
    d = out["bonus gain"]
    out["conditions"] = {"1 recall@5 higher": d["recall@5"]["ci"][0] > 0 and d["recall@5"]["p"] < .05, "2 hit@1 not lower": d["hit@1"]["gain"] >= 0,
                         "3 no conversation below A0": all(a >= b for a, b in zip(byc(new), byc(a0))), "4 speed": "not measured"}
    out["bonus passes 1-3"] = all(v is True for k, v in out["conditions"].items() if k[0] != "4")
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(f"{RES}/decision.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"lists": lists, "export": export, "decide": decide}[sys.argv[1]]()
