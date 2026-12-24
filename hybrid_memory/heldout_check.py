"""
Held-out check: today's reranking (A0) against the final winner (A0+A3, with or
without the neighbour bonus). Rule: docs/PLAN_HELDOUT.md. One use only.

    python -m hybrid_memory.heldout_check export    # freeze + bundle colab_heldout/ (scores nothing, prints no result)
    python -m hybrid_memory.heldout_check decide    # after the approved Colab run: results/heldout/decision.json

Whether the bonus is used comes from results/bonus/decision.json.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

from . import bench_data
from .bonus_test import B, LISTS, bonus, cached, check_pairs, load_lists, measure, pick, r20, ranked, read_scores, write_bundle
from .colab_ctx_rerank import file_sha
from .link_test import GRID, turn_links
from .rr_choice import _paired_p

OUT, RES, SEEDS = "colab_heldout", "results/heldout", (1, 2, 3)
FROZEN = ["docs/PLAN_HELDOUT.md", "results/bonus/decision.json", "hybrid_memory/heldout_check.py", "hybrid_memory/bonus_test.py",
          "hybrid_memory/context_text.py", *(f"{LISTS}/lists_{s}.npz" for s in ("per_conversation", "pooled"))]
NAMES = ("hit@1", "recall@5", "recall@10")
MARGIN = 0.01      # condition 3: recall@5 and recall@10 may be at most this far below A0 (exactly 0.01 below passes)


def shortlists(ds):
    """{setting: {"g": bonus strength (0 = none), "A0": {(seed, q): 20 ids}, "W": the same}}, report questions only.
    The strength comes from tuning questions."""
    use, links, out = json.load(open("results/bonus/decision.json"))["bonus passes 1-3"], turn_links(ds.chunks), {}
    for sname, settings in ds.settings.items():
        L, gold = load_lists(sname), {q: g for s in settings for q, g in s.gold.items()}
        tune, rep = ([q for q in sorted(gold) if (ds.qs[q]["conv"] <= 2) == t] for t in (True, False))
        assert len(tune) == 383 and len(rep) == 1152
        g = 0
        if use:
            R = r20({g: {q: bonus(*L[1, q], links, g) for q in tune} for g in GRID}, gold, tune)
            g = pick(R, np.arange(len(tune)))
        base = {(s, q): L[s, q][0][:20] for s in SEEDS for q in rep}
        out[sname] = {"g": g, "A0": base, "W": {k: bonus(*L[k], links, g) for k in base} if g else base}
    return out


def same_as_benchmark(ds, S):
    """the lists give the benchmark's saved top 10 (ids only)"""
    L, n = {s: load_lists(s) for s in ds.settings}, 0
    for r in csv.DictReader(open("results/gte_mb/locomo_perq.csv", encoding="utf-8")):
        if r["method"] == "BM25 + dense + SNN (RRF) + rerank gte_mb@20":
            q = int(r["q"])
            t = L[r["setting"]][int(r["seed"]), q][0][:20]
            assert all((q, c) in S["A0"] for c in t) and sorted(t, key=lambda c: (-S["A0"][q, c], c))[:10] == [int(c) for c in r["top10"].split()], (r["setting"], r["seed"], q)
            n += 1
    assert n == 2 * 3 * 1535
    print(f"lists reproduce the benchmark's top 10 for all {n:,} rows")


def export():
    assert not os.path.exists(f"{OUT}/out/scores.npz") and not os.path.exists(f"{RES}/decision.json"), "already used"
    ds = bench_data.load("locomo")
    S = cached(ds)
    same_as_benchmark(ds, S)
    X = shortlists(ds)
    W, a = ({(q, c) for x in X.values() for (_, q), t in x[k].items() for c in t} for k in ("W", "A0"))
    assert all(k in S["A0"] for k in a) and not any(k in S["A3"] for k in W)
    need = [("A0", *k) for k in sorted(W - S["A0"].keys())] + [("A3", *k) for k in sorted(W)]
    print({s: {"g": x["g"], "pairs": len({(q, c) for (_, q), t in x["W"].items() for c in t})} for s, x in X.items()},
          {f: sum(k[0] == f for k in need) for f in ("A0", "A3")})
    tl = {q: v[0][:20] for (s, q), v in load_lists("pooled").items() if s == 1 and ds.qs[q]["conv"] <= 2}
    write_bundle(OUT, "heldout", ds, need, S, check_pairs(sorted(tl), tl, S))
    json.dump({f: file_sha(f) for f in [*FROZEN, f"{OUT}/manifest.json"]}, open(f"{OUT}/FROZEN.json", "w"), indent=1)


def analyse(ds, X, S):
    ix, out, P = np.random.default_rng(1), {"settings": {}}, {}
    for sname, x in X.items():
        gold = {q: g for s in ds.settings[sname] for q, g in s.gold.items()}
        qs = sorted({q for _, q in x["A0"]})
        def m(key, fs):
            return np.array([np.mean([measure(ranked(x[key][s, q], *({c: S[f][q, c] for c in x[key][s, q]} for f in fs)), gold[q])
                                      for s in SEEDS], axis=0) for q in qs])
        a, w = m("A0", ("A0",)), m("W", ("A0", "A3"))
        d, conv = w - a, np.array([ds.qs[q]["conv"] for q in qs])
        bt = np.array([d[ix.integers(0, len(d), len(d))].mean(0) for _ in range(B)])
        byc = [d[conv == c] for c in sorted(set(conv))]
        cb = np.array([np.concatenate([byc[j] for j in ix.integers(0, len(byc), len(byc))]).mean(0) for _ in range(B)])
        r = {"n_q": len(qs), "bonus": x["g"]}
        for j, n in enumerate(NAMES):
            r[n] = {"A0": float(a[:, j].mean()), "W": float(w[:, j].mean()), "gain": float(d[:, j].mean()),
                    "ci": np.quantile(bt[:, j], [.025, .975]).tolist(), "p": _paired_p(w[:, j], a[:, j]),
                    "better": int((d[:, j] > 0).sum()), "worse": int((d[:, j] < 0).sum()),
                    "ci_by_conversation": np.quantile(cb[:, j], [.025, .975]).tolist()}
        r["hit@1_gain_each_conversation"] = {int(c): float(d[conv == c, 0].mean()) for c in sorted(set(conv))}
        out["settings"][sname], P[sname] = r, r["hit@1"]["p"]
    lo, hi = sorted(P, key=P.get)
    holm = {lo: min(1.0, 2 * P[lo])}
    holm[hi] = max(holm[lo], P[hi])
    for s, r in out["settings"].items():
        r["conditions"] = {"1 hit@1 interval above 0": r["hit@1"]["ci"][0] > 0, "2 Holm p < .05": holm[s] < .05, "holm_p": holm[s],
                           "3 recall@5 and recall@10 not more than 0.01 below A0": all(r[n]["gain"] >= -MARGIN - 1e-9 for n in NAMES[1:]),
                           "4 speed": "measured before the run"}
        r["passes 1-3"] = all(v for k, v in r["conditions"].items() if k[0] in "123")
    return out


def decide():
    for f, h in json.load(open(f"{OUT}/FROZEN.json")).items():
        assert file_sha(f) == h, f"{f} changed after the export: STOP"
    ds = bench_data.load("locomo")
    S = cached(ds)
    for (f, q, c), s in read_scores(OUT).items():
        assert (q, c) not in S[f]
        S[f][q, c] = s
    out = analyse(ds, shortlists(ds), S)
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(f"{RES}/decision.json", "x"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"export": export, "decide": decide}[sys.argv[1]]()
