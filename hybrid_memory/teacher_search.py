"""
Laptop side of the teacher search (docs/TEACHER_SEARCH.md). Tuning questions only.

    python -m hybrid_memory.teacher_search export     # lambda_teacher/ bundle
    python -m hybrid_memory.teacher_search merge DIR  # check hashes, DIR/scores_*.npz -> results/teacher_search/
    python -m hybrid_memory.teacher_search stage1     # tables a, b, c and the stage 1 decision
    python -m hybrid_memory.teacher_search stage2 KEY # the final decision for one model

Sets, halves, reward rule, calibration, cross-fitting and the recalibrating
bootstrap are Phase A's own functions (context_teacher, context_boot).
No model is loaded here; nothing counts against the live budget.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tarfile

import numpy as np

from . import bench_data
from . import context_boot as cb
from . import context_teacher as ct
from .lambda_teacher import MODELS, Data
from .reranker_zoo import ZooCache
from .rr_choice import _paired_p

RES, OUT, B, BASE = "results/teacher_search", "lambda_teacher", 5000, "gte_mb"
MIN_FOUND, MIN_ORD, MIN_EXP = 18, 0.659, 0.50
UNVERIFIED = {"mem4b"}                 # training data not documented: cannot win on LoCoMo without the user's decision
REQ = """transformers==5.22.2
tokenizers==0.23.3
huggingface_hub==2.8.0
accelerate==1.12.0
bitsandbytes==0.49.2
numpy==2.5.5
safetensors==0.8.0
"""
SETUP = """#!/bin/bash
# one-time setup on the Lambda instance
set -e
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 "$HOME/venv"
source "$HOME/venv/bin/activate"
uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), round(torch.cuda.mem_get_info()[1] / 2**30, 1), 'GiB')"
df -h "$HOME" | tail -1
echo SETUP OK
"""


def load_sets():
    return json.load(open(ct.SETS))


def hidden(r):
    return bool(set(r["gold"]) & set(r["explored"]))


def export():
    sets, ds = load_sets(), bench_data.load("locomo")
    s1 = sorted({(int(q), c) for q, r in sets.items() for c in r["ordinary"] + (r["explored"] if hidden(r) else [])})
    s2 = sorted({(int(q), c) for q, r in sets.items() if not hidden(r) for c in r["explored"]})
    assert not set(s1) & set(s2)
    os.makedirs(OUT, exist_ok=True)
    k = np.array(s1 + s2, np.int64)
    st = np.r_[np.ones(len(s1), np.int64), np.full(len(s2), 2, np.int64)]
    np.savez(f"{OUT}/pairs.npz", q=k[:, 0], c=k[:, 1], stage=st)
    texts = {"questions": {str(q): ds.qs[q]["question"] for q in sorted(set(k[:, 0].tolist()))},
             "chunks": {str(c): ds.chunks[c]["text"] for c in sorted(set(k[:, 1].tolist()))}}
    raw = json.dumps(texts, ensure_ascii=True, sort_keys=True).encode()
    open(f"{OUT}/texts.json", "wb").write(raw)
    man = {"texts_sha": hashlib.sha256(raw).hexdigest(),
           "pairs_sha": hashlib.sha256(np.stack([k[:, 0], k[:, 1], st]).tobytes()).hexdigest(),
           "stage1_pairs": len(s1), "stage2_pairs": len(s2)}
    json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1)
    shutil.copyfile(f"{os.path.dirname(__file__)}/lambda_teacher.py", f"{OUT}/lambda_teacher.py")
    open(f"{OUT}/requirements.txt", "w", newline="\n").write(REQ)
    open(f"{OUT}/setup.sh", "w", newline="\n").write(SETUP)
    names = ["lambda_teacher.py", "manifest.json", "pairs.npz", "requirements.txt", "setup.sh", "texts.json"]
    with open(f"{OUT}/SHA256SUMS", "w", newline="\n") as f:
        for n in names:
            f.write(f"{hashlib.sha256(open(f'{OUT}/{n}', 'rb').read()).hexdigest()}  {n}\n")
    with tarfile.open(f"{OUT}/lambda_teacher.tar.gz", "w:gz") as t:
        for n in names + ["SHA256SUMS"]:
            t.add(f"{OUT}/{n}", f"lambda_teacher/{n}")
    print(json.dumps(man, indent=1))


def merge(src):
    data = Data(OUT)
    os.makedirs(RES, exist_ok=True)
    for key, m in MODELS.items():
        for stage in (1, 2):
            f = f"{src}/scores_{key}_s{stage}.npz"
            if not os.path.exists(f):
                continue
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            want = dict(texts_sha=data.texts_sha, pairs_sha=data.pairs_sha, repo=m["repo"], rev=m["rev"], dtype=m["dtype"], stage=stage)
            assert {k: meta[k] for k in want} == want, f"{f}: made from other texts or another model"
            sel = data.stage == stage
            assert len(z["q"]) == sel.sum() and set(zip(z["q"].tolist(), z["c"].tolist())) == \
                set(zip(data.q[sel].tolist(), data.c[sel].tolist())) and np.isfinite(z["s"]).all(), f
            shutil.copyfile(f, f"{RES}/scores_{key}_s{stage}.npz")
            print(f"{key} stage {stage}: {len(z['q']):,} pairs, hashes match; smallest yes/no probability {z['mass'].min():.3f}")
    if os.path.exists(f"{src}/report.json"):
        shutil.copyfile(f"{src}/report.json", f"{RES}/gpu_report.json")


def scores(key, stages):
    if key == BASE:
        ds = bench_data.load("locomo")
        return ZooCache(ds.work, ds.chunks, ds.qs, BASE).scores
    out = {}
    for s in stages:
        z = np.load(f"{RES}/scores_{key}_s{s}.npz")
        out.update(zip(zip(z["q"].tolist(), z["c"].tolist()), z["s"].astype(float).tolist()))
    return out


def items(sets, sc):
    its = ct.items(sets, sc)
    for x in its:
        x["og"], x["eg"] = x["og"].astype(bool), x["eg"].astype(bool)     # empty explored lists come out as float
    return its


def analyse(sets, S):
    """Phase A's cross-fitted counts, and its bootstrap with thresholds recalibrated in every resample"""
    H, thr, perq, order = {}, {}, {}, None
    for k, sc in S.items():
        its = items(sets, sc)
        halves = [[x for x in its if x["cal"]], [x for x in its if not x["cal"]]]
        order = [x["q"] for h in halves for x in h]
        H[k] = [(*cb.flat(h), cb.pad(h)) for h in halves]
        thr[k] = [ct.calibrate(h) for h in halves]
        for h, (F, _, E), th, other in zip(halves, H[k], thr[k], thr[k][::-1]):
            assert np.allclose(cb.fast_calibrate(F["oz"], F["o"], F["og"]), th)
            assert np.array_equal(cb.fast_counts(E, *other), ct.counts(h, *other))
        perq[k] = np.vstack([cb.fast_counts(H[k][i][2], *thr[k][1 - i]) for i in (0, 1)])
    rng, boot = np.random.default_rng(1), {k: np.zeros((B, 6)) for k in S}
    sizes = [len(H[BASE][i][1]) - 1 for i in (0, 1)]
    for b in range(B):
        draw = [rng.integers(0, n, n) for n in sizes]
        for k in S:
            th = []
            for i in (0, 1):
                F, at, _ = H[k][i]
                rows = np.concatenate([np.arange(at[j], at[j + 1]) for j in draw[i]])
                th.append(cb.fast_calibrate(F["oz"][rows], F["o"][rows], F["og"][rows]))
            for i in (0, 1):
                boot[k][b] += cb.fast_counts(H[k][i][2], *th[1 - i])[draw[i]].sum(0)
    div = lambda a, b: np.divide(a, b, out=np.full(np.shape(a), np.nan), where=np.asarray(b) > 0)
    ci = lambda x: [float(v) for v in np.quantile(x[np.isfinite(x)], [.025, .975])]
    fixed = np.random.default_rng(1).integers(0, len(order), (B, len(order)))
    res = {}
    for k, sc in S.items():
        t = perq[k].sum(0)
        rep = perq[k][sizes[0]:].sum(0)
        rk = [1 + sum(sc[(int(q), c)] > sc[(int(q), g)] for c in r["ordinary"] + r["explored"])
              for q, r in sets.items() for g in r["explored"] if g in r["gold"]]
        r = res[k] = {"found": int(t[3]), "of": int(t[5]), "found_reporting_half": int(rep[3]), "of_reporting_half": int(rep[5]),
                      "gold_rank_median": float(np.median(rk)), "gold_rank_mean": float(np.mean(rk)),
                      "ordinary_precision": float(div(t[0], t[1])), "ordinary_recall": float(t[0] / t[2]),
                      "ordinary_plus": int(t[1]), "explored_plus": int(t[4]), "explored_precision": float(div(t[3], t[4])),
                      "thresholds": thr[k]}
        if k != BASE:
            d = boot[k][:, 3] / np.maximum(boot[k][:, 5], 1) - boot[BASE][:, 3] / np.maximum(boot[BASE][:, 5], 1)
            r["found_share_gain"] = float((t[3] - perq[BASE].sum(0)[3]) / t[5])
            r["found_share_gain_ci"] = ci(d)
            x = (perq[k][:, [3, 5]][fixed].sum(1), perq[BASE][:, [3, 5]][fixed].sum(1))
            r["found_share_gain_ci_fixed_thresholds"] = ci(div(x[0][:, 0], x[0][:, 1]) - div(x[1][:, 0], x[1][:, 1]))
            r["ordinary_precision_gain_ci"] = ci(div(boot[k][:, 0], boot[k][:, 1]) - div(boot[BASE][:, 0], boot[BASE][:, 1]))
        ty = {}
        half = {q: thr[k][1 if sets[str(q)]["cal"] else 0] for q in order}
        for x in items(sets, sc):
            tt, fl = half[x["q"]]
            for j in np.flatnonzero(x["eg"]):
                v = ty.setdefault(x["types"][str(x["ec"][j])], [0, 0])
                v[0] += int(x["ez"][j] > tt and x["e"][j] > fl); v[1] += 1
        r["by_type"] = ty
        assert sum(v[0] for v in ty.values()) == r["found"]
    return res


def hit1(sets, S):
    """the merged top 20 reranked by each teacher: is the first chunk right?"""
    H = {}
    for k, sc in S.items():
        H[k] = np.array([min(r["ordinary"][:20], key=lambda c: (-sc[(int(q), c)], c)) in r["gold"] for q, r in sets.items()], float)
    idx = np.random.default_rng(1).integers(0, len(sets), (B, len(sets)))
    out = {}
    for k, h in H.items():
        d = h - H[BASE]
        out[k] = {"hit1": float(h.mean()), "gain": float(d.mean()),
                  "gain_ci": [float(v) for v in np.quantile(d[idx].mean(1), [.025, .975])], "p": _paired_p(h, H[BASE])}
    return out


def conditions(r):
    return {"found >= 18 of 69": r["found"] >= MIN_FOUND, "95% interval of the gain above 0": r["found_share_gain_ci"][0] > 0,
            "explored +1 precision >= 50%": r["explored_precision"] >= MIN_EXP,
            "ordinary +1 precision >= 0.659": r["ordinary_precision"] >= MIN_ORD}


def stage1(S=None):
    sets = load_sets()
    sets = {q: {**r, "explored": r["explored"] if hidden(r) else []} for q, r in sets.items()}
    S = S or {k: scores(k, (1,)) for k in (BASE, *MODELS)}
    res, h = analyse(sets, S), hit1(sets, S)
    for k in S:
        res[k]["merged_top20"] = h[k]
        if k != BASE:
            res[k]["conditions"] = conditions(res[k])
    ok = sorted((k for k in S if k != BASE and all(res[k]["conditions"].values())),
                key=lambda k: (-res[k]["found"], -res[k]["ordinary_precision"]))
    res["decision"] = {"pass_all_four": ok, "stage2_model": next((k for k in ok if k not in UNVERIFIED), None),
                       "best_is_unverified": bool(ok and ok[0] in UNVERIFIED)}
    return res


def stage2(key):
    sets = load_sets()
    r = analyse(sets, {BASE: scores(BASE, ()), key: scores(key, (1, 2))})
    r["conditions"] = conditions(r[key])
    r["accepted"] = all(r["conditions"].values())
    return r


def main():
    cmd = sys.argv[1]
    if cmd == "export":
        return export()
    if cmd == "merge":
        return merge(sys.argv[2])
    res = stage1() if cmd == "stage1" else stage2(sys.argv[2])
    json.dump(res, open(f"{RES}/{cmd}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
