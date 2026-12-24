"""
Laptop side of the Colab fp16 run (docs/TEACHER_SEARCH.md, "Colab run").

    python -m hybrid_memory.teacher_search_colab export     # colab_teacher/ + zip, from the unchanged lambda_teacher/ files
    python -m hybrid_memory.teacher_search_colab merge DIR  # check hashes -> results/teacher_search/colab_fp16/
    python -m hybrid_memory.teacher_search_colab stage1     # tables and decision, for the models that are there

The analysis and the decision rule are teacher_search's own.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import zipfile

import numpy as np

from . import teacher_search as ts
from .lambda_teacher import MODELS, Data

SRC, OUT, RES = "lambda_teacher", "colab_teacher", "results/teacher_search/colab_fp16"
KEYS = ("mem4b", "qwen4b")
NAMES = {"gte_mb": "gte_mb (now)", "mem4b": "MemReranker-4B (unverified)", "qwen4b": "Qwen3-Reranker-4B"}


def export():
    os.makedirs(OUT, exist_ok=True)
    names = ["texts.json", "pairs.npz", "manifest.json", "lambda_teacher.py"]
    for n in names:
        shutil.copyfile(f"{SRC}/{n}", f"{OUT}/{n}")
    shutil.copyfile(f"{os.path.dirname(__file__)}/colab_teacher.py", f"{OUT}/colab_teacher.py")
    Data(OUT)                                        # hashes still match
    with zipfile.ZipFile(f"{OUT}/colab_teacher.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for n in names + ["colab_teacher.py"]:
            z.write(f"{OUT}/{n}", f"colab_teacher/{n}")
    print("wrote", f"{OUT}/colab_teacher.zip", os.path.getsize(f"{OUT}/colab_teacher.zip"), "bytes")


def merge(src):
    data = Data(OUT)
    sel = data.stage == 1
    want_pairs = set(zip(data.q[sel].tolist(), data.c[sel].tolist()))
    os.makedirs(RES, exist_ok=True)
    for key in KEYS:
        f = f"{src}/scores_{key}_s1.npz"
        if not os.path.exists(f):
            print(f"{key}: no finished file")
            continue
        z = np.load(f)
        meta, m = json.loads(str(z["meta"])), MODELS[key]
        want = dict(texts_sha=data.texts_sha, pairs_sha=data.pairs_sha, repo=m["repo"], rev=m["rev"], dtype="float16", stage=1)
        assert {k: meta[k] for k in want} == want, f"{f}: made from other texts, model or precision"
        assert len(z["q"]) == len(want_pairs) and set(zip(z["q"].tolist(), z["c"].tolist())) == want_pairs, f
        assert np.isfinite(z["s"]).all(), f
        shutil.copyfile(f, f"{RES}/scores_{key}_s1.npz")
        print(f"{key}: {len(z['q']):,} pairs, hashes match")
    if os.path.exists(f"{src}/report.json"):
        shutil.copyfile(f"{src}/report.json", f"{RES}/gpu_report.json")


def stage1(S=None):
    if S is None:
        ts.RES = RES
        S = {k: ts.scores(k, (1,)) for k in ("gte_mb", *(k for k in KEYS if os.path.exists(f"{RES}/scores_{k}_s1.npz")))}
    r = ts.stage1(S)
    ci = lambda x: f"[{x[0]:+.3f}, {x[1]:+.3f}]"
    print("\n| teacher | found of 69 | gain, 95% interval | median rank | explored +1 correct | ordinary precision | ordinary recall | hit@1, top 20 | hit@1 gain | p |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in S:
        x, h = r[k], r[k]["merged_top20"]
        g = f"{x['found_share_gain']:+.3f} {ci(x['found_share_gain_ci'])}" if k != "gte_mb" else "-"
        hg = f"{h['gain']:+.3f} {ci(h['gain_ci'])} | {h['p']:.3f}" if k != "gte_mb" else "- | -"
        print(f"| {NAMES[k]} | {x['found']} (reporting half {x['found_reporting_half']} of {x['of_reporting_half']}) | {g} | "
              f"{x['gold_rank_median']:.0f} | {x['found']} of {x['explored_plus']} ({x['explored_precision']:.3f}) | "
              f"{x['ordinary_precision']:.3f} | {x['ordinary_recall']:.3f} | {h['hit1']:.3f} | {hg} |")
    new = [k for k in S if k != "gte_mb"]
    print("\n| condition | " + " | ".join(NAMES[k] for k in new) + " |\n|---|" + "---|" * len(new))
    for c in (r[new[0]]["conditions"] if new else ()):
        print(f"| {c} | " + " | ".join("met" if r[k]["conditions"][c] else "NOT met" for k in new) + " |")
    print("\n| type | n | " + " | ".join(NAMES[k] for k in S) + " |\n|---|---|" + "---|" * len(S))
    for t, (_, n) in sorted(r["gte_mb"]["by_type"].items(), key=lambda v: -v[1][1]):
        print(f"| {t} | {n} | " + " | ".join(str(r[k]["by_type"][t][0]) for k in S) + " |")
    print("\nDECISION", json.dumps(r["decision"]))
    return r


if __name__ == "__main__":
    if sys.argv[1] == "stage1":
        res = stage1()
        json.dump(res, open(f"{RES}/stage1.json", "w"), indent=1)
    else:
        {"export": export, "merge": merge}[sys.argv[1]](*sys.argv[2:])
