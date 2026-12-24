"""
Colab (T4): score the step-8 pairs with gte_mb in fp32 (the precision the
order rule chose), resumable.

    python colab_gte.py check [OUT]   # rescore 500 cached tuning pairs, compare (~10 s)
    python colab_gte.py run [OUT]     # all pairs_<work>.npz, parts of 8,192 saved to OUT

Writes OUT/scores_gte_mb_<work>.npz and OUT/colab_gte_report.json.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reranker_zoo import Scorer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = "gte_mb"
PART = 8192


def check(out):
    d = json.load(open(f"{HERE}/check.json", encoding="utf-8"))
    sc = Scorer(KEY, dtype="float32", device="cuda", batch_size=64)
    pairs = [(d["texts"][w]["questions"][str(q)], d["texts"][w]["chunks"][str(c)]) for w, q, c, _ in d["pairs"]]
    s = sc.score(pairs)
    ref = np.array([p[3] for p in d["pairs"]], np.float32)
    diff = float(np.abs(s - ref).max())
    print(f"check: max |diff| vs cached tuning scores {diff:.2e} over {len(s)} pairs", flush=True)
    return diff


def run(out):
    rp = f"{out}/colab_gte_report.json"
    rep = json.load(open(rp)) if os.path.exists(rp) else {}
    rep["check_max_diff"] = check(out)
    sc = Scorer(KEY, dtype="float32", device="cuda", batch_size=64)
    for f in sorted(glob.glob(f"{HERE}/pairs_*.npz")):
        w = os.path.basename(f)[len("pairs_"):-4]
        final = f"{out}/scores_{KEY}_{w}.npz"
        if os.path.exists(final):
            print(f"{w}: done already", flush=True)
            continue
        t = json.load(open(f"{HERE}/texts_{w}.json", encoding="utf-8"))
        z = np.load(f)
        q, c = z["q"], z["c"]
        n = (len(q) + PART - 1) // PART
        t0, done = time.time(), 0
        for i in range(n):
            pf = f"{out}/part_{KEY}_{w}_{i}.npz"
            if os.path.exists(pf):
                continue
            sl = slice(i * PART, (i + 1) * PART)
            s = sc.score([(t["questions"][str(a)], t["chunks"][str(b)]) for a, b in zip(q[sl], c[sl])])
            assert np.isfinite(s).all()
            np.savez(pf, q=q[sl], c=c[sl], s=s)
            done += len(s)
            el = time.time() - t0
            print(f"  {w} part {i + 1}/{n}  {done / el:.0f} pairs/s  eta {(len(q) - (i + 1) * PART) / max(done / el, 1) / 60:.0f} min",
                  flush=True)
        parts = [np.load(f"{out}/part_{KEY}_{w}_{i}.npz") for i in range(n)]
        np.savez(final, q=np.concatenate([p["q"] for p in parts]), c=np.concatenate([p["c"] for p in parts]),
                 s=np.concatenate([p["s"] for p in parts]))
        for i in range(n):
            os.remove(f"{out}/part_{KEY}_{w}_{i}.npz")
        rep[w] = {"pairs": int(len(q)), "truncated_so_far": sc.truncated}
        json.dump(rep, open(rp, "w"), indent=1)
        print(f"{w}: {len(q):,} pairs done", flush=True)
    rep["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    rep["truncated"] = sc.truncated
    json.dump(rep, open(rp, "w"), indent=1)


if __name__ == "__main__":
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    check(out) if sys.argv[1] == "check" else run(out)
