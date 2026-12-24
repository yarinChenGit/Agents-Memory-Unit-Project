"""
Colab (T4): score the context formats with gte_mb in fp32, resumable.

    python colab_ctx.py pilot OUT    # versions, 500-pair check against cached A0, speed -> time estimate
    python colab_ctx.py run OUT      # the check again, then A1, A2, A3 in parts saved to OUT (Google Drive)

Writes OUT/scores_<format>.npz and OUT/report.json. Stops if the check differs
by more than 0.001 or a library version is not the pinned one.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PINS = {"transformers": "4.57.6", "huggingface_hub": "0.36.2", "tokenizers": "0.22.2"}
FORMATS, PART, TOL = ("A1", "A2", "A3"), 8192, 1e-3


def main(cmd, out):
    import importlib
    for m, v in PINS.items():
        got = importlib.import_module(m).__version__
        assert got == v, f"{m} is {got}, expected {v}"
    import torch
    from reranker_zoo import Scorer
    assert torch.cuda.is_available(), "choose a T4 GPU runtime"
    os.makedirs(out, exist_ok=True)
    T = json.load(open(f"{HERE}/texts.json", encoding="utf-8"))
    P = np.load(f"{HERE}/pairs.npz")
    q, c = P["q"], P["c"]
    sc = Scorer("gte_mb", dtype="float32", device="cuda", batch_size=64)

    def pairs(f, a, b):
        return [(T["questions"][str(i)], T["chunks"][f][str(j)]) for i, j in zip(a, b)]
    chk = json.load(open(f"{HERE}/check.json"))
    s = sc.score(pairs("A0", [x[0] for x in chk], [x[1] for x in chk]))
    diff = float(np.abs(s - np.array([x[2] for x in chk])).max())
    print(f"check: max |diff| from cached A0 scores {diff:.2e} over {len(chk)} pairs; GPU {torch.cuda.get_device_name(0)}", flush=True)
    assert diff <= TOL, "scores do not match the cached ones: stop and report"
    if cmd == "pilot":
        tot, sel = 0.0, np.random.default_rng(1).choice(len(q), 2048, replace=False)
        for f in FORMATS:
            t = time.time()
            sc.score(pairs(f, q[sel], c[sel]))
            r = len(sel) / (time.time() - t)
            tot += len(q) / r
            print(f"{f}: {r:.0f} pairs/s, {len(q):,} pairs about {len(q) / r / 60:.1f} min", flush=True)
        print(f"FULL RUN about {tot / 60:.0f} min")
        return
    rep = {"check_max_diff": diff, "gpu": torch.cuda.get_device_name(0)}
    n = (len(q) + PART - 1) // PART
    for f in FORMATS:
        final = f"{out}/scores_{f}.npz"
        if os.path.exists(final):
            print(f"{f}: done already", flush=True)
            continue
        t0, done = time.time(), 0
        for i in range(n):
            pf, sl = f"{out}/part_{f}_{i}.npz", slice(i * PART, (i + 1) * PART)
            if os.path.exists(pf):
                continue
            s = sc.score(pairs(f, q[sl], c[sl]))
            assert np.isfinite(s).all()
            np.savez(pf + ".tmp.npz", q=q[sl], c=c[sl], s=s)
            os.replace(pf + ".tmp.npz", pf)
            done += len(s)
            r = done / (time.time() - t0)
            print(f"  {f} part {i + 1}/{n}  {r:.0f} pairs/s  eta {(len(q) - min(len(q), (i + 1) * PART)) / r / 60:.0f} min", flush=True)
        parts = [np.load(f"{out}/part_{f}_{i}.npz") for i in range(n)]
        np.savez(final, **{k: np.concatenate([p[k] for p in parts]) for k in ("q", "c", "s")})
        print(f"{f}: {len(q):,} pairs done", flush=True)
    rep["truncated"] = sc.truncated
    json.dump(rep, open(f"{out}/report.json", "w"), indent=1)
    print("ALL DONE", rep)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
