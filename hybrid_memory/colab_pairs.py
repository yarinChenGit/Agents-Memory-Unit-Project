"""
Colab (T4): score a fixed set of (format, question, chunk) pairs with gte_mb, fp32, resumable.
Used by bonus_test and heldout_check; each has its own bundle folder.

    python colab_pairs.py pilot OUT    # versions, check against cached scores, speed -> time
    python colab_pairs.py run OUT      # the check again, then all pairs; ends with ALL DONE

OUT must be new, or started by this same bundle. Prints no result, only progress.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FILES, PART, TOL = ("texts.json", "pairs.npz", "check.json"), 2048, 1e-3


def main(cmd, out, scorer=None):
    from colab_ctx_rerank import PINS, file_sha, save
    assert cmd in ("pilot", "run")
    man = json.load(open(f"{HERE}/manifest.json"))
    for n in FILES:
        assert file_sha(f"{HERE}/{n}") == man[n], f"{n} changed since the export"
    me = {k: man[k] for k in ("run", "texts.json", "pairs.npz", "rev")}
    me["dtype"] = "float32"
    if os.path.exists(f"{out}/RUN.json"):
        assert json.load(open(f"{out}/RUN.json")) == me, f"{out} belongs to another run: use a new folder"
    else:
        assert not os.path.exists(out) or not os.listdir(out), f"{out} already has files: use a new folder"
        os.makedirs(out, exist_ok=True)
        json.dump(me, open(f"{out}/RUN.json", "w"), indent=1)
    gpu = "test"
    if scorer is None:
        import importlib
        for m, v in PINS.items():
            got = importlib.import_module(m).__version__
            assert got == v, f"{m} is {got}, expected {v}: restart the session after the install cell"
        import torch
        from reranker_zoo import MODELS, Scorer
        assert torch.cuda.is_available(), "no GPU: Runtime > Change runtime type > T4"
        assert MODELS["gte_mb"][1] == man["rev"]
        gpu = torch.cuda.get_device_name(0)
        scorer = Scorer("gte_mb", dtype="float32", device="cuda", batch_size=64)
    T = json.load(open(f"{HERE}/texts.json", encoding="utf-8"))
    P = np.load(f"{HERE}/pairs.npz")
    f, q, c = P["f"], P["q"], P["c"]
    pairs = lambda F, a, b: [(T["questions"][str(i)], T["chunks"][k][str(j)]) for k, i, j in zip(F, a, b)]
    k = json.load(open(f"{HERE}/check.json"))
    diff = float(np.abs(scorer.score(pairs(*zip(*[x[:3] for x in k]))) - np.array([x[3] for x in k])).max())
    print(f"check: max |diff| from cached scores {diff:.2e} over {len(k)} pairs; GPU {gpu}", flush=True)
    assert diff <= TOL, "scores do not match the cached ones: STOP and report"
    if cmd == "pilot":
        sel = np.random.default_rng(1).choice(len(q), min(1024, len(q)), replace=False)
        t = time.time()
        scorer.score(pairs(f[sel], q[sel], c[sel]))
        r = len(sel) / (time.time() - t)
        print(f"PILOT SUMMARY: {r:.0f} pairs/s, {len(q):,} pairs, full run about {len(q) / r / 60:.1f} min", flush=True)
        return
    meta, parts, n = json.dumps(me), [], (len(q) + PART - 1) // PART
    for i in range(n):
        pf, sl = f"{out}/part_{i}.npz", slice(i * PART, (i + 1) * PART)
        if not os.path.exists(pf):
            s = scorer.score(pairs(f[sl], q[sl], c[sl]))
            assert np.isfinite(s).all()
            save(pf, s=s, meta=meta)
            print(f"  part {i + 1}/{n}", flush=True)
        z = np.load(pf)
        assert str(z["meta"]) == meta and len(z["s"]) == len(q[sl]), f"{pf}: STOP"
        parts.append(z["s"])
    save(f"{out}/scores.npz", fmt=f, q=q, c=c, s=np.concatenate(parts), meta=meta)
    json.dump({"check_max_diff": diff, "gpu": gpu, "truncated": scorer.truncated, **me}, open(f"{out}/report.json", "w"), indent=1)
    print(f"{len(q):,} pairs\nALL DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
