"""
Colab (T4): score the merged top 20 with three context formats, gte_mb, fp32, resumable.

    python colab_ctx_rerank.py pilot OUT    # versions, 500-pair check against cached A0, speed -> time
    python colab_ctx_rerank.py run OUT      # the check again, then W1, W2, R3

OUT must be a new folder, or one this same run started. Every part stores the
sha256 of texts.json and pairs.npz; parts made from other texts stop the run.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PINS = {"transformers": "4.57.6", "huggingface_hub": "0.36.2", "tokenizers": "0.22.2"}
FORMATS, PART, TOL = ("W1", "W2", "R3"), 2048, 1e-3


def file_sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def save(f, **kw):
    np.savez(f + ".tmp.npz", **kw)
    os.replace(f + ".tmp.npz", f)


def main(cmd, out, scorer=None):
    assert cmd in ("pilot", "run")
    man = json.load(open(f"{HERE}/manifest.json"))
    for n in ("texts.json", "pairs.npz", "check.json"):
        assert file_sha(f"{HERE}/{n}") == man[n], f"{n} changed since the export"
    me = {"run": "ctx_rerank", "texts": man["texts.json"], "pairs": man["pairs.npz"], "rev": man["rev"], "dtype": "float32"}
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
    q, c = P["q"], P["c"]
    pairs = lambda f, a, b: [(T["questions"][str(i)], T["chunks"][f][str(j)]) for i, j in zip(a, b)]
    chk = json.load(open(f"{HERE}/check.json"))
    s = scorer.score(pairs("A0", [x[0] for x in chk], [x[1] for x in chk]))
    diff = float(np.abs(s - np.array([x[2] for x in chk])).max())
    print(f"check: max |diff| from cached A0 scores {diff:.2e} over {len(chk)} pairs; GPU {gpu}", flush=True)
    assert diff <= TOL, "scores do not match the cached ones: STOP and report"
    if cmd == "pilot":
        tot, sel = 0.0, np.random.default_rng(1).choice(len(q), min(1024, len(q)), replace=False)
        for f in FORMATS:
            t = time.time(); scorer.score(pairs(f, q[sel], c[sel])); r = len(sel) / (time.time() - t)
            tot += len(q) / r
            print(f"{f}: {r:.0f} pairs/s, {len(q):,} pairs about {len(q) / r / 60:.1f} min", flush=True)
        print(f"PILOT SUMMARY: full run about {tot / 60:.0f} min")
        return
    n = (len(q) + PART - 1) // PART
    for f in FORMATS:
        final, meta = f"{out}/scores_{f}.npz", json.dumps({**me, "format": f})
        if os.path.exists(final):
            assert str(np.load(final)["meta"]) == meta, f"{final} was made from other texts: STOP"
            print(f"{f}: done already", flush=True)
            continue
        parts = []
        for i in range(n):
            pf, sl = f"{out}/part_{f}_{i}.npz", slice(i * PART, (i + 1) * PART)
            if not os.path.exists(pf):
                s = scorer.score(pairs(f, q[sl], c[sl]))
                assert np.isfinite(s).all()
                save(pf, q=q[sl], c=c[sl], s=s, meta=meta)
                print(f"  {f} part {i + 1}/{n}", flush=True)
            z = np.load(pf)
            assert str(z["meta"]) == meta and np.array_equal(z["q"], q[sl]) and np.array_equal(z["c"], c[sl]), f"{pf}: STOP"
            parts.append(z["s"])
        save(final, q=q, c=c, s=np.concatenate(parts), meta=meta)
        print(f"{f}: {len(q):,} pairs done", flush=True)
    json.dump({"check_max_diff": diff, "gpu": gpu, "truncated_this_session": scorer.truncated, **me},
              open(f"{out}/report.json", "w"), indent=1)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
