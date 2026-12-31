"""
Colab (T4): the missing A3 scores for Step 0, gte_mb, fp32.

    python score_step0.py out      # 500-pair check first, then the A3 pairs; ends with ALL DONE

Refuses changed files and other package versions. Prints no result, only progress.
"""
import hashlib
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PINS = {"transformers": "4.57.6", "huggingface_hub": "0.36.2", "tokenizers": "0.22.2"}
FILES, TOL = ("texts.json", "pairs.npz", "check.json", "reranker_zoo.py"), 1e-3


def file_sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def main(out, scorer=None):
    man = json.load(open(f"{HERE}/manifest.json"))
    for n in FILES:
        assert file_sha(f"{HERE}/{n}") == man[n], f"{n} changed since the export"
    assert not os.path.exists(out) or not os.listdir(out), f"{out} already has files: use a new folder"
    os.makedirs(out, exist_ok=True)
    gpu, vers = "test", {}
    if scorer is None:
        for m, v in PINS.items():
            vers[m] = importlib.import_module(m).__version__
            assert vers[m] == v, f"{m} is {vers[m]}, expected {v}"
        import torch
        from reranker_zoo import MODELS, Scorer
        assert torch.cuda.is_available(), "no GPU: Runtime > Change runtime type > T4"
        assert MODELS["gte_mb"][1] == man["rev"]
        gpu, vers["torch"] = torch.cuda.get_device_name(0), torch.__version__
        scorer = Scorer("gte_mb", dtype="float32", device="cuda", batch_size=64)
    print("versions", vers, "GPU", gpu, flush=True)
    T = json.load(open(f"{HERE}/texts.json", encoding="utf-8"))
    pairs = lambda F, a, b: [(T["questions"][str(i)], T["chunks"][f][str(j)]) for f, i, j in zip(F, a, b)]
    k = json.load(open(f"{HERE}/check.json"))
    d = np.abs(scorer.score(pairs(*zip(*[x[:3] for x in k]))) - np.array([x[3] for x in k]))
    diff = {f: float(d[[x[0] == f for x in k]].max()) for f in ("A0", "A3")}
    print(f"check: {len(k)} pairs, max |diff| A0 {diff['A0']:.2e}, A3 {diff['A3']:.2e}", flush=True)
    assert np.isfinite(d).all() and max(diff.values()) <= TOL, "scores do not match the cached ones: STOP and report"
    P = np.load(f"{HERE}/pairs.npz")
    q, c = P["q"], P["c"]
    t = time.time()
    s = scorer.score(pairs(["A3"] * len(q), q, c))
    assert len(s) == len(q) and np.isfinite(s).all()
    meta = {**{x: man[x] for x in ("run", "rev", "texts.json", "pairs.npz", "check.json")}, "dtype": "float32", "batch": 64,
            "gpu": gpu, "versions": vers, "check_max_diff": diff, "n_check": len(k), "n_pairs": len(q),
            "truncated": getattr(scorer, "truncated", 0), "seconds": round(time.time() - t, 1),
            "utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    np.savez(f"{out}/scores.npz", q=q, c=c, A3=s, meta=json.dumps(meta))
    json.dump(meta, open(f"{out}/report.json", "w"), indent=1)
    print(f"{len(q)} pairs, truncated {meta['truncated']}, scores.npz sha256 {file_sha(f'{out}/scores.npz')}\nALL DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
