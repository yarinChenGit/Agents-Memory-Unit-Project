"""
Step 3 (docs/ideas/PRE_3.md, sections 4 and 8): gte_mb scores on Lambda, fp32.

    python score_gte.py check          # 500 saved scores again; stops if one differs by more than 0.001
    python score_gte.py score OUT      # the check, then every pair of OUT/pairs.npz with OUT/texts.json

OUT/part_XXX.npy holds one finished block, so a stopped run continues. No gold label is in this folder.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TOL, BLOCK, FMT = 1e-3, 8192, ("A0", "A3")


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def load():
    import torch
    import transformers
    from reranker_zoo import MODELS, Scorer
    assert torch.cuda.is_available(), "no GPU"
    s = Scorer("gte_mb", dtype="float32", device="cuda", batch_size=64)
    assert next(s.model.parameters()).dtype == torch.float32
    return s, {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": transformers.__version__, "revision": MODELS["gte_mb"][1]}


def check(scorer):
    T = json.load(open(f"{HERE}/check_texts.json", encoding="utf-8"))
    k = json.load(open(f"{HERE}/check.json"))
    t = time.time()
    s = scorer.score([(T["questions"][str(q)], T["chunks"][f][str(c)]) for f, q, c, _ in k])
    d = np.abs(s - np.array([x[3] for x in k]))
    r = {"pairs": len(k), "seconds": round(time.time() - t, 1), "over_0.001": int((d > TOL).sum()), **{f"max_diff_{f}": float(d[[x[0] == f for x in k]].max()) for f in FMT}}
    print("check:", json.dumps(r), flush=True)
    if not np.isfinite(s).all() or d.max() > TOL:
        raise SystemExit("CHECK FAILED: the scores differ from the saved ones, no score may be used")
    print("CHECK OK", flush=True)
    return r


def score(out, scorer, info):
    P, T = np.load(f"{out}/pairs.npz"), json.load(open(f"{out}/texts.json", encoding="utf-8"))
    q, c, kind, fmt = (P[x].astype(int) for x in ("q", "c", "kind", "fmt"))
    parts, t0 = [], time.time()
    for a in range(0, len(q), BLOCK):
        f, i = f"{out}/part_{a // BLOCK:03d}.npy", range(a, min(a + BLOCK, len(q)))
        if not os.path.exists(f):
            s = scorer.score([(T["questions"][str(q[j])][kind[j]], T["chunks"][FMT[fmt[j]]][str(c[j])]) for j in i])
            np.save(f + ".tmp.npy", s)
            os.replace(f + ".tmp.npy", f)
            print(f"{i[-1] + 1} of {len(q)} pairs, {time.time() - t0:.0f} s", flush=True)
        parts.append(np.load(f))
        assert len(parts[-1]) == len(i) and np.isfinite(parts[-1]).all()
    np.savez(f"{out}/scores.npz", q=q, c=c, kind=kind, fmt=fmt, s=np.concatenate(parts).astype(np.float32),
             meta=json.dumps({**info, "pairs_sha256": sha(f"{out}/pairs.npz"), "texts_sha256": sha(f"{out}/texts.json"), "truncated": scorer.truncated}))
    print(f"scores.npz {sha(f'{out}/scores.npz')}, {len(q)} pairs, {scorer.truncated} cut, {time.time() - t0:.0f} s\nALL DONE", flush=True)


if __name__ == "__main__":
    scorer, info = load()
    print(json.dumps(info), flush=True)
    info["check"] = check(scorer)
    if sys.argv[1] == "score":
        score(sys.argv[2], scorer, info)
