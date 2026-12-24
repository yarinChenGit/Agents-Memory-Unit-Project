"""
Laptop (CPU) cost and speed-up quality of the reranker candidates.

    python -m hybrid_memory.rr_speed KEY BACKEND [check]

One model + backend per process (clean peak memory). It scores 200 realistic
pairs (100 LoCoMo + 100 LIMIT tuning pairs, seed 0, from colab_rr/) after a
warm-up batch, in batches of 16, and records pairs/s for each half and the
peak working set (psutil peak_wset, includes loading). With `check` it also
scores the 500 pairs of colab_rr/check.npz, for the speed-up quality test
(vs the same model's torch fp32) and the laptop-vs-Colab test.
Output: results/reranker_choice/laptop/<key>_<backend>.json (+ .npy scores).
"""
import json
import os
import sys
import time

import numpy as np
import psutil

from .reranker_zoo import Scorer

SRC = "colab_rr"
OUT = "results/reranker_choice/laptop"


def texts(w):
    t = json.load(open(f"{SRC}/texts_{w}.json", encoding="utf-8"))
    return t["questions"], t["chunks"]


def sample(w, n, seed=0):
    z = np.load(f"{SRC}/pairs_{w}.npz")
    sel = np.random.default_rng(seed).choice(len(z["q"]), n, replace=False)
    qs, ch = texts(w)
    return [(qs[str(z["q"][i])], ch[str(z["c"][i])]) for i in sel]


def main(key, backend, check=False):
    os.makedirs(OUT, exist_ok=True)
    proc = psutil.Process()
    t0 = time.time()
    sc = Scorer(key, dtype="float32", device="cpu", backend=backend, batch_size=16)
    load_s = time.time() - t0
    res = {"key": key, "backend": backend, "load_s": load_s, "threads": __import__("torch").get_num_threads()}
    for w, name in (("work", "locomo"), ("work_limit", "limit")):
        p = sample(w, 100)
        sc.score(p[:16])                                   # warm-up
        t = time.time()
        sc.score(p)
        res[f"pairs_per_s_{name}"] = len(p) / (time.time() - t)
    if check:
        z = np.load(f"{SRC}/check.npz")
        tx = {w: texts(w) for w in ("work", "work_limit")}
        cp = [(tx[str(w)][0][str(a)], tx[str(w)][1][str(b)]) for w, a, b in zip(z["work"], z["q"], z["c"])]
        t = time.time()
        s = sc.score(cp)
        res["check_s"] = time.time() - t
        np.save(f"{OUT}/{key}_{backend}_check.npy", s)
    res["peak_rss_gb"] = proc.memory_info().peak_wset / 1e9
    res["truncated"] = sc.truncated
    json.dump(res, open(f"{OUT}/{key}_{backend}.json", "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3 and sys.argv[3] == "check")
