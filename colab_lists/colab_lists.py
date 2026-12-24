"""
Merged lists of the current system for all LoCoMo questions. The SNN lists are
built on Colab (CPU), BM25 and dense on the laptop: BM25 cuts exact ties at rank
50 with argpartition, whose choice depends on the machine, so BM25 lists made on
Colab differ from the ones behind the saved results.
Writes chunk ids and RRF scores only: no gold label is used and no metric computed.

    python -m hybrid_memory.colab_lists bundle     # laptop: colab_lists/*.zip, in parts small enough to upload
    python -m hybrid_memory.colab_lists run OUT    # Colab, in the unpacked folder: OUT/snn_<setting>.npz
    python -m hybrid_memory.colab_lists merge      # laptop, light: colab_lists/snn -> colab_lists/out

Same steps as hybrid_benchmark.run_setting (BM25 + dense + SNN, 50 each, tuned
settings, SNN seeds 1-3), but the whole merged list is kept, not the top 30.
"""
from __future__ import annotations

import json
import os
import sys
import time
import zipfile

import numpy as np

SEEDS, N_EACH, FOLDER = (1, 2, 3), 50, "colab_lists"
CODE = ("__init__", "bench_data", "retrievers", "fusion", "bm25", "dense", "embedding_store", "snn_memory", "colab_lists")
KW = ("n_pop", "pop_k", "group_norm", "ent_norm_power", "gains", "theta")


def bundle():
    os.makedirs(FOLDER, exist_ok=True)
    names = [f"hybrid_memory/{m}.py" for m in CODE] + ["work/chunks.json", "work/questions.json", "tuning/locomo.json"]
    with zipfile.ZipFile(f"{FOLDER}/lists_code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(n, n)
    raw = open("work/emb.f32", "rb").read()
    step = 8 * 2 ** 20
    for i in range(0, len(raw), step):
        with open(f"{FOLDER}/emb_part{i // step}.bin", "wb") as f:
            f.write(raw[i:i + step])
    print({f: os.path.getsize(f"{FOLDER}/{f}") for f in sorted(os.listdir(FOLDER))})


def run(out):
    """Colab: the SNN's own top 50 for every question, seeds 1-3"""
    from . import bench_data
    from .retrievers import snn_for
    os.makedirs(out, exist_ok=True)
    ds, tuned = bench_data.load("locomo"), json.load(open("tuning/locomo.json"))
    for sname, settings in ds.settings.items():
        rows = []
        for s in settings:
            for seed in SEEDS:
                snn = snn_for(ds, s, seed=seed, **{k: tuned[sname][k] for k in KW})
                for i in s.q_index:
                    rows += [(seed, i, r, c) for r, (c, _) in enumerate(snn.retrieve(ds.qs[i]["question"], ds.Q[i], top_k=N_EACH))]
        np.savez_compressed(f"{out}/snn_{sname}.npz", a=np.array(rows, np.int32))
        print(sname, "done", flush=True)
    print("LISTS DONE", flush=True)


def merge():
    """laptop: own BM25 and dense lists + the SNN lists -> colab_lists/out/lists_<setting>.npz"""
    from . import bench_data
    from .fusion import rrf
    from .retrievers import bm25_for, dense_for
    ds, tuned = bench_data.load("locomo"), json.load(open("tuning/locomo.json"))
    for sname, settings in ds.settings.items():
        t, w, rows, S = tuned[sname], tuned[sname]["rrf_weights"], [], {}
        for seed, q, _, c in np.load(f"{FOLDER}/snn/snn_{sname}.npz")["a"].tolist():
            S.setdefault((seed, q), []).append(c)
        for s in settings:
            bm, de = bm25_for(ds, s, t["bm25_k1"], t["bm25_b"]), dense_for(ds, s)
            for i in s.q_index:
                bl, dl = [c for c, _ in bm.search(ds.qs[i]["question"], N_EACH)], [c for c, _ in de.search(ds.Q[i], N_EACH)]
                for seed in SEEDS:
                    rows += [(seed, i, r, int(c), v) for r, (c, v) in
                             enumerate(rrf([bl, dl, S.get((seed, i), [])], weights=[w["bm25"], w["dense"], w["snn"]]))]
        a = np.array(rows, float)
        np.savez_compressed(f"{FOLDER}/out/lists_{sname}.npz", seed=a[:, 0].astype(np.int8), q=a[:, 1].astype(np.int32),
                            rank=a[:, 2].astype(np.int16), c=a[:, 3].astype(np.int32), x=a[:, 4])
        print(sname, len(S), "lists merged", flush=True)


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "run" else {"bundle": bundle, "merge": merge}[sys.argv[1]]()
