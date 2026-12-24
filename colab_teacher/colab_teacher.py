"""
Free Colab T4: stage 1 of the teacher search in fp16, resumable.

    python colab_teacher.py pilot OUT    # card checks + speed -> time estimate
    python colab_teacher.py run OUT      # MemReranker-4B completely, then Qwen3-Reranker-4B

Same scorer, prompts, pairs, card checks and part files as lambda_teacher.py;
only the precision (fp16) and the list of models differ. Only scores go to OUT
(Google Drive); the models stay on Colab's local disk.
"""
import builtins
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["HF_HOME"] = "/content/hf"                # before transformers is imported: never on Drive
import lambda_teacher as lt  # noqa: E402

PINS = {"transformers": "5.22.2", "tokenizers": "0.23.3", "huggingface_hub": "2.8.0", "accelerate": "1.12.0"}
KEYS = ("mem4b", "qwen4b")                           # this order: one full result survives a disconnect
MODELS = {k: {**lt.MODELS[k], "dtype": "float16"} for k in KEYS}


def claim(out, data):
    """OUT must be new, or a folder this same run started"""
    me = {"run": "teacher_search_colab_fp16", "texts_sha": data.texts_sha, "pairs_sha": data.pairs_sha,
          "models": {k: [m["repo"], m["rev"], m["dtype"]] for k, m in MODELS.items()}}
    f = f"{out}/RUN.json"
    if os.path.exists(f):
        assert json.load(open(f)) == me, f"{out} belongs to another run: use a new folder"
    else:
        assert not os.path.exists(out) or not os.listdir(out), f"{out} already has files: use a new folder"
        os.makedirs(out, exist_ok=True)
        json.dump(me, open(f, "w"), indent=1)


def pilot(out, data):
    import torch
    total = 0.0
    for key in KEYS:
        torch.cuda.reset_peak_memory_stats()
        t = time.time(); sc = lt.Scorer(key); load = time.time() - t
        rep = lt.check(sc, data)
        idx = np.flatnonzero(data.stage == 1)
        ids = sc.ids(data.pairs(idx))
        L = np.array([len(x) for x in ids])
        order = np.argsort(L, kind="stable")
        sel = np.concatenate([order[s:s + 48] for s in np.linspace(0, len(order) - 48, 8).astype(int)])
        sample = [ids[i] for i in sel]
        sc.score(sample[:48])
        t = time.time(); sc.score(sample); rate = L[sel].sum() / (time.time() - t)
        est = L.sum() / rate
        peak = torch.cuda.max_memory_allocated() / 2**30
        total += load + est
        lt.report(out, key, pilot={**rep, "load_s": load, "tokens_per_s": float(rate), "stage1_min": est / 60, "peak_gib": peak})
        print(f"{key}: download and load {load / 60:.1f} min, scoring {len(idx):,} pairs about {est / 60:.0f} min, peak {peak:.1f} GiB", flush=True)
        sc.model = None; del sc; lt.free()
    print(f"PILOT SUMMARY: GPU {torch.cuda.get_device_name(0)}; full run about {total / 60:.0f} min in a new session, downloads included")


def main():
    cmd, out = sys.argv[1], sys.argv[2]
    assert cmd in ("pilot", "run")
    import importlib
    for m, v in PINS.items():
        got = importlib.import_module(m).__version__
        assert got == v, f"{m} is {got}, expected {v}"
    import torch
    assert torch.cuda.is_available(), "no GPU: Runtime > Change runtime type > T4"
    lt.MODELS = MODELS
    data = lt.Data(HERE)
    claim(out, data)
    if cmd == "pilot":
        return pilot(out, data)
    lt.print = lambda *a, **k: None if a and "TERMINATE" in str(a[0]) else builtins.print(*a, **k)   # Lambda-only message
    for key in KEYS:                                 # one model finishes, final file included, before the next loads
        lt.run(out, [key], 1, data)
        print(f"{key} COMPLETE: {out}/scores_{key}_s1.npz", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
