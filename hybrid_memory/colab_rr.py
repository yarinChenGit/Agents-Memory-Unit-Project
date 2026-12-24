"""
Colab (T4) scoring of the reranker candidates on the tuning pairs.

    python colab_rr.py pilot [OUT]           # 256 LoCoMo + 256 LIMIT pairs per model -> time estimate
    python colab_rr.py run [OUT] [keys...]   # all checks + all pairs, resumable

OUT (default: this folder) should be on Google Drive so a disconnect loses at
most one part (PART pairs). Per model it writes
  fp_<key>.npz            fp16 and fp32 scores of check.npz (500 pairs) and a
                          second fp32 pass of the first 100 (determinism)
  part_<key>_<work>_<i>.npz   resumable parts, merged into scores_<key>_<work>.npz
and colab_report.json (precision chosen, fp16 check, determinism, pairs/s,
peak GPU memory). Precision rule: fp32 if fp16 moves any card score by more
than 0.01 or changes any order inside a check question.
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reranker_zoo import MODELS, Scorer, card_score  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WORKS = ("work", "work_limit")
PART = 4096
BATCH = {"qwen4b": 8, "qwen06": 32, "yuanbao06": 32}


def load_texts(w):
    t = json.load(open(f"{HERE}/texts_{w}.json", encoding="utf-8"))
    return t["questions"], t["chunks"]


TEXTS = {}


def pairs_of(w, q, c):
    if w not in TEXTS:
        TEXTS[w] = load_texts(w)
    qs, ch = TEXTS[w]
    return [(qs[str(a)], ch[str(b)]) for a, b in zip(q, c)]


def check_pairs():
    z = np.load(f"{HERE}/check.npz")
    out, groups = [], []
    for w, a, b in zip(z["work"], z["q"], z["c"]):
        out += pairs_of(str(w), [a], [b])
        groups.append((str(w), int(a)))
    return out, groups


def order_changes(a, b, groups):
    n = 0
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        n += int(not np.array_equal(np.argsort(-a[idx], kind="stable"), np.argsort(-b[idx], kind="stable")))
    return n


def scorer(key, dtype):
    torch.cuda.empty_cache()
    return Scorer(key, dtype=dtype, device="cuda", batch_size=BATCH.get(key, 64))


def pilot(out):
    rows = {}
    for key in MODELS:
        sc = scorer(key, "float16")
        tot = 0.0
        for w in WORKS:
            z = np.load(f"{HERE}/pairs_{w}.npz")
            rng = np.random.default_rng(0)
            sel = rng.choice(len(z["q"]), min(256, len(z["q"])), replace=False)
            p = pairs_of(w, z["q"][sel], z["c"][sel])
            sc.score(p[:16]); torch.cuda.synchronize()
            t = time.time(); sc.score(p); torch.cuda.synchronize()
            rate = len(p) / (time.time() - t)
            tot += len(z["q"]) / rate
            rows[f"{key}/{w}"] = rate
            print(f"{key:10s} {w:10s} fp16 {rate:7.1f} pairs/s", flush=True)
        rows[key] = tot
        print(f"{key:10s} all pairs fp16 about {tot / 60:.1f} min (fp32 about 2-3x that)", flush=True)
        del sc
    print(f"TOTAL fp16 about {sum(v for k, v in rows.items() if '/' not in k) / 60:.0f} min plus loading")
    json.dump(rows, open(f"{out}/pilot.json", "w"), indent=1)


def run(out, keys):
    rp = f"{out}/colab_report.json"
    rep = json.load(open(rp)) if os.path.exists(rp) else {}
    cp, groups = check_pairs()
    for key in keys:
        if rep.get(key, {}).get("done"):
            print(f"{key}: done already"); continue
        t0 = time.time()
        r = rep.get(key, {})
        f = f"{out}/fp_{key}.npz"
        if not os.path.exists(f):
            sc = scorer(key, "float16")
            s16 = sc.score(cp); s16b = sc.score(cp[:100])
            del sc
            try:
                sc = scorer(key, "float32")
                s32 = sc.score(cp); s32b = sc.score(cp[:100])
                del sc
            except torch.cuda.OutOfMemoryError:            # the 4B in fp32 (~16 GB) does not fit a T4
                sc = None
                torch.cuda.empty_cache()
                s32, s32b = s16, s16b
                r["fp32_does_not_fit"] = True
            np.savez(f, s32=s32, s32b=s32b, s16=s16, fit=not r.get("fp32_does_not_fit", False))
        z = np.load(f)
        s32, s32b, s16 = z["s32"], z["s32b"], z["s16"]
        if not bool(z["fit"]):
            r["fp32_does_not_fit"] = True
        bad = int((~np.isfinite(s16)).sum() + (~np.isfinite(s32)).sum())
        dp = float(np.abs(card_score(s16) - card_score(s32)).max())
        dz = float(np.abs(s16 - s32).max())
        oc = order_changes(s16, s32, groups)
        r.update(fp16_max_dp=dp, fp16_max_draw=dz, fp16_order_changes=oc, n_check_questions=len(set(groups)),
                 nan_inf=bad, determinism_max_draw=float(np.abs(s32[:100] - s32b).max()))
        prec = "float32" if (dp > 0.01 or oc > 0 or bad) else "float16"
        if r.get("fp32_does_not_fit"):
            prec = "float16"                                # flagged in the report: no fp32 reference
            print(f"{key}: fp32 does not fit the GPU; fp16 kept and flagged (check numbers are fp16 vs fp16)")
        r["precision"] = prec
        print(f"{key}: fp16 max dp {dp:.4f} (raw {dz:.4f}), order changes {oc}/{len(set(groups))}, "
              f"nan/inf {bad}, determinism {r['determinism_max_draw']:.2e} -> {prec}", flush=True)
        rep[key] = r; json.dump(rep, open(rp, "w"), indent=1)
        sc = scorer(key, prec)
        torch.cuda.reset_peak_memory_stats()
        n_done, t_sc = 0, 0.0
        for w in WORKS:
            final = f"{out}/scores_{key}_{w}.npz"
            if os.path.exists(final):
                continue
            z = np.load(f"{HERE}/pairs_{w}.npz")
            q, c = z["q"], z["c"]
            nparts = (len(q) + PART - 1) // PART
            for i in range(nparts):
                pf = f"{out}/part_{key}_{w}_{i}.npz"
                if os.path.exists(pf):
                    continue
                sl = slice(i * PART, (i + 1) * PART)
                t = time.time()
                s = sc.score(pairs_of(w, q[sl], c[sl]))
                t_sc += time.time() - t; n_done += len(s)
                assert np.isfinite(s).all(), f"{key} {w} part {i}: NaN/inf"
                np.savez(pf, q=q[sl], c=c[sl], s=s)
                print(f"  {key} {w} part {i + 1}/{nparts} [{time.time() - t0:.0f}s]", flush=True)
            parts = [np.load(f"{out}/part_{key}_{w}_{i}.npz") for i in range(nparts)]
            np.savez(final, q=np.concatenate([p["q"] for p in parts]), c=np.concatenate([p["c"] for p in parts]),
                     s=np.concatenate([p["s"] for p in parts]))
            for i in range(nparts):
                os.remove(f"{out}/part_{key}_{w}_{i}.npz")
        if n_done:
            r["pairs_per_s_t4"] = n_done / t_sc
        r["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
        r["truncated"] = sc.truncated
        r["done"] = True
        rep[key] = r; json.dump(rep, open(rp, "w"), indent=1)
        print(f"{key}: done, {r.get('pairs_per_s_t4', 0):.0f} pairs/s, peak {r['peak_gpu_gb']:.1f} GB, "
              f"truncated {sc.truncated} [{time.time() - t0:.0f}s]", flush=True)
        del sc


if __name__ == "__main__":
    cmd = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else HERE
    os.makedirs(out, exist_ok=True)
    if cmd == "pilot":
        pilot(out)
    else:
        run(out, sys.argv[3:] or list(MODELS))
