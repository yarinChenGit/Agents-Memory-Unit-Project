"""
Threshold (theta) exploration: rerun the theta-dependent rows of the hybrid
benchmark with ONE change, the SNN's relative firing threshold theta. Every
other setting comes from tuning/<dataset>.json unchanged. This is exploration,
not tuning: theta is not re-chosen from these runs.

Usage (cmd, from the project folder):
    python results/theta_0.2/theta_experiment.py limit_small theta=0.2 [dry] [norerank]
    python results/theta_0.2/theta_experiment.py locomo      theta=0.2
    python results/theta_0.2/theta_experiment.py limit       theta=0.2
    python results/theta_0.2/theta_experiment.py <ds> theta=0.2 trace=<q> [setting=pooled]

Only "SNN all groups" (the SNN as used in the system) and "BM25 + dense + SNN
(RRF)" depend on theta; BM25, dense, BM25 + dense and the SNN ablations (which
run at theta 1e-3) are unchanged and are read from results/<dataset>_*.

theta only decides HOW MANY address neurons fire (those with normalised
current I' > theta); the firing ORDER is the order of the input current and
does not depend on theta. So each question's current is computed once per
seed and both lists (tuned theta and the new theta) are read from it. The
tuned-theta lists are checked against results/<dataset>_perq.csv (top 10).

Writes to results/theta_<theta>/ only:
  <ds>_results.json   means (+- std over seeds 1..3), report / tune / all questions
  <ds>_perq.csv       one row per question, method and seed (same columns as the main perq csv)
  <ds>_firing.csv     per question and seed: address neurons above theta (tuned and new),
                      list length, and whether the global inhibition (top_k) cut the list
  rerank_extra_<ds>.npz   reranker scores for pairs the main cache did not have
                          (the main cache in work*/ is read, never written)
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402

from hybrid_memory import bench_data  # noqa: E402
from hybrid_memory.bench_data import metric_names, metrics  # noqa: E402
from hybrid_memory.fusion import rrf  # noqa: E402
from hybrid_memory.hybrid_benchmark import (PROPOSED, RERANK_MAXLEN, STANDARD, aggregate,  # noqa: E402
                                            snn_kwargs)
from hybrid_memory.rerank import BenchReranker  # noqa: E402
from hybrid_memory.retrievers import bm25_for, dense_for, snn_for  # noqa: E402

SNN = "SNN all groups"
METHODS = (SNN, PROPOSED)


class ExtraCacheReranker(BenchReranker):
    """Reads the main cache; new scores go to a separate file in the theta folder."""

    def __init__(self, extra_path, *a, **kw):
        super().__init__(*a, **kw)
        self.main_keys = set(self.scores)
        self.path = extra_path
        if os.path.exists(extra_path):
            z = np.load(extra_path)
            if int(z["n_chunks"]) == len(self.chunks) and int(z["n_questions"]) == len(self.qs):
                extra = {(int(a), int(b)): float(s) for a, b, s in zip(z["q"], z["c"], z["s"])}
                self.scores.update(extra)
                print(f"extra reranker cache: {len(extra):,} scores loaded from {extra_path}")

    def _save(self):
        new = {k: v for k, v in self.scores.items() if k not in self.main_keys}
        keys = np.array(list(new.keys()), dtype=np.int64).reshape(-1, 2)
        tmp = self.path + ".tmp.npz"
        np.savez(tmp, q=keys[:, 0], c=keys[:, 1], s=np.array(list(new.values()), dtype=np.float32),
                 n_chunks=len(self.chunks), n_questions=len(self.qs))
        for attempt in range(10):
            try:
                return os.replace(tmp, self.path)
            except PermissionError:
                time.sleep(1 + attempt)
        os.replace(tmp, self.path)


def snn_list(snn, I, theta, top_k):
    """Exactly FeatureSNNMemory.retrieve, from a precomputed current I.
    Returns (ranked chunk_ids, number of address neurons above theta)."""
    snn.theta = theta
    t = snn.spike_times(I)
    fin = np.flatnonzero(np.isfinite(t))
    n_above = len(fin)
    if n_above == 0:
        return [], 0
    k = min(top_k, n_above)
    if n_above > k:
        tk = np.partition(t[fin], k - 1)[k - 1]
        fin = fin[t[fin] <= tk]
    order = fin[np.lexsort((fin, t[fin]))][:k]
    return [int(c) for c in order], n_above


def out_dir(theta):
    d = f"results/theta_{theta:g}"
    os.makedirs(d, exist_ok=True)
    return d


def run(name, theta, seeds=3, rerank=True, dry=False):
    ds = bench_data.load(name)
    tuned_all = json.load(open(f"tuning/{name}.json"))
    seed_list = tuple(range(1, seeds + 1))
    mnames = metric_names(ds.ks)
    d = out_dir(theta)
    records, firing, pending, check = [], [], [], {}
    t0 = time.time()
    for sname, settings in ds.settings.items():
        tuned = tuned_all[sname if sname in tuned_all else next(iter(tuned_all))]
        w, th0, depth = tuned["rrf_weights"], tuned["theta"], ds.n_each
        print(f"{name} / {sname}: tuned theta {th0:g} -> theta {theta:g}; other settings unchanged "
              f"{json.dumps({k: v for k, v in tuned.items() if k != 'theta'})}", flush=True)
        for s in settings:
            t1 = time.time()
            bm = bm25_for(ds, s, tuned["bm25_k1"], tuned["bm25_b"])
            de = dense_for(ds, s)
            base = {i: ([c for c, _ in bm.search(ds.qs[i]["question"], depth)],
                        [c for c, _ in de.search(ds.Q[i], depth)]) for i in s.q_index}
            for seed in seed_list:
                snn = snn_for(ds, s, seed=seed, **snn_kwargs(tuned))
                for i in s.q_index:
                    I = snn.input_current(snn.encode_query(ds.qs[i]["question"], ds.Q[i]))
                    bl, dl = base[i]
                    out = {}
                    for tag, th in (("tuned", th0), ("new", theta)):
                        sl, n_above = snn_list(snn, I, th, depth)
                        fused = [c for c, _ in rrf([bl, dl, sl], weights=[w["bm25"], w["dense"], w["snn"]],
                                                   top=ds.rerank_depth)]
                        out[tag] = (sl, fused, n_above)
                    sl0, f0, n0 = out["tuned"]
                    sl1, f1, n1 = out["new"]
                    check[(sname, SNN, seed, i)] = sl0[:10]
                    check[(sname, PROPOSED, seed, i)] = f0[:10]
                    firing.append({"setting": sname, "q": i, "seed": seed, "split": s.split[i], "top_k": depth,
                                   "theta_tuned": th0, "above_tuned": n0, "len_tuned": len(sl0),
                                   "inhib_tuned": int(n0 > depth),
                                   "theta_new": theta, "above_new": n1, "len_new": len(sl1),
                                   "inhib_new": int(n1 > depth)})
                    for mname, ranked in ((SNN, sl1), (PROPOSED, f1)):
                        records.append({"setting": sname, "method": mname, "seed": seed, "q": i,
                                        "conv": s.conv[i], "category": s.category[i], "split": s.split[i],
                                        **metrics(ranked, s.gold[i], ds.ks), "top10": ranked[:10]})
                        pending.append((sname, mname, seed, i, ranked[:ds.rerank_depth]))
            print(f"  {sname} {s.name}: {len(s.chunk_ids)} chunks, {len(s.q_index)} questions, "
                  f"{len(seed_list)} seeds [{time.time() - t1:.0f}s]", flush=True)
    print(f"retrieval done [{time.time() - t0:.0f}s]", flush=True)
    verify_tuned(name, check)

    if rerank or dry:
        rr = ExtraCacheReranker(f"{d}/rerank_extra_{name}.npz", ds.work, ds.chunks, ds.qs,
                                max_length=RERANK_MAXLEN[name])
        keys = sorted({(i, int(c)) for _, _, _, i, cand in pending for c in cand})
        new = [k for k in keys if k not in rr.scores]
        print(f"reranker: {len(keys):,} distinct pairs, {len(new):,} not yet cached "
              f"(about {len(new) / 50 / 60:.1f} min at 50 pairs/s)", flush=True)
        if dry:
            json.dump({"dataset": name, "theta": theta, "pairs": len(keys), "new_pairs": len(new),
                       "minutes_at_50_per_s": len(new) / 50 / 60},
                      open(f"{d}/{name}_dry.json", "w"), indent=1)
            return
        rr.ensure(keys)
        rr.flush()
        for sname, mname, sd, i, cand in pending:
            s = next(x for x in ds.settings[sname] if i in x.gold)
            order = sorted(cand, key=lambda c: (-rr.scores[(i, int(c))], c))
            records.append({"setting": sname, "method": mname + " + rerank", "seed": sd, "q": i,
                            "conv": s.conv[i], "category": s.category[i], "split": s.split[i],
                            **metrics(order, s.gold[i], ds.ks), "top10": order[:10]})

    summary = {"theta": theta, "seeds": seeds, "settings_tuned": tuned_all,
               "note": "only theta changed; theta is NOT re-chosen from this run (exploration)"}
    for part, sel in (("report", "report"), ("tune", "tune"), ("all", None)):
        agg = aggregate([r for r in records if sel is None or r["split"] == sel], mnames)
        summary[part] = {f"{k[0]} | {k[1]}": v for k, v in agg.items()}
        fsel = [f for f in firing if sel is None or f["split"] == sel]
        summary[part + "_firing"] = firing_summary(fsel)
    json.dump(summary, open(f"{d}/{name}_results.json", "w"), indent=1)
    with open(f"{d}/{name}_perq.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["setting", "method", "seed", "q", "conv", "category", *mnames, "top10", "split"])
        for r in records:
            wr.writerow([r["setting"], r["method"], r["seed"], r["q"], r["conv"], r["category"],
                         *(f"{r[m]:.6g}" for m in mnames), " ".join(map(str, r["top10"])), r["split"]])
    with open(f"{d}/{name}_firing.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(firing[0]))
        wr.writeheader()
        wr.writerows(firing)
    for part in ("report", "all"):
        print(f"\n{name} theta {theta:g}: {part} questions")
        for k, v in summary[part].items():
            print(f"  {k:55s} " + "  ".join(f"{m} {v[m]:.3f}+-{v[m + '_std']:.3f}" for m in mnames))
        for k, v in summary[part + "_firing"].items():
            print(f"  firing {k}: {v}")
    print(f"\nsaved {d}/{name}_results.json, _perq.csv, _firing.csv [{time.time() - t0:.0f}s]")


def firing_summary(rows):
    out = {}
    for sname in sorted({r["setting"] for r in rows}):
        rs = [r for r in rows if r["setting"] == sname]
        o = {"questions_x_seeds": len(rs), "top_k": rs[0]["top_k"]}
        for tag in ("tuned", "new"):
            o[f"theta_{tag}"] = rs[0][f"theta_{tag}"]
            above = np.array([r[f"above_{tag}"] for r in rs])
            o[f"mean_above_{tag}"] = float(above.mean())
            o[f"median_above_{tag}"] = float(np.median(above))
            o[f"mean_fired_{tag}"] = float(np.mean([r[f"len_{tag}"] for r in rs]))
            o[f"share_inhibition_{tag}"] = float(np.mean([r[f"inhib_{tag}"] for r in rs]))
        out[sname] = o
    return out


def verify_tuned(name, check):
    """The tuned-theta lists must equal the main benchmark's (top 10)."""
    path = f"results/{name}_perq.csv"
    n = bad = 0
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["setting"], r["method"], int(r["seed"]), int(r["q"]))
            if key in check:
                n += 1
                if [int(x) for x in r["top10"].split()] != check[key]:
                    bad += 1
    print(f"check against {path}: {n:,} tuned-theta lists compared, {bad} differ", flush=True)
    if n == 0 or bad:
        raise SystemExit("tuned-theta lists do not reproduce the main benchmark: stopping")


# ------------------------------------------------------------------ trace
def trace(name, theta, q, setting=None, seed=1, thetas_extra=()):
    ds = bench_data.load(name)
    tuned_all = json.load(open(f"tuning/{name}.json"))
    sname = setting or next(iter(ds.settings))
    s = next(x for x in ds.settings[sname] if q in x.gold)
    tuned = tuned_all[sname if sname in tuned_all else next(iter(tuned_all))]
    w, th0, depth = tuned["rrf_weights"], tuned["theta"], ds.n_each
    bm = bm25_for(ds, s, tuned["bm25_k1"], tuned["bm25_b"])
    de = dense_for(ds, s)
    bl = [c for c, _ in bm.search(ds.qs[q]["question"], depth)]
    dl = [c for c, _ in de.search(ds.Q[q], depth)]
    snn = snn_for(ds, s, seed=seed, **snn_kwargs(tuned))
    I = snn.input_current(snn.encode_query(ds.qs[q]["question"], ds.Q[q]))
    In = snn.normalised_current(I)
    gold = s.gold[q]
    rr = ExtraCacheReranker(f"{out_dir(theta)}/rerank_extra_{name}.npz", ds.work, ds.chunks, ds.qs,
                            max_length=RERANK_MAXLEN[name])
    short = lambda t, n=80: (" ".join(t.split()))[:n]  # noqa: E731
    L = [f"TRACE  dataset {name}, setting {sname} ({s.name}), question {q}, SNN seed {seed}",
         f"question: {ds.qs[q]['question']}",
         f"gold chunk(s): " + ", ".join(f"{g} \"{short(ds.chunks[g]['text'])}\"" for g in sorted(gold)),
         f"memory size {len(s.chunk_ids)} chunks; readout depth (global inhibition) top_k = {depth}; "
         f"RRF weights {w}; rerank depth {ds.rerank_depth}", ""]
    order = np.argsort(-In, kind="stable")
    thetas = sorted({th0, theta, *thetas_extra})
    L.append("address neurons above theta (would fire without the global inhibition):")
    for th in thetas:
        n = int((In > th).sum())
        who = "inhibition (stops at top_k)" if n > depth else "theta"
        L.append(f"  theta {th:<5g}: {n:6d} above theta -> list length {min(n, depth):3d}; "
                 f"list length set by {who}{'   <- tuned' if th == th0 else ''}")
    L += ["", "gold chunks in the SNN's current order:"]
    rank_of = {int(c): r + 1 for r, c in enumerate(order)}
    for g in sorted(gold):
        L.append(f"  chunk {g}: current rank {rank_of[g]}, normalised current I' = {In[g]:.3f}  -> fires at "
                 + ", ".join(f"theta {th:g}: {'yes' if In[g] > th and rank_of[g] <= depth else 'no'}"
                             for th in thetas))
    L += ["", f"normalised current I' at a few ranks: " +
          ", ".join(f"#{r}: {In[order[r - 1]]:.3f}" for r in (1, 2, 3, 5, 10, 20, 50, 100, 200) if r <= len(order))]
    L += ["", "top 5 address neurons by input current:"]
    for r, c in enumerate(order[:5], start=1):
        L.append(f"  #{r} chunk {int(c)}{' (gold)' if int(c) in gold else ''}: I' = {In[c]:.3f}  "
                 f"\"{short(ds.chunks[int(c)]['text'], 70)}\"")
    for th in thetas:
        sl, n_above = snn_list(snn, I, th, depth)
        fused = [c for c, _ in rrf([bl, dl, sl], weights=[w["bm25"], w["dense"], w["snn"]], top=ds.rerank_depth)]
        have = all((q, int(c)) in rr.scores for c in fused)
        rer = sorted(fused, key=lambda c: (-rr.scores[(q, int(c))], c)) if have else None
        mark = lambda lst: " ".join(f"[{c}]" if c in gold else str(c) for c in lst[:10])  # noqa: E731
        pos = lambda lst: {g: (lst.index(g) + 1 if g in lst else None) for g in sorted(gold)}  # noqa: E731
        L += ["", f"--- theta {th:g}{' (tuned)' if th == th0 else ''} ---",
              f"  SNN list ({len(sl)} chunks), top 10: {mark(sl)}   gold at {pos(sl)}",
              f"  BM25 + dense + SNN (RRF) top 10: {mark(fused)}   gold at {pos(fused)}"]
        if rer is not None:
            L.append(f"  ... + rerank top 10:            {mark(rer)}   gold at {pos(rer)}")
    L += ["", f"BM25 top 10: {' '.join(f'[{c}]' if c in gold else str(c) for c in bl[:10])}",
          f"dense top 10: {' '.join(f'[{c}]' if c in gold else str(c) for c in dl[:10])}"]
    txt = "\n".join(L)
    print(txt)
    tag = f"_{sname}" if setting else ""
    open(f"{out_dir(theta)}/trace_{name}_{q}{tag}.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    args = sys.argv[2:]
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    th = float(opts["theta"])
    if "trace" in opts:
        extra = tuple(float(x) for x in opts.get("also", "").split(",") if x)
        trace(sys.argv[1], th, int(opts["trace"]), opts.get("setting"), int(opts.get("seed", 1)), extra)
    else:
        run(sys.argv[1], th, seeds=int(opts.get("seeds", 3)), rerank="norerank" not in args, dry="dry" in args)
