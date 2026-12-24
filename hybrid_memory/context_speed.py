"""
Laptop (CPU) time of A0+A3 reranking with gte_mb: fp32, batches of 16, default threads.

    python -m hybrid_memory.context_speed      # run alone, on the charger; about 1-2 minutes

12 tuning questions (conversations 0-2, seed 0), pooled memory, their saved merged
top 20 (SNN seed 1). Each chunk is scored once as A0 and once as A3: exactly 480
pairs. They are approved outside the live-scoring budget; live_budget.json is not
touched. The warm-up uses invented text. The time covers building the text,
tokenising and scoring. It does NOT cover the three searches. The 5 s limit applies to
the average per question; the slowest question and those over 5 s are information only.

It refuses to start on battery, next to another Python process, with a thread
limit set, or if the result file exists. Problems seen during the run (battery,
another Python process, scores unlike the cached ones) are written into the result.
Output: results/context_rerank/speed.json
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import psutil

RESULT, N_Q, SEED, LIMIT_S, TOL = "results/context_rerank/speed.json", 12, 0, 5.0, 1e-3
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")


def other_python():
    """command lines of Python processes that are not this one or its parents"""
    me = psutil.Process()
    mine, out = {me.pid, *(p.pid for p in me.parents())}, []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        if p.info["pid"] not in mine and (p.info["name"] or "").lower().startswith(("python", "pypy", "ipython", "jupyter")):
            out.append(f'{p.info["pid"]}: {" ".join(p.info["cmdline"] or [p.info["name"]])}')
    return out


def on_charger():
    b = psutil.sensors_battery()
    return b is not None and bool(b.power_plugged)


def preflight(out=RESULT):
    if os.path.exists(out):
        raise SystemExit(f"{out} exists already: STOP")
    if not on_charger():
        raise SystemExit("the charger is not connected (or cannot be read): STOP")
    if other_python():
        raise SystemExit("another Python process is running: STOP\n" + "\n".join(other_python()))
    if any(v in os.environ for v in THREAD_VARS):
        raise SystemExit(f"{THREAD_VARS} must not be set, the test uses the default threads: STOP")


def warm_up(scorer):
    """invented text, one round shaped like each format"""
    s = "Robin: I repaired the old wooden boat and painted it green before the rain came. "
    for n in (2, 5):
        scorer.score([(f"What did Robin repair in week {i}?", f"[week {i}] " + s * n) for i in range(20)])


def lengths(tok, pairs):
    return np.array([len(x) for x in tok([p[0] for p in pairs], [p[1] for p in pairs], truncation=False)["input_ids"]])


def measure(scorer, out, threads):
    from .bonus_test import cached, world
    from .context_text import ContextText
    ds, qs, top, _ = world()
    S, ctx, top = cached(ds), ContextText(ds.chunks), top[0]
    pick = sorted(np.random.default_rng(SEED).choice(qs, N_Q, replace=False).tolist())
    assert len(set(pick)) == N_Q and all(ds.qs[q]["conv"] <= 2 and len(set(top[q])) == 20 for q in pick)
    assert all((q, c) in S[f] for f in ("A0", "A3") for q in pick for c in top[q])
    pairs = lambda f, q: [(ds.qs[q]["question"], ctx.build(c, f)) for c in top[q]]
    warm_up(scorer)
    rows, new, trouble, n = [], {"A0": {}, "A3": {}}, [], 0
    cut0 = scorer.truncated
    for i, q in enumerate(pick):
        sec = {}
        for f in (("A0", "A3") if i % 2 == 0 else ("A3", "A0")):      # take turns going first
            t = time.perf_counter()
            s = scorer.score(pairs(f, q))
            sec[f] = time.perf_counter() - t
            new[f].update({(q, c): float(v) for c, v in zip(top[q], s)})
            n += len(s)
        rows.append({"q": q, "conv": ds.qs[q]["conv"], "s": sec["A0"] + sec["A3"], "s_A0": sec["A0"], "s_A3": sec["A3"]})
        if not on_charger():
            trouble.append(f"charger not connected after question {q}")
        trouble += [f"other Python process after question {q}: {p}" for p in other_python()]
    cut = scorer.truncated - cut0
    assert n == 2 * 20 * N_Q == 480 and all(len(v) == 240 for v in new.values())
    stat = lambda k: {"average": float(np.mean([r[k] for r in rows])), "median": float(np.median([r[k] for r in rows])),
                      "slowest": float(max(r[k] for r in rows))}
    over = [r["q"] for r in rows if r["s"] > LIMIT_S]
    diff = {f: max(abs(v - S[f][k]) for k, v in new[f].items()) for f in new}
    tokens = {}
    for f in ("A0", "A3"):
        ln = {q: lengths(scorer.tok, pairs(f, q)) for q in qs}
        for name, sel in (("sample", pick), ("all_383", qs)):
            tokens.setdefault(f, {})[name] = {"mean": float(np.mean([ln[q].mean() for q in sel])), "max": int(max(ln[q].max() for q in sel)),
                                              "longest_question_mean": float(max(ln[q].mean() for q in sel))}
    T = stat("s")
    res = {"what": "A0+A3 reranking of 20 chunks per question, gte_mb, fp32, CPU, batches of 16, each format scored in its own call",
           "covers": "reranking only (building the text, tokenising, scoring), NOT the three searches (BM25, dense, SNN)",
           "questions": "12 LoCoMo tuning questions (conversations 0-2), seed 0, pooled memory, SNN seed 1", "pairs": n,
           "budget": "approved outside the live-scoring budget", "seconds_per_question": T, "A0_only": stat("s_A0"), "A3_only": stat("s_A3"),
           "limit_s": LIMIT_S, "average_within_limit": T["average"] <= LIMIT_S,
           "information_only": {"note": "decides nothing; the limit applies to the average", "slowest_s": T["slowest"],
                                "n_questions_over_limit": len(over), "questions_over_limit": over},
           "tokens_per_pair": tokens, "truncated": cut, "threads": threads,
           "charger": on_charger(), "trouble_during_run": trouble,
           "max_abs_diff_from_cached": diff, "tolerance": TOL, "scores_match": max(diff.values()) <= TOL,
           "per_question": rows, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(out, "x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    return res


def main():
    preflight()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch

    from .reranker_zoo import Scorer
    scorer = Scorer("gte_mb", dtype="float32", device="cpu", backend="torch", batch_size=16)
    preflight()                                        # nothing started while the model was loading
    measure(scorer, RESULT, torch.get_num_threads())


if __name__ == "__main__":
    main()
