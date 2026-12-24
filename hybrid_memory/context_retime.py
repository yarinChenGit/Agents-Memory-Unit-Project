"""
The ONE retest of the laptop time of A0+A3 reranking. Rule: docs/PLAN_RETIMING.md
(the user's decisions of 24 December, 02:29). Reranking only, not the three searches.

    python -u -m hybrid_memory.context_retime      # start it, then leave the laptop alone (35 to 95 minutes)

1. Refuses to start without charger, "Best performance" mode, or next to another Python process.
2. Waits for 30 quiet minutes in a row (at most 90 in total). The model is loaded only after that.
3. Old test: the 100 LoCoMo pairs of rr_speed in one call. Valid if 20 pairs take 0.904 to 1.356 s; if not, it stops.
4. The 12 questions of the first timing: A0 alone and A0+A3 as two timed blocks, no pauses.
   Block order changes every question, format order inside A0+A3 every two questions, so each
   of the four combinations comes three times.

820 real pairs, approved outside the live-scoring budget; live_budget.json is not touched.
Output: results/context_rerank/speed_retest.json. The old-test result is written there before
the 12 questions start. The file blocks any second run.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
import winreg

import numpy as np
import psutil

from .colab_ctx_rerank import file_sha
from .context_speed import LIMIT_S, RESULT as FIRST, THREAD_VARS, TOL, on_charger, other_python, warm_up
from .rr_speed import SRC, sample

RESULT, PLAN = "results/context_rerank/speed_retest.json", "docs/PLAN_RETIMING.md"
LOW, HIGH = 0.904, 1.356                      # 1.13 s +/- 20%
BEST_MODE = "ded574b5-45a0-4f42-8737-46345c09c238"
NEED_S, MOST_S, STEP_S, SAY_S, MAX_LOAD = 1800, 5400, 10, 300, 10.0


# ------------------------------------------------------------------ the laptop
def power_mode():
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes") as k:
        return str(winreg.QueryValueEx(k, "ActiveOverlayAcPowerScheme")[0]).strip("{}").lower()


def input_idle_s():
    """seconds since the last keyboard or mouse input"""
    class Info(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]
    i = Info(ctypes.sizeof(Info), 0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(i)):
        raise SystemExit("cannot read the last keyboard/mouse input: STOP")
    return ((ctypes.windll.kernel32.GetTickCount() - i.dwTime) & 0xFFFFFFFF) / 1000


def keep_awake():
    """no sleep and no display-off while this process lives; no system setting is changed"""
    if not ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000000 | 0x1 | 0x2)):
        raise SystemExit("cannot keep the laptop awake: STOP")


def wrong_now():
    out = [] if on_charger() else ["the charger is not connected"]
    if power_mode() != BEST_MODE:
        out.append(f"the power mode is not Best performance ({power_mode()})")
    return out + [f"another Python process: {p}" for p in other_python()]


def preflight(out):
    bad = [f"{out} exists already"] if os.path.exists(out) else []
    bad += [f"{v} is set" for v in THREAD_VARS if v in os.environ] + wrong_now()
    if bad:
        raise SystemExit("STOP, nothing was timed: " + "; ".join(bad))


def wait_idle(need=NEED_S, most=MOST_S, step=STEP_S, say=SAY_S):
    """need seconds in a row without input, other Python or a changed power setting, average load <= MAX_LOAD"""
    assert "torch" not in sys.modules
    t0, restarts, said = time.monotonic(), [], 0
    start, stamp, loads, last = t0, time.strftime("%Y-%m-%d %H:%M:%S"), [], t0
    psutil.cpu_percent()
    while True:
        time.sleep(step)
        now = time.monotonic()
        loads.append(psutil.cpu_percent())
        why = wrong_now()
        if input_idle_s() < now - start - 0.1:
            why.append("keyboard or mouse input")
        if now - last > 3 * step + 5:
            why.append(f"no reading for {now - last:.0f} s")
        if sum(loads) > MAX_LOAD * max(len(loads), need / step):          # the average cannot get back under the limit
            why.append(f"processor load too high (sum of readings gives over {MAX_LOAD:.0f}% for the window)")
        last = now
        if not why and now - start >= need:
            return {"start": stamp, "end": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": now - start, "average_load_percent": float(np.mean(loads)),
                    "max_load_percent": max(loads), "readings": len(loads), "restarts": restarts, "total_wait_s": now - t0}
        if why:
            restarts.append({"time": time.strftime("%H:%M:%S"), "why": why})
            print(f"{time.strftime('%H:%M:%S')} window starts again: {'; '.join(why)}", flush=True)
            start, stamp, loads = now, time.strftime("%Y-%m-%d %H:%M:%S"), []
        if start + need > t0 + most:
            raise SystemExit(f"STOP, nothing was timed: no {need / 60:.0f} quiet minutes possible within {most / 60:.0f} minutes. "
                             f"Restarts: {json.dumps(restarts)}")
        if now - t0 >= say * (said + 1):
            said = int((now - t0) // say)
            print(f"{time.strftime('%H:%M:%S')} waiting: quiet for {(now - start) / 60:.0f} of {need / 60:.0f} minutes", flush=True)


# ------------------------------------------------------------------ the test
class Counter:
    """counts the pairs that pass through the model; changes nothing"""

    def __init__(self, model):
        self.kind, self.n = "invented", {"invented": 0, "real": 0}
        model.register_forward_pre_hook(self.see, with_kwargs=True)

    def see(self, module, args, kwargs):
        self.n[self.kind] += len(kwargs["input_ids"])


class Watch:
    """load and speed since the previous reading; the load includes this test itself"""

    def __init__(self):
        self.me, self.rows = psutil.Process(), []
        psutil.cpu_percent()
        self.t, self.own = time.perf_counter(), sum(self.me.cpu_times()[:2])

    def read(self, label):
        t, own, f = time.perf_counter(), sum(self.me.cpu_times()[:2]), psutil.cpu_freq()
        self.rows.append({"when": label, "load_percent": psutil.cpu_percent(),
                          "of_which_this_test": 100 * (own - self.own) / max(t - self.t, 1e-9) / psutil.cpu_count(),
                          "mhz": f.current if f else None})
        self.t, self.own = t, own


def prepare():
    """everything that needs no model: texts, cached scores, the 100 old pairs and the 12 questions"""
    from .bonus_test import cached, world
    from .context_text import ContextText
    ds, _, top, _ = world()
    S, ctx, top = cached(ds), ContextText(ds.chunks), top[0]
    z = np.load(f"{SRC}/pairs_work.npz")
    keys = [(int(z["q"][i]), int(z["c"][i])) for i in np.random.default_rng(0).choice(len(z["q"]), 100, replace=False)]
    old = sample("work", 100)
    assert old == [(ds.qs[q]["question"], ctx.build(c, "A0")) for q, c in keys] and all(ds.qs[q]["conv"] <= 2 for q, _ in keys)
    first = json.load(open(FIRST))
    qs = [r["q"] for r in first["per_question"]]
    assert len(set(qs)) == 12 and all(ds.qs[q]["conv"] <= 2 and len(set(top[q])) == 20 for q in qs)
    assert all((q, c) in S[f] for f in ("A0", "A3") for q in qs for c in top[q]) and all(k in S["A0"] for k in keys)
    return {"old": old, "old_cached": [S["A0"][k] for k in keys], "qs": qs, "top": top, "S": S, "conv": {q: ds.qs[q]["conv"] for q in qs},
            "pairs": lambda f, q: [(ds.qs[q]["question"], ctx.build(c, f)) for c in top[q]],
            "first": {k: first[k] for k in ("seconds_per_question", "A0_only", "A3_only", "finished")}}


def save(res, out, new=False):
    if new:
        with open(out, "x") as fh:
            json.dump(res, fh, indent=1)
        return
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1)
    for i in range(10):                                 # OneDrive may hold the file for a moment
        try:
            return os.replace(out + ".tmp", out)
        except PermissionError:
            time.sleep(1 + i)
    raise SystemExit(f"could not replace {out}; the full result is in {out}.tmp")


def run(scorer, D, window, out, threads, started):
    count, watch, trouble = Counter(scorer.model), Watch(), []
    cut0 = scorer.truncated
    res = {"what": "the one retest of docs/PLAN_RETIMING.md: gte_mb, fp32, CPU, batches of 16; reranking only, NOT the three searches",
           "status": "old test done, 12 questions not finished", "started": started, "idle_window": window,
           "sha256": {"docs/PLAN_RETIMING.md": file_sha(PLAN), "hybrid_memory/context_retime.py": file_sha(__file__), FIRST: file_sha(FIRST)}, "threads": threads, "charger": on_charger(), "power_mode": power_mode(),
           "budget": "820 pairs approved outside the live-scoring budget, for this retest only", "first_timing": D["first"]}

    # the old test, as in rr_speed; only its warm-up text is invented
    s16 = "Robin: I repaired the old wooden boat and painted it green before the rain came. "
    scorer.score([(f"What did Robin repair in week {i}?", f"[week {i}] " + s16 * 2) for i in range(16)])
    watch.read("before the old test (warm-up included)")
    count.kind = "real"
    t = time.perf_counter()
    s = scorer.score(D["old"])
    sec = time.perf_counter() - t
    count.kind = "invented"
    watch.read("after the old test")
    x = 20 / (len(D["old"]) / sec)
    diff = {"old test": float(np.abs(np.asarray(s, float) - np.array(D["old_cached"])).max())}
    valid = LOW <= x <= HIGH
    res["old_test"] = {"seconds_per_20_pairs": x, "seconds_for_100_pairs": sec, "pairs_per_s": len(D["old"]) / sec, "valid_range": [LOW, HIGH],
                       "earlier_value": 1.13, "valid": valid}
    res.update(valid=valid, passes=False, machine=watch.rows, pairs_through_model=dict(count.n), max_abs_diff_from_cached=dict(diff),
               tolerance=TOL, scores_match=max(diff.values()) <= TOL, trouble_during_run=trouble)
    if not valid:
        trouble += wrong_now()
        res.update(status="STOPPED: the old test is outside the range, the retest is not valid and the first result stands",
                   truncated=scorer.truncated - cut0, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    save(res, out, new=True)
    print(f"old test: {x:.3f} s per 20 pairs, valid range {LOW} to {HIGH}: {'valid' if valid else 'NOT VALID, STOP'}", flush=True)
    if not valid:
        print(json.dumps(res, indent=1), flush=True)
        return res

    warm_up(scorer)
    watch.read("before the first question (warm-up included)")
    count.kind = "real"
    rows, in_order, block_a = [], [], time.perf_counter()

    def timed(f, q):
        t = time.perf_counter()
        s = scorer.score(D["pairs"](f, q))
        sec = time.perf_counter() - t
        diff[f] = max(diff.get(f, 0.0), max(abs(float(v) - D["S"][f][q, c]) for c, v in zip(D["top"][q], s)))
        return sec

    for i, q in enumerate(D["qs"]):
        blocks = ("A0", "A0+A3") if i % 2 == 0 else ("A0+A3", "A0")
        formats = ("A0", "A3") if i // 2 % 2 == 0 else ("A3", "A0")
        r = {"q": q, "conv": D["conv"][q], "blocks": blocks, "formats_in_A0+A3": formats}
        for b in blocks:
            if b == "A0":
                r["A0_alone"] = timed("A0", q)
            else:
                part = {f: timed(f, q) for f in formats}
                r.update({"A0+A3": part["A0"] + part["A3"], "A0+A3_part_A0": part["A0"], "A0+A3_part_A3": part["A3"]})
            in_order.append({"q": q, "block": b, "s": r["A0_alone" if b == "A0" else "A0+A3"]})
        rows.append(r)
        watch.read(f"after question {q}")
        trouble += [f"after question {q}: {w}" for w in wrong_now()]
    whole = time.perf_counter() - block_a

    def stat(k):
        v = [r[k] for r in rows]
        return {"average": float(np.mean(v)), "median": float(np.median(v)), "slowest": max(v)}
    over = {k: [r["q"] for r in rows if r[k] > LIMIT_S] for k in ("A0_alone", "A0+A3")}
    both = stat("A0+A3")
    res.update(status="finished", seconds_per_question={"A0_alone": stat("A0_alone"), "A0+A3": both, "A0+A3_part_A0": stat("A0+A3_part_A0"),
                                                       "A0+A3_part_A3": stat("A0+A3_part_A3")},
               limit_s=LIMIT_S, passes=bool(valid and both["average"] <= LIMIT_S),
               information_only={"note": "decides nothing; the limit applies to the average of A0+A3",
                                 "n_questions_over_limit": {k: len(v) for k, v in over.items()}, "questions_over_limit": over},
               run_order=in_order, per_question=rows, seconds_between_blocks_in_total=whole - sum(r["s"] for r in in_order),
               pairs_through_model=dict(count.n), real_pairs_as_planned=count.n["real"] == 820, max_abs_diff_from_cached=diff,
               scores_match=max(diff.values()) <= TOL, charger_after=on_charger(), power_mode_after=power_mode(),
               seconds_since_keyboard_or_mouse_input=input_idle_s(), truncated=scorer.truncated - cut0,
               finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps(res, indent=1), flush=True)
    save(res, out)
    return res


def load():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch

    from .reranker_zoo import Scorer
    return Scorer("gte_mb", dtype="float32", device="cpu", backend="torch", batch_size=16), torch.get_num_threads()


def main(out=RESULT):
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    preflight(out)
    keep_awake()
    D = prepare()
    print(f"{started} started; waiting for {NEED_S / 60:.0f} quiet minutes. Please do not touch the laptop.", flush=True)
    window = wait_idle()
    print(f"quiet window complete, average load {window['average_load_percent']:.1f}%; loading the model", flush=True)
    scorer, threads = load()
    preflight(out)
    return run(scorer, D, window, out, threads, started)


if __name__ == "__main__":
    main()
