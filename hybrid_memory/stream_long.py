"""
Does the SNN keep improving if it learns for much longer? (docs/LONG_STREAM.md)

    PYTHONHASHSEED=1 python -m hybrid_memory.stream_long go      # pass 1 check against the saved
                                                 # stream_explore runs, then 5 passes; resumable per finished run
    PYTHONHASHSEED=2 python -m hybrid_memory.stream_long noise   # pass 1 of b, order 1 (also with 3)
    python -m hybrid_memory.stream_long report   # -> results/stream/long/summary.json
    python -m hybrid_memory.stream_long chart    # -> results/stream/long/curves.png

The 848-question stream is shown 5 times; pass 1 uses the saved order, passes
2-5 new fixed shuffles. All learned state carries over. Conditions (settings of
stream_explore: mechanism (e), SNN weight x2, SNN seed 1, orders 1-3):
  b    gte_mb teacher + near-miss exploration, adapter cap 4 (decision rule)
  d    oracle + near-miss exploration, adapter cap 4 (upper bound)
  b16  as b, adapter cap 16 (exploratory)
  ref, ref_x2   no learning, SNN weight x1 / x2 (constant over passes)
Exploration sees only pairs cached before this experiment, so results do not
depend on the order of the runs, and never the HIDDEN pair: it was cached after
the saved order 2 run and would get a wrong +1 there (approved by the user). New live scores go to results/stream/long/;
the shared counter results/live_budget.json is charged, at most MAX_NEW pairs.

PYTHONHASHSEED must be set before Python starts: assoc_layer numbers the words
in the order of a set, so its sums and ties follow Python's string hash. The
saved runs used an unknown seed. The check therefore passes if the no-learning
reference is identical and, for b and d on each test set, mean fused R@20 (3
orders) is within TOL of the saved runs.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time

import numpy as np

from .live_budget import LiveBudget, LiveBudgetExceeded
from .reward import oracle_rewards
from .rr_choice import _paired_p
from .stream_confirm import MET, SETS, boot, conditions
from .stream_eval import System, World
from .stream_explore import Explorer

OUT, SAVED = "results/stream/long", "results/stream/explore"
# MAX_NEW: 121 used at the start + 3,379 = 3,500 in total. The first cap was 170;
# raised by the project owner on 24 December 2026.
PASSES, ORDERS, MAX_NEW = 5, (1, 2, 3), 3379
TOL = 0.002                                             # pass 1 check, see above
HIDDEN = (457, 1633)                                    # (question, chunk)
POOL = ("explored", "uncached_skipped")                 # pool sizes: may differ from the saved runs (cache grew)
LIVE, START = f"{OUT}/live_gte_mb.npz", f"{OUT}/budget_start.json"
COUNTS = ("plus", "wrong_plus", "minus", "wrong_minus", "explored", "uncached_skipped", "explored_plus",
          "explored_wrong_plus", "explored_gold", "q_with_explored_plus")


def need_hash_seed(allowed):
    v = os.environ.get("PYTHONHASHSEED")
    if v not in allowed or sys.flags.ignore_environment:
        raise SystemExit(f"REFUSED: set PYTHONHASHSEED to {' or '.join(allowed)} before starting Python (now: {v})")
    return v


def replace(a, b):
    for attempt in range(10):                           # OneDrive may hold the file for a moment
        try:
            return os.replace(a, b)
        except PermissionError:
            time.sleep(1 + attempt)
    os.replace(a, b)


class CappedBudget(LiveBudget):
    """the shared counter, plus this experiment's own limit"""

    def __init__(self):
        super().__init__(exception="long_stream")
        if not os.path.exists(START):
            json.dump({"used_at_start": self.used(), "max_new": MAX_NEW}, open(START, "w"))
        self.start = json.load(open(START))["used_at_start"]

    def check(self, n, what=""):
        used = super().check(n, what)
        if used - self.start + n > MAX_NEW:
            raise LiveBudgetExceeded(f"{used - self.start} of {MAX_NEW} pairs used, {n} more needed; nothing more scored")
        return used


class FrozenExplorer(Explorer):
    def __init__(self, w, frozen):
        super().__init__(w)
        self.frozen = frozen

    def lists(self, sysm, i):
        L, judge, cached, skipped = super().lists(sysm, i)
        keep = [c for c in cached if (i, c) in self.frozen]
        return L, judge, keep, skipped + len(cached) - len(keep)


def setup(extra=LIVE):
    os.makedirs(OUT, exist_ok=True)
    w = World()
    frozen = frozenset(w.gte.scores) - {HIDDEN}
    w.gte.extra_path, w.gte.budget = extra, CappedBudget()
    for f in {LIVE, extra}:
        if os.path.exists(f):
            with np.load(f) as z:
                for a, b, s in zip(z["q"], z["c"], z["s"]):
                    w.gte.scores.setdefault((int(a), int(b)), float(s))
    base, bl = System(w, "tuned", 1, "a"), {}
    for i in w.h_q + w.h_conv:
        _, L = base.answer(i)
        bl[i] = (set(L["sl"][:10]), set(L["fused"][:20]))
    return w, FrozenExplorer(w, frozen), bl


def measure(w, sysm, bl):
    out = {"perq": {}, "new_gold": {}}
    for s, qs in (("H_q", w.h_q), ("H_conv", w.h_conv)):
        out["perq"][s], out["new_gold"][s] = {}, 0
        for i in qs:
            m, L = sysm.answer(i)
            out["perq"][s][str(i)] = m
            out["new_gold"][s] += len((w.s.gold[i] & set(L["sl"][:10])) - bl[i][0] - bl[i][1])
    return out


def assoc_step(a, x, rewards):
    """(size of the coming association update, size without the brake rho);
    before self-link removal, clipping and pruning. Changes nothing."""
    tgt = {}
    pos, neg = [c for c, r in rewards.items() if r > 0], [c for c, r in rewards.items() if r < 0]
    for cs, k in ((pos, 1.0), (neg, -a.lam_neg)):
        for c in cs:
            for g, v in a.post(int(c)).items():
                tgt[g] = tgt.get(g, 0.0) + k * v / len(cs)
    p = np.linalg.norm(sorted(map(abs, tgt.values()), reverse=True)[:a.k_post]) if tgt else 0.0
    xs = np.array(list(x.values()))
    rho = np.array([1 / np.sqrt(1 + a.n_f.get(f, 0)) for f in x])
    return float(a.eta * p * np.linalg.norm(rho * xs)), float(a.eta * p * np.linalg.norm(xs))


def net_change(old, rows):
    """Frobenius size of (M now - M before) and of M now"""
    d = n = 0.0
    for f in old.keys() | rows.keys():
        p, q = old.get(f, {}), rows.get(f, {})
        for g, v in q.items():
            d += (v - p.get(g, 0.0)) ** 2
            n += v * v
        d += sum(v * v for g, v in p.items() if g not in q)
    return float(np.sqrt(d)), float(np.sqrt(n))


def stream_order(w, order, p):
    rng = np.random.default_rng(1000 + order if p == 1 else [1000 + order, p])
    return rng.permutation(w.stream).tolist()


def one_pass(w, ex, sysm, cond, qs):
    c = dict.fromkeys(COUNTS, 0)
    a, ad = sysm.snn.assoc, sysm.snn.adapter
    M0, A0 = {f: dict(r) for f, r in a.rows.items()}, ad.A.copy()
    st, st_free, ad_st = [], [], []
    for i in qs:
        L, judge, cached, skipped = ex.lists(sysm, i)
        g = w.s.gold[i]
        if cond == "d":
            rw = oracle_rewards(g & (set(judge) | set(cached)), L["sl"])
            new = [x for x in cached if x in g]
        else:
            rw = sysm.rewards(i, L, "gte3")
            new = ex.explored_plus(i, judge, cached)
            rw.update({x: 1 for x in new})
        pos, neg = [x for x, r in rw.items() if r > 0], [x for x, r in rw.items() if r < 0]
        for k, v in (("plus", len(pos)), ("wrong_plus", sum(x not in g for x in pos)), ("minus", len(neg)),
                     ("wrong_minus", sum(x in g for x in neg)), ("explored", len(cached)), ("uncached_skipped", skipped),
                     ("explored_plus", len(new)), ("explored_wrong_plus", sum(x not in g for x in new)),
                     ("explored_gold", len(g & set(cached))), ("q_with_explored_plus", bool(new))):
            c[k] += int(v)
        if rw:
            u, v = assoc_step(a, sysm.snn.last[1], rw)
            st.append(u); st_free.append(v)
        before = ad.A.copy() if pos else None
        sysm.learn(i, L, rw)
        if pos:
            ad_st.append(float(np.linalg.norm(ad.A - before)))
    assert a.scale == 1.0
    vals = np.abs(np.fromiter((v for r in a.rows.values() for v in r.values()), float))
    dM, nM = net_change(M0, a.rows)
    return {"rewards": c, "state": {
        "assoc_n": len(vals), "assoc_max": float(vals.max()), "assoc_share_at_cap": float(np.mean(vals >= a.m_max - 1e-9)),
        "adapter_size": ad.frob(), "adapter_cap": ad.a_max, "assoc_updates": len(st), "adapter_updates": len(ad_st),
        "assoc_step_mean": float(np.mean(st)), "assoc_step_nobrake_mean": float(np.mean(st_free)),
        "brake": float(np.sum(st) / np.sum(st_free)), "assoc_net_change": dM, "assoc_size": nM,
        "adapter_step_mean": float(np.mean(ad_st)), "adapter_net_change": float(np.linalg.norm(ad.A - A0))}}


def one_run(w, ex, bl, cond, order, passes, path=None, held=None):
    """held: (system, result) after pass 1 of the same run; the run continues from it"""
    _, _, params = conditions()["e_x2"]
    params = {k: dict(v) for k, v in params.items()}
    if cond == "b16":
        params["d"]["a_max"] = 16.0
    w.gte.new_run(f"long|{cond}|o{order}")
    if held:
        sysm, res = held
    else:
        sysm = System(w, "tuned", 1, "e", params)
        res = {"cond": cond, "order": order, "params": sysm.p, "passes": []}
    for p in range(len(res["passes"]) + 1, passes + 1):
        t0, l0 = time.time(), w.gte.n_live
        r = one_pass(w, ex, sysm, cond, stream_order(w, order, p))
        r.update(measure(w, sysm, bl), seconds=time.time() - t0, live=w.gte.n_live - l0)
        res["passes"].append(r)
        repeat_check(cond, order, p, r)
        if path:
            json.dump(res, open(path + ".partial", "w"))
        m = {s: [round(float(np.mean([x[k] for x in r["perq"][s].values()])), 3) for k in MET] for s in SETS}
        print(f"{cond} o{order} pass {p}: {r['seconds']:.0f}s live {r['live']} (total {w.gte.budget.used()}) {m} "
              f"new {r['new_gold']} +1 {r['rewards']['plus']} wrong {r['rewards']['wrong_plus']} "
              f"expl {r['rewards']['explored_plus']}/{r['rewards']['explored_wrong_plus']} "
              f"A {r['state']['adapter_size']:.2f} |M|max {r['state']['assoc_max']:.2f} brake {r['state']['brake']:.3f}", flush=True)
    if path:
        replace(path + ".partial", path)
    return sysm, res


def compare(r, old):
    """differences between a pass and a saved stream_explore run"""
    bad = [f"{s} q{q} {k}: {r['perq'][s][q][k]} vs {v}" for s in SETS for q, m in old["perq"][s].items()
           for k, v in m.items() if r["perq"][s][q][k] != v]
    bad += [f"{k}: {r['rewards'][k]} vs {old['rewards'][k]}" for k in COUNTS if r["rewards"][k] != old["rewards"][k]]
    if r["new_gold"] != old["new_gold"]:
        bad.append(f"new_gold: {r['new_gold']} vs {old['new_gold']}")
    return bad


def repeat_check(cond, order, p, r):
    """a (re)started b or d run must repeat its checked pass 1 (= the saved run, pool sizes aside);
    b order 1 also the passes made before the first stop, exactly. Stops at the first difference."""
    k = f"{cond}__o{order}"
    tests = []
    if p == 1 and cond in ("b", "d") and os.path.exists(f"{OUT}/ref.json") and os.environ["PYTHONHASHSEED"] == "1":
        old = json.load(open(f"{SAVED}/{k}.json"))
        tests.append(("the saved run", [d for d in compare(r, old) if not d.startswith(POOL)]))
    first = f"{OUT}/{k}_first_stop.json"
    if os.path.exists(first) and os.environ["PYTHONHASHSEED"] == "1":
        old = json.load(open(first))["passes"]
        if p <= len(old):
            tests.append(("the run before the first stop", compare(r, old[p - 1])))
    for what, bad in tests:
        if bad:
            json.dump({"run": k, "pass": p, "against": what, "differences": bad}, open(f"{OUT}/repeat_failed.json", "w"), indent=1)
            raise SystemExit(f"STOPPED: {k} pass {p} differs from {what}: {len(bad)} differences, {bad[:12]}")
        print(f"   {k} pass {p}: equal to {what}", flush=True)


def check(w, ex, bl):
    """pass 1 against the saved runs -> {(cond, order): (system, result)}, or None"""
    ref = measure(w, System(w, "tuned", 1, "a"), bl)
    old = json.load(open("results/stream/confirm/ref__o1.json"))["checkpoints"][-1]
    out, held = {"ref": [s for s in SETS if ref["perq"][s] != old[s + "_perq"]]}, {}
    for o in ORDERS:
        for cond in ("b", "d"):
            held[cond, o] = one_run(w, ex, bl, cond, o, 1)
            out[f"{cond}__o{o}"] = compare(held[cond, o][1]["passes"][0], json.load(open(f"{SAVED}/{cond}__o{o}.json")))
            print("   differences:", len(out[f"{cond}__o{o}"]), out[f"{cond}__o{o}"][:12], flush=True)
    def r20(perq, s):
        return float(np.mean([m["fused_r20"] for m in perq[s].values()]))
    gate = {}
    for cond in ("b", "d"):
        for s in SETS:
            new = [r20(held[cond, o][1]["passes"][0]["perq"], s) for o in ORDERS]
            sav = [r20(json.load(open(f"{SAVED}/{cond}__o{o}.json"))["perq"], s) for o in ORDERS]
            d = float(np.mean(new) - np.mean(sav))
            gate[f"{cond}|{s}|fused_r20"] = {"now": new, "saved": sav, "mean_now": float(np.mean(new)),
                                             "mean_saved": float(np.mean(sav)), "diff": d, "ok": abs(d) <= TOL}
    ok = not out["ref"] and all(g["ok"] for g in gate.values())
    json.dump({"ok": ok, "hash_seed": os.environ["PYTHONHASHSEED"], "tolerance": TOL, "ref_identical": not out["ref"],
               "identical_except_pool_sizes": not any(not d.startswith(POOL) for v in out.values() for d in v),
               "gate": gate, "differences": out}, open(f"{OUT}/check.json", "w"), indent=1)
    for k, g in gate.items():
        print(f"   {k}: {g['mean_now']:.5f} vs saved {g['mean_saved']:.5f}, diff {g['diff']:+.5f} {'ok' if g['ok'] else 'TOO LARGE'}")
    print("CHECK", "OK" if ok else "FAILED", {k: len(v) for k, v in out.items()}, flush=True)
    return held if ok else None


def go():
    need_hash_seed(("1",))
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # no idle sleep while this process lives
    w, ex, bl = setup()
    todo = [(c, o) for c in ("b", "d", "b16") for o in ORDERS if not os.path.exists(f"{OUT}/{c}__o{o}.json")]
    held = {}
    if not os.path.exists(f"{OUT}/ref.json"):                       # first start: check, then run
        held = check(w, ex, bl)
        if held is None:
            return
    x2 = conditions()["a_x2"][2]
    for n, p in (("ref_x2", x2), ("ref", None)):
        json.dump(measure(w, System(w, "tuned", 1, "a", p), bl), open(f"{OUT}/{n}.json", "w"))
    try:
        for cond, o in todo:
            one_run(w, ex, bl, cond, o, PASSES, f"{OUT}/{cond}__o{o}.json", held.pop((cond, o), None))
    except LiveBudgetExceeded as e:
        print(f"STOPPED, live limit: {e}")
        return
    print("ALL DONE")


def noise():
    seed = need_hash_seed(("2", "3"))
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    w, ex, bl = setup(f"{OUT}/live_noise_gte_mb.npz")
    one_run(w, ex, bl, "b", 1, 1, f"{OUT}/noise_hash{seed}__b__o1.json")


def report():
    ref = {n: json.load(open(f"{OUT}/{n}.json")) for n in ("ref", "ref_x2")}
    R = {}
    for c in ("b", "d", "b16"):
        r = [json.load(open(f"{OUT}/{c}__o{o}.json")) for o in ORDERS if os.path.exists(f"{OUT}/{c}__o{o}.json")]
        if r:
            R[c] = r

    def vec(c, p, s, m):                                 # per question, mean over orders
        if c in ref:
            return np.array([v[m] for _, v in sorted(ref[c]["perq"][s].items())])
        return np.mean([[v[m] for _, v in sorted(r["passes"][p - 1]["perq"][s].items())] for r in R[c]], axis=0)

    def test(a, b):
        d = a - b
        lo, hi = boot(d)
        p = float(_paired_p(d, np.zeros_like(d)))
        return {"delta": float(d.mean()), "lo": lo, "hi": hi, "p": p, "sig": bool((lo > 0 or hi < 0) and p < .05)}
    out = {"orders": {c: [r["order"] for r in v] for c, v in R.items()}, "abs": {}, "tests": {}, "per_pass": {}}
    for s in SETS:
        for m in MET:
            for c in ref:
                out["abs"][f"{c}|{s}|{m}"] = float(vec(c, 0, s, m).mean())
            out["tests"][f"ref_x2-ref|{s}|{m}"] = test(vec("ref_x2", 0, s, m), vec("ref", 0, s, m))
            for c in R:
                out["abs"][f"{c}|{s}|{m}"] = [float(vec(c, p, s, m).mean()) for p in range(1, PASSES + 1)]
                for p in range(1, PASSES + 1):
                    out["tests"][f"{c}p{p}-ref|{s}|{m}"] = test(vec(c, p, s, m), vec("ref", 0, s, m))
                out["tests"][f"{c}p5-{c}p1|{s}|{m}"] = test(vec(c, 5, s, m), vec(c, 1, s, m))
                out["tests"][f"{c}p5-ref_x2|{s}|{m}"] = test(vec(c, 5, s, m), vec("ref_x2", 0, s, m))
            if "b16" in R and out["orders"]["b16"] == out["orders"]["b"]:
                out["tests"][f"b16p5-bp5|{s}|{m}"] = test(vec("b16", 5, s, m), vec("b", 5, s, m))
    for c, v in R.items():
        out["per_pass"][c] = []
        for p in range(PASSES):
            P = [r["passes"][p] for r in v]
            row = {k: float(np.mean([x["rewards"][k] for x in P])) for k in COUNTS}
            row.update({k: float(np.mean([x["state"][k] for x in P])) for k in P[0]["state"]})
            row.update({f"new_gold_{s}": float(np.mean([x["new_gold"][s] for x in P])) for s in SETS})
            row.update(live=sum(x["live"] for x in P), seconds=float(np.mean([x["seconds"] for x in P])))
            out["per_pass"][c].append(row)
    if out["orders"].get("b") == list(ORDERS):
        t1, t2 = out["tests"]["bp5-bp1|H_q|fused_r20"], out["tests"]["bp5-ref|H_q|fused_r20"]
        out["decision"] = {"vs_pass1": t1, "vs_no_learning": t2, "helps": bool(t1["lo"] > 0 and t2["lo"] > 0)}
    json.dump(out, open(f"{OUT}/summary.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("orders", "decision", "abs", "per_pass") if k in out}, indent=1))
    for k, t in out["tests"].items():
        print(f"{k:32s} {t['delta']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}] p {t['p']:.4f}{' SIG' if t['sig'] else ''}")


def chart():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.load(open(f"{OUT}/summary.json"))
    ink, soft, grid = "#191919", "#666666", "#e4e4e4"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": ink, "axes.labelcolor": soft,
                         "xtick.color": soft, "ytick.color": soft, "axes.edgecolor": grid})
    series = [("b", "gte_mb teacher, cap 4", "#257de0"), ("d", "Oracle, cap 4 (upper bound)", "#f47230"),
              ("b16", "gte_mb teacher, cap 16", "#00b894")]
    cols = [("snn_r10", "SNN recall@10"), ("fused_r20", "Fused R@20"), ("hit1", "hit@1 after gte_mb"),
            ("new", "New right chunks per run")]
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.4), dpi=150)
    x = range(1, PASSES + 1)
    for r, (s, name) in enumerate((("H_q", "H_q: new questions, known conversations"),
                                   ("H_conv", "Conversation 9: unseen"))):
        for k, (m, title) in enumerate(cols):
            a = ax[r][k]
            ref = 0 if m == "new" else d["abs"][f"ref|{s}|{m}"]
            a.axhline(ref, color=soft, lw=1.5, ls=(0, (4, 2.7)), zorder=2, label="No learning x1")
            for c, lab, col in series:
                if c in d["per_pass"]:
                    y = [q[f"new_gold_{s}"] for q in d["per_pass"][c]] if m == "new" else d["abs"][f"{c}|{s}|{m}"]
                    a.plot(x, y, color=col, lw=2, marker="o", ms=7, mec="white", mew=1.4, label=lab, zorder=3)
            lo, hi = a.get_ylim()
            if m != "new" and hi - lo < .05:                 # same minimum span, so noise does not look like a trend
                mid = (lo + hi) / 2
                a.set_ylim(mid - .025, mid + .025)
            a.set_title(title, fontsize=10.5, loc="left", color=ink)
            a.set_xticks(list(x))
            a.grid(axis="y", color=grid, lw=.8)
            a.set_axisbelow(True)
            a.spines[["top", "right", "left"]].set_visible(False)
            a.tick_params(length=0)
            if r == 1:
                a.set_xlabel("Passes over the 848 questions")
    fig.subplots_adjust(left=.045, right=.99, top=.81, bottom=.08, hspace=.5, wspace=.24)
    for r, name in ((0, "H_q: new questions from known conversations"), (1, "Conversation 9: unseen")):
        fig.text(.012, ax[r][0].get_position().y1 + .052, name, fontsize=11, fontweight="bold")
    h, l = ax[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(.006, .955), ncol=4, frameon=False, fontsize=10)
    fig.text(.012, .962, "Learning for five passes: exploratory, mean of 3 question orders", fontsize=13, fontweight="bold")
    fig.savefig(f"{OUT}/curves.png")


if __name__ == "__main__":
    {"go": go, "noise": noise, "report": report, "chart": chart}[sys.argv[1]]()
