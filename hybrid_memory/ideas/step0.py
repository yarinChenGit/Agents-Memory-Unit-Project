"""
Step 0 of the SNN ideas: setup and failure map. Rules: docs/ideas/PRE_0.md (fixed before any run).

    PYTHONHASHSEED=1 python -m hybrid_memory.ideas.step0 COMMAND      # results in results/ideas/

    reproduce    stop rule: the rebuilt lists equal the saved ones
    reserved     cost of x2 and of R reserved places, planted chunks; freezes R
    testtest     (a) a copy of S0, (b) 20 planted chunks
    power        the smallest visible gain (simulation)
    listlength   100 against 50 chunks per search, through MemoryUnit
    names        S0 with names and topics switched on
    failuremap   failure_map.csv, one row per question and right chunk
    baseline     hit@1 and recall@5 after A0+A3
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter

import numpy as np

from ..bonus_test import load_lists
from ..embed_diag import _SPEAKER, _classify, body, spoken, words
from ..hybrid_benchmark import snn_kwargs
from . import harness as h
from .harness import CONVS, DEPTH, N_EACH, RES, SEEDS, SETTINGS, World, compare, evaluate, merge, paired, save_json, tuned

RS, PLACES, MAX_COST = (1, 2, 3, 5), (1, 3, 5), 0.005
OPTIONS = ("x1", "x2", *(("R", r) for r in RS))
name = h.option_name


def keys(w):
    return [(s, q) for s in SEEDS for q in w.qs]


def table(head, rows):
    rows = [[f"{x:.4f}" if isinstance(x, float) else str(x) for x in r] for r in [head, *rows]]
    wid = [max(map(len, c)) for c in zip(*rows)]
    for r in rows:
        print("  " + "  ".join(x.ljust(n) if i == 0 else x.rjust(n) for i, (x, n) in enumerate(zip(r, wid))))


# -------------------------------------------------------------- reproduce
def reproduce(w):
    want, out = {"per_conversation": .816, "pooled": .793}, {}
    for st in SETTINGS:
        new, old = w.S0(st), {k: v[0] for k, v in load_lists(st).items() if k[1] in w.gold}
        assert set(new) == set(old) == set(keys(w))
        z, saved = np.load(f"colab_lists/snn/snn_{st}.npz")["a"], {}
        for s, q, _, c in z.tolist():
            saved.setdefault((s, q), []).append(c)
        d, own = DEPTH, w.snn(st)
        r = float(w.recall(new).mean())
        out[st] = {"lists": len(new), "top20_equal_in_order": sum(new[k][:d] == old[k][:d] for k in new),
                   "top20_equal_in_content": sum(set(new[k][:d]) == set(old[k][:d]) for k in new), "whole_list_equal": sum(new[k] == old[k] for k in new),
                   "snn_list_equal_to_colab": sum(own[k] == saved.get(k, []) for k in new), "snn_lists_shorter_than_50": sum(len(own[k]) < N_EACH for k in new),
                   "recall@20": r, "recall@20_per_seed": w.recall(new).mean(1).tolist(), "expected": want[st],
                   "different": [k for k in new if new[k][:d] != old[k][:d]]}
        out[st]["ok"] = out[st]["top20_equal_in_order"] == len(new) and f"{r:.3f}" == f"{want[st]:.3f}"
    out["ok"] = all(out[st]["ok"] for st in SETTINGS)
    save_json(f"{RES}/reproduce.json", out)
    k = ("lists", "top20_equal_in_order", "top20_equal_in_content", "whole_list_equal", "snn_list_equal_to_colab", "snn_lists_shorter_than_50", "recall@20", "ok")
    table(("", *SETTINGS), [(x, *(out[st][x] for st in SETTINGS)) for x in k])
    if not out["ok"]:
        raise SystemExit("STOP: today's system is not reproduced")


def need_reproduced():
    f = f"{RES}/reproduce.json"
    if not (os.path.exists(f) and json.load(open(f))["ok"]):
        raise SystemExit("run `reproduce` first: the stop rule has not passed")


# --------------------------------------------------------------- reserved
def plant(snn, c, place):
    """c moved to `place` (1 = first), the others keep their order, never longer than 50"""
    rest = [x for x in snn if x != c]
    return (rest[:place - 1] + [c] + rest[place - 1:])[:N_EACH]


def reserved(w):
    out = {"rule": f"largest R of {RS} whose cost per conversation is at most {MAX_COST}", "costs": {}, "planted": {}}
    for st in SETTINGS:
        own, base = w.snn(st), w.base(st)
        R = {o: w.recall(w.merged(st, own, o)) for o in OPTIONS}
        x1 = R["x1"]
        out["costs"][st] = {name(o): {"recall@20": float(r.mean()), "per_seed": r.mean(1).tolist(), "cost": float(x1.mean() - r.mean()),
                                      "cost_per_seed": (x1 - r).mean(1).tolist(), "vs_x1": paired(r.mean(0), x1.mean(0))} for o, r in R.items()}
        s0 = w.S0(st)
        miss = [(k, c) for k in keys(w) for c in sorted(w.gold[k[1]] - set(s0[k][:DEPTH]))]
        got = {f"place {p}": {name(o): [sum(c in merge((*base[k[1]], plant(own[k], c, p)), st, o)[:DEPTH] for k, c in miss if k[0] == s) for s in SEEDS]
                              for o in OPTIONS} for p in PLACES}
        alone = [(k, c) for k, c in miss if c not in base[k[1]][0] and c not in base[k[1]][1]]
        got_alone = {f"place {p}": {name(o): sum(c in merge((*base[k[1]], plant(own[k], c, p)), st, o)[:DEPTH] for k, c in alone) for o in OPTIONS} for p in PLACES}
        out["planted"][st] = {"in_neither_bm25_nor_dense_top50": {"missing_chunks": len(alone), "through": got_alone}, "missing_chunks_per_seed": [sum(k[0] == s for k, _ in miss) for s in SEEDS], "missing_chunks": len(miss),
                              "list_too_short_for_place": {f"place {p}": sum(len(set(own[k]) - {c}) < p - 1 for k, c in miss) for p in PLACES},
                              "through_per_seed": got, "through": {p: {o: sum(v) for o, v in d.items()} for p, d in got.items()},
                              "share": {p: {o: sum(v) / len(miss) for o, v in d.items()} for p, d in got.items()}}
        print(f"\n{st}: recall@20 of S0")
        table(("option", "seed 1", "seed 2", "seed 3", "mean", "cost", "p"),
              [(o, *v["per_seed"], v["recall@20"], v["cost"], v["vs_x1"]["p"]) for o, v in out["costs"][st].items()])
        P = out["planted"][st]
        print(f"  planted right chunks that reach the top 20, of {P['missing_chunks']} (three seeds)")
        table(("place in the SNN's list", *map(name, OPTIONS)), [(p, *(f"{n} ({P['share'][p][o]:.1%})" for o, n in d.items())) for p, d in P["through"].items()])
        print(f"  only those that are in no top 50 of BM25 or dense, of {len(alone)}")
        table(("place in the SNN's list", *map(name, OPTIONS)), [(p, *d.values()) for p, d in got_alone.items()])
    good = [r for r in RS if out["costs"]["per_conversation"][f"R{r}"]["cost"] <= MAX_COST]
    out["R"] = max(good) if good else None
    save_json(f"{RES}/reserved.json", out)
    if not good:
        raise SystemExit("STOP: no R costs at most 0.005. Nothing is frozen; ask the user")
    frozen = {"R": out["R"], "rule": out["rule"], "decided_on": "per_conversation, S0, 383 tuning questions, mean of seeds 1-3",
              "costs": {st: {o: v["cost"] for o, v in out["costs"][st].items()} for st in SETTINGS},
              "PRE_0_sha256": hashlib.sha256(open("docs/ideas/PRE_0.md", "rb").read()).hexdigest()}
    if os.path.exists(h.FROZEN_R):
        assert json.load(open(h.FROZEN_R)) == frozen, "frozen_R.json says something else: not overwritten"
    else:
        save_json(h.FROZEN_R, frozen)
    print(f"\nfrozen: R = {out['R']}")


# --------------------------------------------------------------- testtest
def testtest(w):
    st, s0, own = "per_conversation", w.S0("per_conversation"), w.snn("per_conversation")
    a = evaluate(w, "S0 copy", {"today": lambda s, q: list(own[s, q])}, st)
    miss = {q: sorted(w.gold[q] - set(s0[1, q][:DEPTH])) for q in w.qs}
    drawn = sorted(np.random.default_rng(0).choice([q for q in w.qs if miss[q]], 20, replace=False).tolist())
    new, by_hand = dict(s0), 0.0
    for q in drawn:
        c, gold = miss[q][0], w.gold[q]
        for s in SEEDS:
            old = s0[s, q]
            new[s, q] = [c] + [x for x in old if x != c]
            if c not in old[:DEPTH]:                                     # one comes in, the 20th goes out
                by_hand += (1 - (old[DEPTH - 1] in gold)) / len(gold) / len(SEEDS) / len(w.qs)
    b = compare(w, new, st, name="20 planted")
    for r in (a, b):                                                     # invented systems: nobody has to score their pairs
        h.write_missing(f"{r['name']}_{st}", [])
        r.pop("final_ranking")
    v = b["vs_S0"]
    out = {"a": a, "b": {"questions": drawn, "chunks": [miss[q][0] for q in drawn], "gain_by_hand": by_hand, "result": b}}
    out["a_ok"] = (a["vs_S0"]["gain"] == 0 and a["new_finds"]["chunks"] == a["losses"]["chunks"] == 0
                   and not any(a[k][x] for k in ("questions_top20_changed", "questions_own_list_changed") for x in ("content", "content_or_order")))
    out["b_ok"] = abs(v["gain"] - by_hand) < 1e-12 and v["ci"][0] > 0 and v["p"] < .05
    save_json(f"{RES}/testtest.json", out)
    table(("test", "gain", "low", "high", "p", "finds", "losses", "ok"),
          [(n, r["vs_S0"]["gain"], *r["vs_S0"]["ci"], r["vs_S0"]["p"], r["new_finds"]["chunks"], r["losses"]["chunks"], ok)
           for n, r, ok in (("(a) copy of S0", a, out["a_ok"]), ("(b) 20 planted", b, out["b_ok"]))])
    print(f"  (b) by hand: {by_hand:.10f}, harness: {v['gain']:.10f};  chosen in (a): {a['chosen']}")
    if not (out["a_ok"] and out["b_ok"]):
        raise SystemExit("STOP: the harness failed its own test")


# ------------------------------------------------------------------ power
def power(w, runs=1000, target=.8):
    """Right chunks a question has, misses and holds: S0 per conversation, by majority of the seeds."""
    s0, n = w.S0("per_conversation"), np.array([len(w.gold[q]) for q in w.qs])
    have = np.array([sum(sum(c in s0[s, q][:DEPTH] for s in SEEDS) >= 2 for c in w.gold[q]) for q in w.qs])
    can_win, can_lose = np.flatnonzero(have < n), np.flatnonzero(have > 0)
    out = {"runs": runs, "target": target, "questions_with_a_missing_chunk": len(can_win), "questions_with_a_chunk_to_lose": len(can_lose), "by_loss_share": {}}
    rows = []
    for i, share in enumerate((0, .01, .02, .04)):
        rng = np.random.default_rng([0, i])
        win = can_win[rng.random((runs, len(can_win))).argsort(1)]       # an order for each run; the first k questions gain
        lose = can_lose[rng.random((runs, len(can_lose))).argsort(1)][:, :round(share * len(can_lose))]
        D, line, curve = np.zeros((runs, len(n))), np.arange(runs)[:, None], []
        np.subtract.at(D, (line, lose), 1 / n[lose])
        for k in range(1, len(can_win) + 1):
            D[line[:, 0], win[:, k - 1]] += 1 / n[win[:, k - 1]]
            m = D.mean(1)
            curve.append((k, float(m.mean()), float(np.mean((h.flip_p(D) < .05) & (m > 0)))))
            if len(curve) > 3 and all(c[2] >= target for c in curve[-4:]):
                break                                                    # stays above the target
        hit = next((c for c in curve if c[2] >= target), None)
        out["by_loss_share"][str(share)] = {"questions_with_a_loss": lose.shape[1], "questions_with_a_find": hit and hit[0], "smallest_mean_gain": hit and hit[1],
                                            "power_there": hit and hit[2], "curve_finds_gain_power": curve}
        rows.append((f"{share:.0%}", lose.shape[1], *(hit or ("-",) * 3)))
    save_json(f"{RES}/power.json", out)
    print(f"  {len(can_win)} questions miss a right chunk, {len(can_lose)} have one to lose; {runs} runs")
    table(("loss share", "losses", "finds needed", "mean gain in recall@20", "power"), rows)


# ------------------------------------------------------------- listlength
def listlength(w):
    from ..memory_unit import MemoryUnit
    lengths, out, rows = (50, 100), {}, []
    for st in SETTINGS:
        t, top = tuned()[st], {n: {} for n in lengths}
        for m in w.ds.settings[st]:
            for seed in SEEDS:
                def build():
                    t0 = time.time()
                    with tempfile.TemporaryDirectory() as folder:
                        mu = MemoryUnit(folder, w.ds.X.shape[1], reranker=None, snn_params=snn_kwargs(t), n_each=lengths[0], seed=seed, learning=False,
                                        bm25_params={"k1": t["bm25_k1"], "b": t["bm25_b"]}, rrf_weights=t["rrf_weights"])
                        ids = m.chunk_ids.tolist()
                        mu.add_chunks([dict(chunk_id=c, file_path=f"conv_{x['conv']}.txt", start_byte=0, end_byte=1, section=x["dia_id"], file_hash="h",
                                            text=x["text"]) for c in ids for x in [w.ds.chunks[c]]], w.ds.X[ids])
                        res = {}
                        for n in lengths:
                            mu.n_each = n
                            res[n] = [[q, [x.chunk_id for x in mu.query(w.text(q), w.ds.Q[q], top_k=DEPTH, rerank=False).hits]] for q in m.q_index]
                        mu.store.con.close()
                    print(f"  {m.name} seed {seed} [{time.time() - t0:.0f}s]", flush=True)
                    return res
                code = hashlib.sha256(b"".join(open(f"hybrid_memory/{f}.py", "rb").read() for f in ("memory_unit", "bm25", "dense", "fusion"))).hexdigest()
                x = w.cached(f"unit_{m.name}_s{seed}", {"memory": m.name, "setting": st, "seed": seed, "tuned": t, "lengths": lengths, "code": code}, build)
                for n in lengths:
                    top[n].update({(seed, q): l for q, l in x[str(n)]})
        a, b, s0 = top[50], top[100], w.S0(st)
        same = lambda f: {"per_seed": [sum(f((s, q)) for q in w.qs) for s in SEEDS], "any_seed": sum(any(f((s, q)) for s in SEEDS) for q in w.qs)}
        ra, rb = w.recall(a).mean(0), w.recall(b).mean(0)
        out[st] = {"unit_with_50_equals_saved_top20": sum(a[k] == s0[k][:DEPTH] for k in a), "lists": len(a),
                   "questions_content_changed": same(lambda k: set(a[k]) != set(b[k])), "questions_only_order_changed": same(lambda k: set(a[k]) == set(b[k]) and a[k] != b[k]),
                   "questions_nothing_changed": same(lambda k: a[k] == b[k]), "recall@20": {"50": float(ra.mean()), "100": float(rb.mean())}, "100_vs_50": paired(rb, ra)}
        v, o = out[st]["100_vs_50"], out[st]
        rows.append((st, f"{o['unit_with_50_equals_saved_top20']}/{len(a)}", *("/".join(map(str, o[k]["per_seed"])) + f" ({o[k]['any_seed']})" for k in
                    ("questions_content_changed", "questions_only_order_changed")), float(ra.mean()), float(rb.mean()), v["gain"], *v["ci"], v["p"]))
    save_json(f"{RES}/listlength.json", out)
    table(("setting", "50 = saved", "content changed, seeds 1/2/3 (any)", "only order", "R@20 50", "R@20 100", "gain", "low", "high", "p"), rows)


# ------------------------------------------------------------------ names
def names(w):
    st, g = "per_conversation", tuned()["pooled"]["gains"]
    gains = {k: g[k] for k in ("entity", "concept")}
    own = w.snn(st, gains=gains)
    r = compare(w, w.merged(st, own), st, own, "S0 with names and topics")
    save_json(f"{RES}/names.json", {"gains": gains, "merge": "x1", "result": r})
    v = r["vs_S0"]
    print("  gains", gains, "merge x1")
    table(("", "S0", "with names", "gain", "low", "high", "p", "finds", "losses", "top 20 changed"),
          [("recall@20", *r["recall@20"].values(), v["gain"], *v["ci"], v["p"], r["new_finds"]["chunks"], r["losses"]["chunks"], r["questions_top20_changed"]["content"])])
    table(("conversation", "S0", "with names"), [(c, x["S0"], x[r["name"]]) for c, x in r["by_conversation"].items()])


# ------------------------------------------------------------- failuremap
CATEGORY = {1: "multi-hop", 2: "temporal", 3: "open-domain / commonsense", 4: "single-hop"}
CUES = ("why", "because", "before", "after", "first", "next", "when", "how long")
SHORT = {"date": "date only", "short reply": "short reply", "context": "neighbouring turn", "different words": "different words",
         "detail": "detail in a long turn", "decoy": "decoy (wrong chunk shares more words)", "other": "other"}
STAGES = ("in the SNN's top 20, lost in the merge", "in BM25's or dense's top 20, not merged", "in some top 50, in no top 20", "in no list's top 50")


def reasons(w, q, c, wrong, speakers):
    """every rule of embed_diag._classify that fits, in its order; "other" only if none does"""
    ch, qs = w.ds.chunks, w.ds.qs[q]
    qw = words(qs["question"], speakers)
    shared = lambda j: len(qw & words(body(ch[j]["text"]), speakers))
    n, g, session = len(spoken(ch[c]["text"]).split()), shared(c), ch[c]["dia_id"].split(":")[0]
    near = max((shared(j) for j in (c - 1, c + 1) if 0 <= j < len(ch) and ch[j]["conv"] == ch[c]["conv"] and ch[j]["dia_id"].split(":")[0] == session), default=0)
    rules = (("date only", qs["category"] == 2 or qs["question"].lower().startswith("when")), ("short reply", n <= 8), ("neighbouring turn", g == 0 and near > 0),
             ("different words", g == 0), ("detail in a long turn", n >= 30), (SHORT["decoy"], shared(wrong) > g))
    return [r for r, yes in rules if yes] or ["other"], n


def failuremap(w):
    st = "per_conversation"
    base, own, s0, ch = w.base(st), w.snn(st), w.S0(st), w.ds.chunks
    rank = lambda l, c: l.index(c) + 1 if c in l else None
    speakers, sessions = {}, w.ds.settings[st]
    for x in ch:
        if x["conv"] in CONVS and _SPEAKER.match(x["text"]):
            speakers.setdefault(x["conv"], set()).add(_SPEAKER.match(x["text"]).group(1))
    rows = []
    for q in w.qs:
        conv, wrong = w.ds.qs[q]["conv"], next(c for c in s0[1, q] if c not in w.gold[q])
        sp = {x.lower() for x in speakers[conv]} | speakers[conv]
        s = next(x for x in sessions if q in x.gold)
        for c in sorted(w.gold[q]):
            B, D = (rank(l, c) for l in base[q])
            S, M = ([rank(x[s_, q], c) for s_ in SEEDS] for x in (own, s0))
            out20, snn20 = [m is None or m > DEPTH for m in M], [r is not None and r <= DEPTH for r in S]
            missing = sum(out20) >= 2
            why, n = reasons(w, q, c, wrong, sp)
            assert SHORT[next(k for k in SHORT if _classify(w.ds, s, q, c, wrong, sp)[0].startswith(k))] == why[0]
            two = lambda deep: sum(o and r is not None and r <= deep for o, r in zip(out20, S)) >= 2     # same seeds
            in20 = any(r is not None and r <= DEPTH for r in (B, D))
            stage = "" if not missing else STAGES[0] if two(DEPTH) else STAGES[1] if in20 else STAGES[2] if B or D or two(N_EACH) else STAGES[3]
            text = w.text(q)
            below = lambda r: f"below {N_EACH}" if r is None else r
            rows.append({"q": q, "conv": conv, "chunk_id": c, "dia_id": ch[c]["dia_id"], "category": w.ds.qs[q]["category"], "category_name": CATEGORY[w.ds.qs[q]["category"]],
                         "question": text, "rank_bm25": below(B), "rank_dense": below(D), **{f"rank_snn_s{s_}": below(r) for s_, r in zip(SEEDS, S)},
                         **{f"rank_merged_s{s_}": below(r) for s_, r in zip(SEEDS, M)},
                         "status": "missing" if missing else "first" if sum(m == 1 for m in M) >= 2 else "top 20",
                         "lost_in_merge": "yes" if missing and two(DEPTH) else "no", "lowest_stage": stage, "reason_1": why[0], "reason_2": (why + [""])[1],
                         "cue_words": "; ".join(x for x in CUES if re.search(r"\b" + x.replace(" ", r"\s+") + r"\b", text, re.I)), "spoken_words": n, "chunk_text": ch[c]["text"],
                         "_also20": missing and two(DEPTH) and in20, "_every": missing and all(b for o, b in zip(out20, snn20) if o), "_seeds": sum(out20)})
    assert len(rows) == 519
    cols = [k for k in rows[0] if k[0] != "_"]
    with open(f"{RES}/failure_map.csv", "w", encoding="utf-8", newline="\n") as f:
        wr = csv.DictWriter(f, cols, extrasaction="ignore", lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)

    miss = [r for r in rows if r["status"] == "missing"]
    cues = lambda r: r["cue_words"].split("; ") if r["cue_words"] else ["(none)"]
    cat = lambda r: f"{r['category']} {r['category_name']}"
    count = lambda f, rr=miss: dict(Counter(f(r) for r in rr).most_common())
    both = lambda f: {k: [v, sum(f(r) == k for r in miss)] for k, v in sorted(count(f, rows).items())}
    cross = lambda f, g: {a: {b: sum(f(r) == a and g(r) == b for r in miss) for b in sorted({g(r) for r in miss})} for a in count(f)}
    r1 = lambda r: r["reason_1"]
    n_g = {q: len(w.gold[q]) for q in w.qs}
    worth = lambda f: {k: sum(1 / n_g[r["q"]] for r in miss if f(r) == k) / len(w.qs) for k in count(f)}
    out = {"right_chunks": len(rows), "questions": len(w.qs), "status": count(lambda r: r["status"], rows), "missing": len(miss),
           "questions_with_a_missing_chunk": len({r["q"] for r in miss}), "missing_in_n_seeds": dict(sorted(Counter(r["_seeds"] for r in rows).items())),
           "lost_in_the_merge": sum(r["lost_in_merge"] == "yes" for r in miss), "lost_in_the_merge_if_every_missing_seed_must_agree": sum(r["_every"] for r in miss),
           "lost_in_the_merge_and_also_in_bm25_or_dense_top20": sum(r["_also20"] for r in miss),
           "by_reason": count(r1), "by_second_reason": count(lambda r: r["reason_2"] or "(none)"), "by_either_reason": {k: sum(k in (r["reason_1"], r["reason_2"]) for r in miss) for k in SHORT.values()},
           "by_lowest_stage": {k: sum(r["lowest_stage"] == k for r in miss) for k in STAGES},
           "all_and_missing_by_category": both(cat), "all_and_missing_by_reason": both(r1), "all_and_missing_by_conversation": both(lambda r: r["conv"]),
           "all_and_missing_by_cue_word": {k: [sum(k in cues(r) for r in rr) for rr in (rows, miss)] for k in (*CUES, "(none)")},
           "questions_all_and_missing_by_cue_word": {k: [len({r["q"] for r in rr if k in cues(r)}) for rr in (rows, miss)] for k in (*CUES, "(none)")},
           "reason_x_category": cross(r1, cat), "reason_x_lowest_stage": cross(r1, lambda r: r["lowest_stage"]), "category_x_lowest_stage": cross(cat, lambda r: r["lowest_stage"]),
           "recall@20_if_all_of_a_reason_were_found": worth(r1), "recall@20_if_all_of_a_stage_were_found": worth(lambda r: r["lowest_stage"]),
           "category_names_from": "docs/BENCHMARKS_EXPLAINED.md section C and hybrid_memory/embed_diag.py; data/locomo/locomo10.json holds only the numbers",
           "category_check": {cat(r): {"questions": len(Q), "start_with_when": sum(w.text(q).lower().startswith("when") for q in Q), "two_or_more_right_chunks": sum(n_g[q] > 1 for q in Q)}
                              for r in {x["category"]: x for x in rows}.values() for Q in [{x["q"] for x in rows if x["category"] == r["category"]}]}}
    save_json(f"{RES}/failure_map_counts.json", out)
    for k, v in out.items():
        if not isinstance(v, dict):
            print(f"  {k}: {v}")
        elif k.endswith("found") or not isinstance(next(iter(v.values())), dict):
            print(f"\n{k}")
            table(("", "all", "missing") if "all_and" in k else ("", "n"), [(a, *b) if isinstance(b, list) else (a, b) for a, b in v.items()])
        else:
            print(f"\n{k}")
            head = list(next(iter(v.values())))
            table(("", *head), [(a, *b.values()) for a, b in v.items()])


# --------------------------------------------------------------- baseline
def baseline(w):
    out = {}
    for st in SETTINGS:
        s0 = w.S0(st)
        need = w.missing_scores(s0)
        file = h.write_missing(f"S0_{st}", need)
        if need:
            out[st] = {"missing_pairs": len(need), "file": file}
            print(f"  {st}: {len(need)} pairs have no score ({dict(Counter(f for *_, f in need))}); list: {out[st]['file']}")
            continue
        m = w.final_measures(s0)
        out[st] = {k: {"mean": float(v.mean()), "per_seed": v.mean(1).tolist(), "by_conversation": {c: float(v[:, w.conv == c].mean()) for c in CONVS},
                       "ci": np.quantile(h._boot(len(w.qs)) @ v.mean(0), [.025, .975]).tolist()} for k, v in m.items()}
        print(f"\n{st}: S0, top 20 in the order of A0+A3")
        table(("", "seed 1", "seed 2", "seed 3", "mean", "low", "high", *(f"conv {c}" for c in CONVS)),
              [(k, *v["per_seed"], v["mean"], *v["ci"], *v["by_conversation"].values()) for k, v in out[st].items()])
    save_json(f"{RES}/baseline.json", out)


COMMANDS = {f.__name__: f for f in (reproduce, reserved, testtest, power, listlength, names, failuremap, baseline)}

if __name__ == "__main__":
    h.require_hashseed()
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(__doc__)
    if sys.argv[1] != "reproduce":
        need_reproduced()
    t0 = time.time()
    COMMANDS[sys.argv[1]](World())
    print(f"[{time.time() - t0:.0f}s]")
