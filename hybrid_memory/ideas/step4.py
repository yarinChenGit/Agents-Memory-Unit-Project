"""
Step 4 of the SNN ideas: two-step recall. Frozen rules: docs/ideas/PRE_4b.md. Results in results/ideas/step4/.
LoCoMo conversations 0-2, one memory per conversation. No model is loaded and nothing is scored.

    PYTHONHASHSEED=1 python -m hybrid_memory.ideas.step4 COMMAND

    ceiling     section 3 for A and B, with the luck reference -> ceiling.json, ceiling_rows.json
    run B       IDEA and PLAIN, 12 settings each               -> result_B.json, per_question_B.json
    extras B    section 6: kinds of features, extra checks     -> extras_B.json, missing_chunks_B.json, features_B.json,
                                                                  seconds_B.json (the only file that changes from run to run)
`run` and `extras` need VERSION.json (written by the manager) with the same version, and that version's ceiling at 0.02 or more.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np

from .. import link_test as lt
from ..fusion import rrf
from ..hybrid_benchmark import snn_kwargs
from ..limit_fair import CUT
from ..retrievers import bm25_for, dense_for, snn_for
from . import harness as h
from .harness import CONVS, DEPTH, N_EACH, SEEDS, World, paired, require_hashseed
from .two_step import KINDS, STRONGEST, Features, firing_order, n_topics, plain_list, plain_scores, second_wave, wave_start

OUT, ST = "results/ideas/step4", "per_conversation"
TRIAL = False                                                      # set by the tests, with invented right chunks and another folder
PRE, FROZEN = "docs/ideas/PRE_4b.md", "results/ideas/FROZEN_4b.json"
LAMBDAS, KS, NEEDED, LUCKY = (0.1, 0.3, 0.6), (1, 3), 0.02, 20
SETTINGS_12 = {f"lambda {l}, K {k}": (l, k) for l in LAMBDAS for k in KS}       # x merge x1, R = 12, in the order for ties
SYSTEMS, GROUPS = ("IDEA", "PLAIN"), ("all", "one right chunk", "two or more")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load(path):
    return json.load(open(path, encoding="utf-8"))


def write(path, obj, indent=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=indent, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)
    print("wrote", path, flush=True)


def rules():
    if sha(PRE) != load(FROZEN)[PRE]:
        raise SystemExit(f"{PRE} is not the frozen file")
    return sha(PRE)


def allowed(version):
    """may IDEA and PLAIN of this version be run?"""
    rules()
    f = f"{OUT}/VERSION.json"
    if not os.path.exists(f):
        raise SystemExit(f"STOP: {f} is missing: the user has not chosen a version")
    if load(f)["version"] != version:
        raise SystemExit(f"STOP: version {load(f)['version']} counts, not {version}")
    if not os.path.exists(f"{OUT}/ceiling.json"):
        raise SystemExit("STOP: no ceiling check")
    c = load(f"{OUT}/ceiling.json")
    if c["rules_sha256"] != sha(PRE) or not c["ceiling"][version] >= NEEDED:
        raise SystemExit(f"STOP: NO ROOM, or a ceiling made with other rules ({c['ceiling'][version]:.4f}, needed {NEEDED})")


# ------------------------------------------------------------------ one version of the network
class Step4:
    """SNNs, features and first steps of the three memories, for one version and all SNN seeds"""

    def __init__(self, w, version, seeds=SEEDS):
        self.w, self.version, self.s0, kw = w, version, w.S0(ST), snn_kwargs(h.tuned()[ST])
        self.f, self.one, self.m, self.of = {}, {}, {}, {}
        for s in w.ds.settings[ST]:
            texts, P = [w.ds.chunks[c]["text"] for c in s.chunk_ids], plain_scores(w.ds.X[s.chunk_ids], w.ds.Q[s.q_index])
            for seed in seeds:
                m = self.m[seed, s.name] = snn_for(w.ds, s, seed=seed, n_concepts=n_topics(version, len(s.chunk_ids)), **kw)
                f = self.f[seed, s.name] = Features(m, s.chunk_ids, texts, version)
                for q, p in zip(s.q_index, P):
                    self.one[seed, q] = {**self.first(m, s.chunk_ids, w.text(q), w.ds.Q[q]), "p": p, "asked": f.asked(w.text(q), w.ds.Q[q])}
            self.of.update({q: s for q in s.q_index})
        self.at = {s.name: {int(c): i for i, c in enumerate(s.chunk_ids)} for s in w.ds.settings[ST]}
        self.theta, self.tau = m.theta, m.tau

    @staticmethod
    def first(m, ids, text, embedding):
        """today's search: current with largest value 1, and spike times, of the chunks of this memory"""
        I = m.input_current(m.encode_query(text, embedding))
        return {"I": m.normalised_current(I)[ids], "t": m.spike_times(I)[ids]}

    def features(self, seed, q):
        return self.f[seed, self.of[q].name]

    def local(self, q, chunks):
        return [self.at[self.of[q].name][int(c)] for c in chunks]

    def seeds(self, seed, q, K):
        return self.local(q, self.s0[seed, q][:K])

    def feedback(self, seed, q, seeds, kinds=KINDS, without=None):
        """(columns, strengths, extra current with largest value 1). without: one column taken out of the 10 (no 11th moves up)"""
        f = self.features(seed, q)
        c, s = f.feedback(seeds, self.one[seed, q]["asked"], kinds)
        if without is not None:
            c, s = c[c != without], s[c != without]
        return c, s, f.extra(c, s, seeds)

    def own_list(self, system, seed, q, seeds, add):
        """the system's own list (chunk numbers), from lambda x extra current"""
        o, ids = self.one[seed, q], self.of[q].chunk_ids
        i = firing_order(second_wave(o["I"], o["t"], seeds, add, self.theta, self.tau), N_EACH) if system == "IDEA" else plain_list(o["p"], add, seeds, CUT, N_EACH)
        return [int(c) for c in ids[i]]

    def lists(self, system, lam, K, kinds=KINDS, qs=None):
        out = {}
        for seed in SEEDS:
            for q in self.w.qs if qs is None else qs:
                seeds = self.seeds(seed, q, K)
                out[seed, q] = self.own_list(system, seed, q, seeds, lam * self.feedback(seed, q, seeds, kinds)[2])
        return out

    def merged(self, q, own, option):
        return h.merge((*self.w.base(ST)[q], own), ST, option)


def group(w):
    """{name of the group: which of the questions}"""
    n = np.array([len(w.gold[q]) for q in w.qs])
    return dict(zip(GROUPS, (n > 0, n == 1, n > 1)))


# ------------------------------------------------------------------ ceiling
def missing_chunks(w):
    """[(q, chunk, seeds in which today's top 20 misses it)] for right chunks missing in at least 2 of 3 seeds"""
    s0 = w.S0(ST)
    out = [(q, c, [s for s in SEEDS if c not in s0[s, q][:DEPTH]]) for q in w.qs for c in sorted(w.gold[q])]
    return [x for x in out if len(x[2]) >= 2]


def lucky_chunks(w, miss):
    """for each missing right chunk 20 random wrong chunks that are in no seed's top 20 of this question"""
    rng, s0, out = np.random.default_rng(1), w.S0(ST), {}
    for q, c, _ in miss:
        pool = sorted(w.memory(ST, q) - w.gold[q] - {x for s in SEEDS for x in s0[s, q][:DEPTH]})
        out[q, c] = sorted(rng.choice(pool, LUCKY, replace=False).tolist())
    return out


def lifts(st, seed, q, chunks, R):
    """What one shared feature can do for each of `chunks`: {chunk: [(column, in at most 5%, place)]}, for every
    feature the chunk shares with one of the first 3 chunks and the question does not have. place = the better
    place in the merged list with x1 or with R reserved places when this feature alone is fed back."""
    f, o, seeds = st.features(seed, q), st.one[seed, q], st.seeds(seed, q, 3)
    at = st.local(q, chunks)
    cols = np.flatnonzero((f.W[seeds] > 0).any(0) & ~o["asked"] & (f.W[at] > 0).any(0))
    out = {c: [] for c in chunks}
    if len(cols):
        E = np.array([f.extra([j], [f.idf[j]], seeds) for j in cols])
        for j, t in zip(cols.tolist(), second_wave(o["I"], o["t"], seeds, LAMBDAS[-1] * E, st.theta, st.tau)):
            own = [int(c) for c in st.of[q].chunk_ids[firing_order(t, N_EACH)]]
            x1 = st.merged(q, own, "x1")
            both = (x1, h.reserve(x1, own, R))
            for c, i in zip(chunks, at):
                if f.W[i, j] > 0:
                    out[c].append((j, bool(f.rare[j]), min((l.index(c) + 1 for l in both if c in l), default=None)))
    return out


def best(shared, f, kinds=KINDS, rare=True):
    """(column, place) of the feature that brings the chunk highest; None without such a feature"""
    x = [(np.inf if p is None else p, j, p) for j, r, p in shared if (r or not rare) and KINDS[f.kind[j]] in kinds]
    return (min(x)[1], min(x)[2]) if x else None


def reached(b):
    return b is not None and b[1] is not None and b[1] <= DEPTH


def tally(w, miss, S, F, which, worth):
    """counts for one version, one 5% rule and one group. S[seed, q, c] = shared features; which(q) = in the group"""
    M = [(q, c, sd) for q, c, sd in miss if which[q]]
    n_q = sum(which.values())

    def count(kinds, rare):
        b = {(q, c, s): best(S[s, q, c], F[s, q], kinds, rare) for q, c, sd in M for s in sd}
        per = lambda test: [sum(test(v) for (_, _, s), v in b.items() if s == k) for k in SEEDS]
        hits = Counter((q, c) for (q, c, _), v in b.items() if reached(v))
        gain = sum(worth(q) for (q, _, _), v in b.items() if reached(v)) / len(SEEDS)
        return {"share a feature, per seed": per(lambda v: v is not None), "reach the top 20, per seed": per(reached), "reach the top 20, mean of the seeds": sum(map(reached, b.values())) / len(SEEDS),
                "chunks that reach it in at least 1 seed": len(hits), "in at least 2 seeds": sum(v > 1 for v in hits.values()),
                "gain in recall@20": gain / len(w.qs), "gain inside the group": gain / n_q}
    return {"questions": n_q, "missing right chunks": len(M), "missing, per seed": [sum(k in sd for *_, sd in M) for k in SEEDS],
            **{rule: {"any feature": count(KINDS, rare), **{f"only {k}": count((k,), rare) for k in KINDS}} for rule, rare in (("with the 5% rule", True), ("without the 5% rule", False))}}


def luck(miss, S, L, F, which):
    """share of right and of wrong (chunk, seed) pairs that share a feature / that one feature lifts into the top 20"""
    out = {}
    for rule, rare in (("with the 5% rule", True), ("without the 5% rule", False)):
        right = [best(S[s, q, c], F[s, q], KINDS, rare) for q, c, sd in miss if which[q] for s in sd]
        wrong = [best(L[s, q, c, x], F[s, q], KINDS, rare) for q, c, sd in miss if which[q] for s in sd for x in range(LUCKY)]
        out[rule] = {name: {"pairs": len(b), "share a feature": sum(v is not None for v in b), "reach the top 20": sum(map(reached, b)),
                            "part that shares": sum(v is not None for v in b) / max(len(b), 1), "part that reaches": sum(map(reached, b)) / max(len(b), 1)}
                     for name, b in (("right chunks", right), ("random wrong chunks", wrong))}
    return out


def ceiling(w=None):
    r_sha, w = rules(), w or World()
    R, miss, G = h.frozen_R(), missing_chunks(w), group(w)
    wrong, in_group = lucky_chunks(w, miss), {g: dict(zip(w.qs, x.tolist())) for g, x in G.items()}
    s0, worth = w.S0(ST), lambda q: 1 / len(w.gold[q])
    held = np.array([[bool(w.gold[q] & set(s0[s, q][:3])) for q in w.qs] for s in SEEDS])
    lacks = np.isin(w.qs, [q for q, *_ in miss])
    out = {"rules_sha256": r_sha, "decision": None, "ceiling": {}, "needed": NEEDED, "decides": "B", "missing right chunks": len(miss),
           "first 3 chunks hold a right chunk (share of questions, mean of the seeds)": {g: {"all questions": float(held[:, x].mean()), "questions with a missing right chunk": float(held[:, x & lacks].mean()),
                                                                                             "questions": int(x.sum()), "of them with a missing right chunk": int((x & lacks).sum())} for g, x in G.items()}, "versions": {}}
    rows = [{"q": q, "question": w.text(q), "conversation": w.ds.qs[q]["conv"], "chunk": c, "text": w.ds.chunks[c]["text"], "right chunks of the question": sorted(w.gold[q]),
             "missing in seeds": sd, "first 3 chunks": {s: s0[s, q][:3] for s in sd}} for q, c, sd in miss]
    for v in ("A", "B"):
        st, S, L, F = Step4(w, v), {}, {}, {}
        for q in dict.fromkeys(q for q, *_ in miss):
            mine = [(c, sd) for q_, c, sd in miss if q_ == q]
            for s in SEEDS:
                F[s, q], M = st.features(s, q), [c for c, sd in mine if s in sd]
                X = lifts(st, s, q, sorted({*M, *(x for c in M for x in wrong[q, c])}), R) if M else {}
                for c in M:
                    S[s, q, c] = X[c]
                    L.update({(s, q, c, i): X[x] for i, x in enumerate(wrong[q, c])})
        T = {g: tally(w, miss, S, F, which, worth) for g, which in in_group.items()}
        out["ceiling"][v] = T["all"]["with the 5% rule"]["any feature"]["gain in recall@20"]
        out["versions"][v] = {"features (seed 1), by conversation": {k: [int((f.kind == i).sum()) for f in (st.f[1, s.name] for s in w.ds.settings[ST])] for i, k in enumerate(KINDS)},
                              "of them in at most 5% of the chunks": {k: [int(((f.kind == i) & f.rare).sum()) for f in (st.f[1, s.name] for s in w.ds.settings[ST])] for i, k in enumerate(KINDS)},
                              "groups": T, "luck": {g: luck(miss, S, L, F, which) for g, which in in_group.items()}}
        for r, (q, c, sd) in zip(rows, miss):
            r[v] = {}
            for s in sd:
                f, b = F[s, q], best(S[s, q, c], F[s, q])
                shared = lambda rare: {k: [f.label[j][1] for j, ok, _ in S[s, q, c] if ok == rare and KINDS[f.kind[j]] == k] for k in KINDS}
                r[v][s] = {"shared features": shared(True), "shared, but in more than 5% of the chunks": shared(False), "best feature": b and list(f.label[b[0]]),
                           "place with it": b and b[1], "reached": reached(b)}
    out["decision"] = "GO ON" if out["ceiling"]["B"] >= NEEDED else "NO ROOM"
    write(f"{OUT}/ceiling.json", out)
    write(f"{OUT}/ceiling_rows.json", rows)
    return out


# ------------------------------------------------------------------ IDEA and PLAIN
def own_files(name, pairs):
    """the harness writes lists of pairs without a score; in this step they stay in this step's folder"""
    f = f"{OUT}/missing_pairs_{name}.csv".replace(" ", "_")
    if pairs:
        with open(f, "w", encoding="utf-8", newline="\n") as x:
            csv.writer(x, lineterminator="\n").writerows([("q", "c", "format"), *pairs])
        return f
    if os.path.exists(f):
        os.remove(f)
    return None


def split(w, new, old):
    """new and old: merged orders -> the paired test for all questions and for the two groups"""
    a, b = w.recall(new).mean(0), w.recall(old).mean(0)
    return {g: {"questions": int(x.sum()), "new": float(a[x].mean()), "old": float(b[x].mean()), **paired(a[x], b[x])} for g, x in group(w).items()}


def systems(st, system):
    return {label: st.lists(system, *x) for label, x in SETTINGS_12.items()}


def names_row(w):
    g = h.tuned()["pooled"]["gains"]
    own = w.snn(ST, gains={k: g[k] for k in ("entity", "concept")})
    return own, w.merged(ST, own)


def run(version, w=None):
    allowed(version)
    w = w or World()
    st, s0, today = Step4(w, version), w.S0(ST), w.snn(ST)
    differ = sum(l != today[k] for k, l in st.lists("IDEA", 0.0, 3).items())
    if differ:
        raise SystemExit(f"STOP: with lambda 0, {differ} lists are not today's")
    h.write_missing = own_files
    s0w = h.choose(w, {"S0": today}, ST)[0]
    own, tops = names_row(w)
    out = {"rules_sha256": sha(PRE), "version": version, "lists that differ from today's with lambda 0": differ, "S0 with names and topics": h.compare(w, tops, ST, own, "S0 with names and topics", s0w)}
    out["S0w"] = h.compare(w, s0w, ST, None, "S0w")
    T, O, P = {"S0": s0, "S0w": s0w, "S0 with names and topics": tops}, {"S0": today}, {}
    for k in SYSTEMS:
        S = systems(st, k)
        out[k] = h.evaluate(w, k, S, ST)
        T[k], O[k], P[k], _ = h.choose(w, S, ST)
    wanted = out["IDEA"]["verdict"] == "PROMISING" or out["IDEA"]["verdict"].startswith("PASSED")
    for k in ("S0w", "S0 with names and topics", *SYSTEMS) if not wanted else ():      # hit@1 and recall@5 only if IDEA is PASSED so far or PROMISING
        out[k]["final_ranking"] = "not needed by the rule"
        own_files(f"{k}_{ST}", [])
    d = paired(w.recall(T["IDEA"]).mean(0), w.recall(T["PLAIN"]).mean(0))
    out["IDEA_vs_PLAIN"] = {**d, "the neurons help": bool(round(d["gain"], 12) >= .01 and d["ci"][0] > 0 and d["p"] < .05)}
    out["questions with one and with two or more right chunks"] = {f"{a} against {b}": split(w, T[a], T[b]) for a, b in (
        ("IDEA", "S0"), ("PLAIN", "S0"), ("S0w", "S0"), ("S0 with names and topics", "S0"), ("IDEA", "S0w"), ("PLAIN", "S0w"), ("IDEA", "PLAIN"))}
    write(f"{OUT}/result_{version}.json", out)

    place = lambda l, c: l.index(c) + 1 if c in l else None
    per = {}
    for q, conv in zip(w.qs, w.conv.tolist()):
        x = per[q] = {"question": w.text(q), "conversation": conv, "right": sorted(w.gold[q]), "rank in BM25 and dense": {c: [place(l, c) for l in w.base(ST)[q]] for c in sorted(w.gold[q])}}
        for k in ("S0", *SYSTEMS):
            x[k] = {"own list": {s: O[k][s, q] for s in SEEDS}, "merged top 20": {s: T[k][s, q][:DEPTH] for s in SEEDS},
                    "rank of the right chunks (own list, merged)": {c: {s: [place(O[k][s, q], c), place(T[k][s, q], c)] for s in SEEDS} for c in sorted(w.gold[q])}}
            if k != "S0":
                label, option = P[k][conv]
                x[k]["setting"], K = [label, h.option_name(option)], SETTINGS_12[label][1]
                x[k]["feedback"] = {}
                for s in SEEDS:
                    c, strength, _ = st.feedback(s, q, st.seeds(s, q, K))
                    x[k]["feedback"][s] = {"seeds": s0[s, q][:K], "features": [[*st.features(s, q).label[j], float(v)] for j, v in zip(c, strength)]}
    write(f"{OUT}/per_question_{version}.json", per, None)
    return out


# ------------------------------------------------------------------ extra checks
class Chosen:
    """IDEA and PLAIN with the settings already chosen (one setting per left-out conversation)"""

    def __init__(self, st):
        w = self.w = st.w
        self.st, self.s0, self.keys = st, st.s0, [(s, q) for s in SEEDS for q in w.qs]
        conv = dict(zip(w.qs, w.conv.tolist()))
        self.top, self.own, self.pick, self.set = {}, {}, {}, {}
        for k in SYSTEMS:
            self.top[k], self.own[k], self.pick[k], _ = h.choose(w, systems(st, k), ST)
            self.set[k] = {q: (*SETTINGS_12[self.pick[k][conv[q]][0]], self.pick[k][conv[q]][1]) for q in w.qs}     # lambda, K, merge

    def rerun(self, k, s, q, seeds=None, **how):
        """own list and merged order of one question; how: kinds or without"""
        lam, K, option = self.set[k][q]
        seeds = self.st.seeds(s, q, K) if seeds is None else seeds
        own = self.st.own_list(k, s, q, seeds, lam * self.st.feedback(s, q, seeds, **how)[2])
        return own, self.st.merged(q, own, option)

    def came(self, k, s, q):
        """(chunks that came into the top 20, chunks that left it), each in its list's order"""
        a, b = self.top[k][s, q][:DEPTH], self.s0[s, q][:DEPTH]
        return [c for c in a if c not in b], [c for c in b if c not in a]


SHORT = ("recall@20", "vs_S0", "new_finds", "losses", "questions_top20_changed", "verdict")


def kinds_of_features(x, k, s0w):
    """section 6, (a) to (d), for one system"""
    w, st, full = x.w, x.st, x.w.recall(x.top[k]).mean(0)
    out = {"with all kinds": {"recall@20": float(full.mean()), "vs_S0": paired(full, w.recall(x.s0).mean(0))}}
    for title, some in (("(a) only this kind", lambda kind: (kind,)), ("(b) all kinds but this one", lambda kind: tuple(y for y in KINDS if y != kind))):
        out[title] = {}
        for kind in KINDS:
            R = {(s, q): x.rerun(k, s, q, kinds=some(kind)) for s, q in x.keys}
            own, top = ({key: v[i] for key, v in R.items()} for i in (0, 1))
            r = h.compare(w, top, ST, own, f"{k}, {title} {kind}", s0w)
            out[title][kind] = {**{y: r[y] for y in SHORT}, "against all kinds": paired(w.recall(top).mean(0), full)}
    share, number = {"new finds": [], "losses": []}, []
    for s, q in x.keys:
        f, K = st.features(s, q), x.set[k][q][1]
        cols, strength, extra = st.feedback(s, q, st.seeds(s, q, K))
        number.append([int((f.kind[cols] == i).sum()) for i in range(3)])
        part = np.array([f.raw_extra(cols[f.kind[cols] == i], strength[f.kind[cols] == i]) for i in range(3)])
        new, gone = x.came(k, s, q)
        of = lambda c: part[:, st.local(q, [c])[0]] / part[:, st.local(q, [c])[0]].sum() if extra[st.local(q, [c])[0]] > 0 else None
        share["new finds"] += [of(c) for c in new if c in w.gold[q]]
        for _ in [c for c in gone if c in w.gold[q]]:
            y = [v for v in map(of, new) if v is not None]
            share["losses"].append(np.mean(y, 0) if y else None)
    out["(c) share of the extra current"] = {n: {"cases in the three seeds": len(v), "without any extra current": sum(y is None for y in v),
                                                 "mean share": dict(zip(KINDS, np.mean([y for y in v if y is not None], 0).tolist())) if any(y is not None for y in v) else None,
                                                 "sum of the shares": dict(zip(KINDS, np.sum([y for y in v if y is not None], 0).tolist())) if any(y is not None for y in v) else None} for n, v in share.items()}
    out[f"(d) features among the {STRONGEST} strongest, mean per question"] = {**dict(zip(KINDS, np.mean(number, 0).tolist())), "questions x seeds with fewer than 10": int((np.sum(number, 1) < STRONGEST).sum())}
    return out


def wrong_seeds(x, k):
    """questions whose seeds hold a right chunk in at least 2 of 3 SNN seeds, against the others"""
    w = x.w
    hold = np.array([[bool(w.gold[q] & set(x.s0[s, q][:x.set[k][q][1]])) for q in w.qs] for s in SEEDS])
    a, b, h2 = w.recall(x.top[k]).mean(0), w.recall(x.s0).mean(0), hold.sum(0) >= 2
    G, number = group(w), {q: i for i, q in enumerate(w.qs)}
    moved = {key: x.came(k, *key) for key in x.keys}
    count = lambda y, i: sum(c in w.gold[q] for (s, q), v in moved.items() if y[number[q]] for c in v[i]) / len(SEEDS)
    return {"share of questions x seeds whose seeds hold a right chunk": float(hold.mean()),
            **{name: {g: {"questions": int((y & z).sum()), "S0": float(b[y & z].mean()), k: float(a[y & z].mean()), **paired(a[y & z], b[y & z]), "new finds": count(y & z, 0), "losses": count(y & z, 1)}
                      for g, z in G.items() if (y & z).any()} for name, y in (("a right chunk among the seeds", h2), ("no right chunk among the seeds", ~h2))}}


def perfect_seeds(x, k):
    """for each missing right chunk of a question with two or more: the other right chunks, in today's merged order, as seeds"""
    w, st, rows = x.w, x.st, []
    for q, c, sd in missing_chunks(w):
        others = w.gold[q] - {c}
        for s in sd if others else ():
            order = x.s0[s, q]
            seeds = sorted(others, key=lambda y: (order.index(y) if y in order else len(order), y))[:3]
            real = x.set[k][q][1]
            extra = st.feedback(s, q, st.local(q, seeds))[2]
            rows.append({"q": q, "chunk": c, "seed": s, "perfect": c in x.rerun(k, s, q, st.local(q, seeds))[1][:DEPTH], "real": c in x.top[k][s, q][:DEPTH],
                         "real 3": c in x.rerun(k, s, q, st.seeds(s, q, 3))[1][:DEPTH] if real != 3 else c in x.top[k][s, q][:DEPTH], "extra": extra[st.local(q, [c])[0]] > 0, "n": len(w.gold[q])})
    per = lambda key: [sum(bool(r[key]) for r in rows if r["seed"] == s) for s in SEEDS]
    worth = lambda key: sum(1 / r["n"] for r in rows if r[key]) / len(SEEDS) / len(w.qs)
    return {"missing right chunks tested, per seed": [sum(r["seed"] == s for r in rows) for s in SEEDS],
            "in the top 20 with perfect seeds, per seed": per("perfect"), "in the top 20 with the real seeds, per seed": per("real"), "in the top 20 with the 3 first chunks as seeds, per seed": per("real 3"),
            "get extra current from perfect seeds, per seed": per("extra"), "gain in recall@20 if nothing were lost": {"perfect seeds": worth("perfect"), "real seeds": worth("real")}}


def drift(x, k):
    """what came into the top 20, compared with what left it and with today's top 20"""
    w, st, X = x.w, x.st, {"came in": [], "left": [], "today's top 20": []}
    for s, q in x.keys:
        f, asked = st.features(s, q), st.one[s, q]["asked"]
        new, gone = x.came(k, s, q)
        for name, L in zip(X, (new, gone, x.s0[s, q][:DEPTH])):
            for c in L:
                on = f.kind[(f.W[st.local(q, [c])[0]] > 0) & asked]
                who = w.ds.chunks[c]["text"].split(":", 1)[0]
                X[name].append([bool(re.search(rf"\b{re.escape(who)}\b", w.text(q), re.I)), *(bool((on == i).any()) for i in range(3)), c in w.gold[q]])
    names = ("its speaker is named in the question", "a name in common", "a topic in common", "a word in common", "is a right chunk")
    return {"share of the top 20 that changed": len(X["came in"]) / DEPTH / len(x.keys), "questions x seeds with any change": sum(bool(x.came(k, *key)[0]) for key in x.keys) / len(x.keys),
            **{n: {"chunks (three seeds)": len(v), **dict(zip(names, np.mean(v, 0).tolist() if v else [None] * 5))} for n, v in X.items()}}


STAGES = ("found", "1 representation: no usable shared feature", "2 activation: no extra current, or the neuron does not fire", "3 ranking: below 20 in the own list", "4 merge: in the own top 20, not in the merged one")
REASONS = ("no shared feature", "the shared feature is too common", "shared, but not among the 10 strongest", "got extra current, but not enough")


def lost(x, k):
    """for every missing right chunk: the first stage that failed, and why -> (counts, rows)"""
    w, st, rows, place = x.w, x.st, [], lambda l, c: l.index(c) + 1 if c in l else None
    todo = {(q, c): (sd, "missing today") for q, c, sd in missing_chunks(w)}
    for q in w.qs:                                                  # and right chunks that only the new system misses
        for c in sorted(w.gold[q]):
            sd = [s for s in SEEDS if c not in x.top[k][s, q][:DEPTH] and c in x.s0[s, q][:DEPTH]]
            if len(sd) >= 2 and (q, c) not in todo:
                todo[q, c] = (sd, "lost")
    for (q, c), (sd, what) in sorted(todo.items()):
        lam, K, option = x.set[k][q]
        for s in sd:
            f, i, seeds, o = st.features(s, q), st.local(q, [c])[0], st.seeds(s, q, K), st.one[s, q]
            cols, strength, extra = st.feedback(s, q, seeds)
            both = (f.W[seeds] > 0).any(0) & (f.W[i] > 0) & ~o["asked"]
            use, O, M = both & f.rare, place(x.own[k][s, q], c), place(x.top[k][s, q], c)
            in_seeds = c in x.s0[s, q][:K]
            new = (o["I"] if k == "IDEA" else o["p"]) + lam * extra
            fires = new[i] > st.theta if k == "IDEA" else new[i] / new.max() > CUT
            stage = STAGES[0] if M and M <= DEPTH else STAGES[1] if not use.any() else STAGES[2] if not extra[i] > 0 or not fires else STAGES[3] if not O or O > DEPTH else STAGES[4]
            why = "found" if stage == STAGES[0] else REASONS[0] if not both.any() else REASONS[1] if not use.any() else REASONS[2] if not extra[i] > 0 else REASONS[3]
            rows.append({"q": q, "question": w.text(q), "chunk": c, "text": w.ds.chunks[c]["text"], "right chunks": len(w.gold[q]), "what": what, "seed": s, "stage": stage, "why": why, "seeds": x.s0[s, q][:K],
                         "a right chunk among the seeds": bool(w.gold[q] & set(x.s0[s, q][:K])), "is a seed": in_seeds, "shared usable features": [list(f.label[j]) for j in np.flatnonzero(use)],
                         "shared features among the 10": [list(f.label[j]) for j in cols if f.W[i, j] > 0], "current": float(o["I"][i]), "extra current": float(extra[i]), "wave starts after place": int((o["t"] <= wave_start(o["t"], seeds)).sum()),
                         "place in S0 (SNN, merged)": [place(st.w.snn(ST)[s, q], c), place(x.s0[s, q], c)], f"place in {k} (own, merged)": [O, M], "BM25, dense": [place(l, c) for l in w.base(ST)[q]]})
    old, out = [r for r in rows if r["what"] == "missing today"], {}
    for g, test in zip(GROUPS, (lambda n: True, lambda n: n == 1, lambda n: n > 1)):
        X = [r for r in old if test(r["right chunks"])]
        out[g] = {"missing today, per seed": [sum(r["seed"] == s for r in X) for s in SEEDS], "first stage that failed, mean of the seeds": {y: sum(r["stage"] == y for r in X) / len(SEEDS) for y in STAGES},
                  "why (all; of them with a right chunk among the seeds), mean of the seeds": {y: [sum(r["why"] == y for r in X) / len(SEEDS), sum(r["why"] == y and r["a right chunk among the seeds"] for r in X) / len(SEEDS)] for y in ("found", *REASONS)}}
    out["right chunks that only the new system misses, in at least 2 seeds"] = len({(r["q"], r["chunk"]) for r in rows if r["what"] == "lost"})
    return out, rows


def helped_harmed(x, k="IDEA"):
    """Every feedback feature taken out alone (no 11th moves up): what changes in the top 20? Effect = recall with it - recall without it."""
    w, st, F = x.w, x.st, {}
    for s, q in x.keys:
        f, K = st.features(s, q), x.set[k][q][1]
        full = set(x.top[k][s, q][:DEPTH])
        for j in st.feedback(s, q, st.seeds(s, q, K))[0].tolist():
            rest = set(x.rerun(k, s, q, without=j)[1][:DEPTH])
            kind, name = f.label[j]
            conv = w.ds.qs[q]["conv"]
            r = F.setdefault((conv, kind, f"seed {s}, topic {name}" if kind == "topics" else name), {"used (questions x seeds)": 0, "chunks with it": int(f.n[j]), "right chunks brought in": 0, "right chunks pushed out": 0,
                                                                                                     "wrong chunks brought in": 0, "effect on recall@20": 0.0, "questions": set(), "at": (s, q, j)})
            r["used (questions x seeds)"] += 1
            r["right chunks brought in"] += len((full - rest) & w.gold[q])
            r["right chunks pushed out"] += len((rest - full) & w.gold[q])
            r["wrong chunks brought in"] += len((full - rest) - w.gold[q])
            r["effect on recall@20"] += (len(full & w.gold[q]) - len(rest & w.gold[q])) / len(w.gold[q]) / len(SEEDS) / len(w.qs)
            if (full ^ rest) & w.gold[q]:
                r["questions"].add(q)
    table = []
    for (conv, kind, name), r in F.items():
        s, q, j = r.pop("at")
        if kind == "topics":                                        # a topic has no name: the chunk nearest to it
            name += f" (nearest chunk: {w.ds.chunks[int(st.of[q].chunk_ids[st.features(s, q).W[:, j].argmax()])]['text'][:80]})"
        table.append({"conversation": conv, "kind": kind, "feature": name, **r, "questions": sorted(r["questions"])})
    table.sort(key=lambda r: (-round(r["effect on recall@20"], 12), -r["right chunks brought in"], r["conversation"], r["kind"], r["feature"]))
    e = lambda r: round(r["effect on recall@20"], 12)
    by = {kind: {"features used": sum(r["kind"] == kind for r in table), **{y: sum(r[y] for r in table if r["kind"] == kind) / len(SEEDS) for y in ("right chunks brought in", "right chunks pushed out", "wrong chunks brought in")},
                 "sum of the effects": sum(r["effect on recall@20"] for r in table if r["kind"] == kind)} for kind in KINDS}
    return {"how": "each feature taken out alone; counts by kind are means of the seeds, counts by feature are sums over the seeds", "by kind": by, "features that helped": sum(e(r) > 0 for r in table), "features that did harm": sum(e(r) < 0 for r in table),
            "helped most": [r for r in table if e(r) > 0][:10], "did most harm": [r for r in table[::-1] if e(r) < 0][:10]}, table


def outside(x, K):
    """seeds (first K merged chunks) that the SNN's own list does not hold: silent ones, and ones that fire after the readout"""
    today, n = x.w.snn(ST), Counter()
    for s, q in x.keys:
        t = [x.st.one[s, q]["t"][i] for i, c in zip(x.st.seeds(s, q, K), x.s0[s, q]) if c not in today[s, q]]
        n["any"] += bool(t)
        n["a silent one"] += any(np.isinf(t))
        n["one that fires after the readout: the second wave changes nothing"] += any(np.isfinite(t))
    return {"of": len(x.keys), **n}


# ------------------------------------------------------------------ last night's chunk links
LINK_ARMS = ("SNN-T", "SNN-F", "MERGED-T")


def link_lists(world=None):
    """{(arm, merge, g): one top 20 per question}, as in extra0.links; pooled memory, SNN seed 1; no right chunk is used"""
    ds, s, t, snn = world or lt.world()
    R, w, M = h.frozen_R(), t["rrf_weights"], len(ds.chunks)
    bm, de = bm25_for(ds, s, t["bm25_k1"], t["bm25_b"]), dense_for(ds, s)
    qs = [q for q in s.q_index if s.split[q] == "tune"]
    link = {"T": lt.turn_links(ds.chunks), "F": [v for _, v in sorted(lt.related(ds, snn, range(M)).items())]}
    order = lambda x: [int(c) for c in np.lexsort((np.arange(M), -x))[:N_EACH] if x[c] > 0]
    top = {}
    for q in qs:
        put = lambda *key, l: top.setdefault(key, []).append(l[:DEPTH])
        text, e = ds.qs[q]["question"], ds.Q[q]
        b, d = [c for c, _ in bm.search(text, N_EACH)], [c for c, _ in de.search(e, N_EACH)]
        x = snn.normalised_current(snn.input_current(snn.encode_query(text, e)))
        x = np.where(x > snn.theta, x, 0.0)
        own = order(x)
        fused = rrf([b, d, own], weights=[w["bm25"], w["dense"], w["snn"]])
        ids, y = [c for c, _ in fused], np.zeros(M)
        for c, v in fused:
            y[c] = v / fused[0][1]
        pos = {c: i for i, c in enumerate(ids)}
        put("S0", "x1", 0, l=ids)
        put("S0", "R", 0, l=h.reserve(ids, own, R))
        for g in lt.GRID:
            for a in LINK_ARMS[:2]:
                n = order(lt.boost(x, own[:lt.SENDERS], link[a[-1]], g))
                put(a, "x1", g, l=h.merge((b, d, n), w))
                put(a, "R", g, l=h.merge((b, d, n), w, ("R", R)))
            z = lt.boost(y, ids[:lt.SENDERS], link["T"], g)
            m = sorted(np.flatnonzero(z > 0).tolist(), key=lambda c: (-z[c], pos.get(c, M + c)))
            put("MERGED-T", "x1", g, l=m)
            put("MERGED-T", "R", g, l=h.reserve(m, own, R))
    return qs, top


def saved_link_lists():
    key = h._sha(*(open(f, "rb").read() for f in ("work/emb.f32", "work/chunks.json", "work/questions.json", "tuning/locomo.json", h.FROZEN_R, __file__, "hybrid_memory/link_test.py", "hybrid_memory/snn_memory.py", "hybrid_memory/bm25.py")))
    f = f"{OUT}/cache/links_{key[:16]}.json"
    if not os.path.exists(f):
        qs, top = link_lists()
        write(f, {"qs": qs, "top": [[*k, v] for k, v in top.items()]}, None)
    x = load(f)
    return x["qs"], {(a, o, g): v for a, o, g, v in x["top"]}


def link_check(w, qs, top):
    """{arm and merge: recall@20 per question}, with g chosen on the other half as last night; stops if the numbers are not last night's"""
    old, gold = load("results/ideas/links_reserved.json"), [w.gold[q] for q in qs]
    rec = {k: np.array([len(g & set(r)) / len(g) for g, r in zip(gold, v)]) for k, v in top.items()}
    cal = set(np.random.default_rng(0).choice(sorted(qs), len(qs) // 2, replace=False).tolist())
    H = [np.array([i for i, q in enumerate(qs) if (q in cal) == half]) for half in (True, False)]
    out, wrong = {("S0", o): rec["S0", o, 0] for o in ("x1", "R")}, []
    for o in ("x1", "R"):
        if abs(rec["S0", o, 0].mean() - old["S0"][o]["recall@20"]) > 1e-12:
            wrong.append(f"S0 {o}")
        for a in LINK_ARMS:
            g = [max(lt.GRID, key=lambda y: (round(rec[a, o, y][i].mean(), 12), -y)) for i in H]
            v = np.zeros(len(qs))
            for i, y in zip(H, g[::-1]):
                v[i] = rec[a, o, y][i]
            r, out[a, o] = old["arms"][f"{a} {o}"], v
            if g != r["g_chosen"] or abs(v.mean() - r["recall@20"]) > 1e-12 or int((v > rec["S0", "x1", 0] + 1e-12).sum()) != r["against S0 x1"]["better"]:
                wrong.append(f"{a} {o}")
    return out, wrong


def links(x):
    """which questions got better or worse by two-step recall (per conversation) and by the chunk links (pooled)"""
    w = x.w
    qs, top = saved_link_lists()
    old, wrong = link_check(w, qs, top)
    if wrong and not TRIAL:
        raise SystemExit(f"STOP: last night's link results are not reproduced: {wrong}")
    s0, out, at = w.recall(x.s0).mean(0), {"rebuilt recall@20 equal to links_reserved.json": not wrong}, [qs.index(q) for q in w.qs]
    for k in SYSTEMS:
        d = w.recall(x.top[k]).mean(0) - s0
        for (a, o), v in old.items():
            if a != "S0":
                e = (v - old["S0", "x1"])[at]
                sign = {n: (f(d), f(e)) for n, f in (("better", lambda y: y > 1e-12), ("worse", lambda y: y < -1e-12))}
                out[f"{k} and {a} {o}"] = {n: {k: int(i.sum()), "links": int(j.sum()), "both": int((i & j).sum()), "same questions": [w.qs[z] for z in np.flatnonzero(i & j)]} for n, (i, j) in sign.items()}
    return out


# ------------------------------------------------------------------ seconds
def seconds(x):
    """seconds per question of the SNN's part (without embedding the question), SNN seed 1: today, and what the second step adds"""
    w, st, t = x.w, x.st, {"today's SNN search": [], "second step, IDEA": [], "second step, PLAIN": []}
    clock = time.perf_counter
    for q in w.qs:
        m, e, text = st.m[1, st.of[q].name], w.ds.Q[q], w.text(q)
        t0 = clock()
        m.retrieve(text, e, top_k=N_EACH)
        t["today's SNN search"].append(clock() - t0)
        for k in SYSTEMS:
            t0 = clock()
            st.features(1, q).asked(text, e)
            x.rerun(k, 1, q)
            t[f"second step, {k}"].append(clock() - t0)
    return {k: {"mean": float(np.mean(v)), "most": float(np.max(v))} for k, v in t.items()}


def extras(version, w=None):
    allowed(version)
    res = load(f"{OUT}/result_{version}.json")
    assert res["rules_sha256"] == sha(PRE)
    h.write_missing = lambda name, pairs: None
    w = w or World()
    x = Chosen(Step4(w, version))
    s0w = h.choose(w, {"S0": w.snn(ST)}, ST)[0]
    for k in SYSTEMS:                                               # the same systems as in `run`
        assert {str(c): [l, h.option_name(o)] for c, (l, o) in x.pick[k].items()} == res[k]["chosen"] and float(w.recall(x.top[k]).mean(0).mean()) == res[k]["recall@20"][k]
    out = {"rules_sha256": sha(PRE), "version": version, "chosen": {k: res[k]["chosen"] for k in SYSTEMS}, "what each kind of feature contributed": {k: kinds_of_features(x, k, s0w) for k in SYSTEMS},
           "wrong seeds": {k: wrong_seeds(x, k) for k in SYSTEMS}, "perfect seeds": {k: perfect_seeds(x, k) for k in SYSTEMS}, "drift": {k: drift(x, k) for k in SYSTEMS}}
    L = {k: lost(x, k) for k in SYSTEMS}
    out["where the missing right chunks are lost"] = {k: v[0] for k, v in L.items()}
    out["features that helped and harmed, IDEA"], table = helped_harmed(x)
    out["questions x seeds with a seed outside today's SNN list"] = {f"K {K}": outside(x, K) for K in KS}
    out["compared with last night's chunk links (questions)"] = links(x)
    write(f"{OUT}/extras_{version}.json", out)
    write(f"{OUT}/missing_chunks_{version}.json", {k: v[1] for k, v in L.items()})
    write(f"{OUT}/features_{version}.json", table)
    write(f"{OUT}/seconds_{version}.json", seconds(x))
    return out


COMMANDS = {f.__name__: f for f in (ceiling, run, extras)}

if __name__ == "__main__":
    require_hashseed()
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS or len(sys.argv) != (2 if sys.argv[1] == "ceiling" else 3):
        raise SystemExit(__doc__)
    T0 = time.time()
    COMMANDS[sys.argv[1]](*sys.argv[2:])
    print(f"[{time.time() - T0:.0f}s]")
