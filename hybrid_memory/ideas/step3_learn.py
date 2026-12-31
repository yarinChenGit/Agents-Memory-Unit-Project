"""
Step 3 of the SNN ideas, the learning part, second try. Frozen rules: docs/ideas/PRE_3.md, sections 4 to 7, as changed by
docs/ideas/PRE_3_TRY2.md. The rewrites and today's lists come from step3_search.py, the teacher's scores from
results/ideas/step3/try2/scores.npz; all results go there too. Nothing is scored here.

    PYTHONHASHSEED=1 python -m hybrid_memory.ideas.step3_learn COMMAND [second_only] [unmarked]

    thresholds       the teacher's thresholds for every test group                    -> learn_thresholds.json
    run CONV SEED    all learning of conversation 0-2 and SNN seed 1-3; shows no recall. 9 commands, at most 3 at a time
    changes          how many lists changed; no rewards must give today's lists       -> learn_changes.json
    evaluate         the tests, only after `changes`; also (a), without marked questions  -> learn_result.json, learn_missing_pairs.csv
    chain            section 7, "Extra"                                               -> learn_chain.json, plus_rewards.csv
second_only: only the second test (PASS, but NO ROOM for new questions). Give it to every command from `run` on.
unmarked: memory check (b). Marked questions are neither tested nor learned from. For run, changes and evaluate (files
with _unmarked), only after `evaluate` said that it is needed; its learn_result_unmarked.json holds the final words.
After FALLBACK in decision.json there is only the main test.

How the rules were read where they leave room (written before any result; see also CLARIFICATIONS.md):
 - One set of thresholds per test group, fitted on the judged sets of all three SNN seeds together, with the grids of
   rr_teacher.py (T_POS) and rr_teacher_final.py (FLOOR, T_NEG).
 - ORACLE's -1 = IDEA's -1 without the right chunks; nothing moves up in their place.
 - The random order is one order of all 383 questions (seed 0); each conversation and group keeps its part of it.
 - PLAIN with nothing learned has the place and the merge that were chosen for PLAIN.
 - New candidate = in the top 20 of a rewrite 1-4, not in the top 20 of the original question.
 - Memory check: (a) and (b) keep the settings chosen on all questions. The rule for a gain that disappears is used for every
   system. If IDEA gains .01 in one of the two tests, (b) is done for both.
"""
from __future__ import annotations

import copy
import csv
import inspect
import os
import sys
import time
from itertools import product

import numpy as np

from .. import assoc_layer, learning, plastic_snn
from ..assoc_layer import FeatureAssociation
from ..bm25 import BM25
from ..hybrid_benchmark import snn_kwargs
from ..learning import fresh_copy
from ..plastic_snn import PlasticSNN
from ..retrievers import snn_for
from ..rr_teacher_final import NEG_CAP, NEG_MAX_GOLD
from . import harness as h
from . import step3_search as search
from .harness import CONVS, DEPTH, N_EACH, SEEDS, World, compare, leave_one_out, option_name, paired, require_hashseed
from .step4 import load, sha, split, write

OUT, ST = "results/ideas/step3/try2", "per_conversation"
PRE, FROZEN = "docs/ideas/PRE_3_TRY2.md", "results/ideas/FROZEN_3_TRY2.json"
ALL, FORMATS, FOLDS = ("original", *search.KINDS), ("A0", "A3"), range(5)
WORDING = {"main": "original", "second": "keywords"}                          # test: the words that are asked
SYSTEMS, NOTHING, START = ("IDEA", "NO-REWRITE", "ORACLE"), "no rewards", "PLAIN, nothing learned"
ETA, SNN_TOP = 0.5, 10
NEURONS = {f"{store}, gain {g:g}": (store, g) for store, gains in (("word links", (.1, .3, 1.)), ("associations", (3., 9., 30.))) for g in gains}
TIMES, PLACES = (1, 3, 10), ("in BM25's place", "in the SNN's place")
GONE = "NOT PASSED: the gain disappears without the questions where a rewrite has words of the answer"
B_NEEDED = "memory check (b) needed"


# ------------------------------------------------------------------ what is fixed before learning
class Data:
    """L, group, rewrites, collected: made by step3_search. emb(q, kind): the vector of a rewrite.
    score: {(number of the wording, number of the format): {(q, chunk): score}}, numbered as in scores.npz.
    marked: questions where a rewrite has a word of the answer; skip: those that are neither learned nor tested"""
    tag, skip = "", frozenset()

    def __init__(self, w, L, group, rewrites, collected, emb, score, marked=frozenset()):
        self.marked = frozenset(marked)
        self.w, self.L, self.group, self.rewrites, self.collected, self.emb, self.score = w, L, group, rewrites, collected, emb, score
        self.conv = dict(zip(w.qs, w.conv.tolist()))
        self.order = np.random.default_rng(0).permutation(w.qs).tolist()

    def has(self, q, kind):
        return kind == "original" or kind in self.rewrites.get(q, {})

    def words(self, q, kind="original"):
        """(text, vector) of a question in one wording"""
        return (self.w.text(q), self.w.ds.Q[q]) if kind == "original" else (self.rewrites[q][kind], self.emb(q, kind))

    def asked(self, test, conv, g):
        return [q for q in self.w.qs if self.conv[q] == conv and self.group[q] == g and self.has(q, WORDING[test])]

    def memory(self, conv, seed):
        """(today's SNN, the chunks' texts) of one conversation"""
        ds = self.w.ds
        s = next(s for s in ds.settings[ST] if self.conv[s.q_index[0]] == conv)
        return snn_for(ds, s, seed=seed, **snn_kwargs(h.tuned()[ST])), {int(c): ds.chunks[c]["text"] for c in s.chunk_ids}


class Asked(World):
    """today's system asked in one wording; questions without this wording, and those in `skip`, are left out"""

    def __init__(self, d, kind, skip=frozenset()):
        self.ds, self.gold, self.L, self.kind = d.w.ds, d.w.gold, d.L, kind
        self.qs = [q for q in d.w.qs if d.has(q, kind) and q not in skip]
        self.conv = np.array([d.conv[q] for q in self.qs])
        self.scores = {f: d.score[ALL.index(kind), i] for i, f in enumerate(FORMATS)}

    def base(self, setting):
        return {q: tuple(self.L[SEEDS[0], q, self.kind][x] for x in ("bm25", "dense")) for q in self.qs}

    def snn(self, setting):
        return {(s, q): self.L[s, q, self.kind]["snn"] for s in SEEDS for q in self.qs}


def load_scores(w):
    """the scores the project already has, and those of Step 3; both must agree"""
    S = {(k, f): dict(w.scores[FORMATS[f]]) if k == 0 else {} for k in range(len(ALL)) for f in (0, 1)}
    z = np.load(f"{OUT}/scores.npz")
    for q, c, k, f, s in zip(*(z[x].tolist() for x in ("q", "c", "kind", "fmt", "s"))):
        if not abs(S[k, f].setdefault((q, c), s) - s) <= 1e-3:
            raise SystemExit(f"STOP: two scores for question {q}, chunk {c}, {ALL[k]}, {FORMATS[f]}")
    return S


def allowed(second_only=False):
    """the tests that the leak check left"""
    f = f"{OUT}/decision.json"
    decision = load(f)["decision"] if os.path.exists(f) else "no decision.json"
    if decision not in ("PASS", "FALLBACK"):
        raise SystemExit(f"STOP: the leak check did not allow this: {decision}")
    if decision == "FALLBACK":
        if second_only:
            raise SystemExit("STOP: after FALLBACK there is no second test")
        return ("main",)
    return ("second",) if second_only else ("main", "second")


def real():
    for f, x in load(FROZEN).items():
        if "/" in f and sha(f) != x:
            raise SystemExit(f"STOP: {f} is not the frozen file")
    w, tests = World(), allowed()
    rewrites, L = search.load_rewrites(w)[0], search.lists(w)
    if "second" not in tests and {k for x in rewrites.values() for k in x} & {"broader", "keywords"}:
        raise SystemExit("STOP: after FALLBACK the kinds broader and keywords may not be used")
    marked = {q for q, _ in search.with_answer_words(w, rewrites)}             # = search.marked(w), which also writes a file: not safe with 3 runs at a time
    return Data(w, L, search.groups(w), rewrites, search.collected(w, L), lambda q, kind: search.embedding(w, q, kind), load_scores(w), marked)


def unmarked(d):
    """the same data for memory check (b)"""
    f = f"{OUT}/learn_result.json"
    if not os.path.exists(f) or not load(f)[B_NEEDED]:
        raise SystemExit("STOP: (b) is only run if `evaluate` found that IDEA gains at least .01 on all questions")
    d = copy.copy(d)
    d.tag, d.skip = "_unmarked", d.marked
    return d


# ------------------------------------------------------------------ the teacher (section 4)
def judged(d, seed, q, rewrites=True):
    """the judged set of one question. s, z: one row for each wording, the original first"""
    today = d.L[seed, q, "original"]
    top = today["snn"][:SNN_TOP]
    ids = list(dict.fromkeys([*(d.collected[seed, q] if rewrites else today["merged"][:DEPTH]), *top]))
    kinds = [0, *(ALL.index(k) for k in search.LEARN_KINDS if d.has(q, k))] if rewrites else [0]
    lack = [(q, c, k) for k in kinds for c in ids if (q, c) not in d.score[k, 0]]
    if lack:
        raise SystemExit(f"STOP: no teacher score for question, chunk, wording {lack[0]} and {len(lack) - 1} more of this question")
    s = np.array([[d.score[k, 0][q, c] for c in ids] for k in kinds])
    return {"ids": ids, "s": s, "z": (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9), "gold": np.isin(ids, list(d.w.gold[q])), "snn": np.isin(ids, top)}


def plus(x, t_pos, floor):
    """+1: the original passes the chunk, or at least two rewrites do"""
    ok = (x["z"] > t_pos) & (x["s"] > floor)
    return ok[0] | (ok[1:].sum(0) >= 2)


def lowest(x, pos):
    """the chunks that may get -1: the 3 lowest of the SNN's top 10 without +1"""
    c = np.flatnonzero(x["snn"] & ~pos)
    return c[np.argsort(x["z"][0][c], kind="stable")][:NEG_CAP]


def teacher(x, t_pos, floor, t_neg):
    """{chunk: +1 or -1}"""
    pos = plus(x, t_pos, floor)
    return {**{x["ids"][j]: 1 for j in np.flatnonzero(pos)}, **{x["ids"][j]: -1 for j in lowest(x, pos) if x["z"][0][j] < t_neg}}


def oracle(x, idea):
    """+1 for the right chunks of the judged set, IDEA's -1 without right chunks"""
    right = [c for c, g in zip(x["ids"], x["gold"]) if g]
    return {**{c: 1 for c in right}, **{c: -1 for c, r in idea.items() if r < 0 and c not in right}}


def above(v, grid):
    return len(v) - np.searchsorted(np.sort(v), grid, "right")


def best_f05(limit, gold, grid):
    """the first value of the grid with the best F0.5 of the +1; a chunk gets +1 while the value is below its limit"""
    f = 1.25 * above(limit[gold], grid) / (0.25 * gold.sum() + above(limit, grid))
    return float(grid[np.argmax(np.round(f, 12))])


def limits(rows):
    """for each chunk the value that the original or two rewrites exceed"""
    return np.maximum(rows[0], np.sort(rows[1:], axis=0)[-2]) if len(rows) > 2 else rows[0]


def fit(items):
    """T_POS, FLOOR and T_NEG in the way of rr_teacher_final.py, on these judged sets only"""
    join = lambda f: np.concatenate([f(x) for x in items])
    grid = lambda v, top, n: np.unique(np.quantile(v, np.linspace(0, top, n)))
    gold = join(lambda x: x["gold"])
    t_pos = best_f05(join(lambda x: limits(x["z"])), gold, grid(join(lambda x: x["z"].ravel()), .999, 300))
    floor = best_f05(join(lambda x: limits(np.where(x["z"] > t_pos, x["s"], -np.inf))), gold, np.r_[-np.inf, grid(join(lambda x: x["s"].ravel()), .999, 400)])
    low = [lowest(x, plus(x, t_pos, floor)) for x in items]
    z, bad = (np.concatenate([v[j] for v, j in zip(y, low)]) for y in ([x["z"][0] for x in items], [x["gold"] for x in items]))
    g = grid(join(lambda x: x["z"][0][x["snn"]]), 1, 400)
    below = lambda v: np.searchsorted(np.sort(v), g, "left")
    ok = below(z[bad]) / np.maximum(below(z), 1) <= NEG_MAX_GOLD
    return t_pos, floor, float(g[ok].max()) if ok.any() else -np.inf


def teach(d):
    """-> judged sets {system: {(seed, q): ...}}, thresholds {system: one for each test group},
    rewards {system: for each test group {(seed, q): {chunk: +1 or -1}}}"""
    J, T, R = {}, {}, {NOTHING: [{} for _ in FOLDS]}
    for name in SYSTEMS[:2]:
        J[name] = {(s, q): judged(d, s, q, name == "IDEA") for s in SEEDS for q in d.w.qs if q not in d.skip}
        T[name] = [fit([x for (_, q), x in J[name].items() if d.group[q] != g]) for g in FOLDS]
        R[name] = [{k: teacher(x, *t) for k, x in J[name].items()} for t in T[name]]
    R["ORACLE"] = [{k: oracle(J["IDEA"][k], r) for k, r in fold.items()} for fold in R["IDEA"]]
    return J, T, R


def thresholds(d, tests):
    J, T, R = teach(d)
    out = {"rules_sha256": sha(PRE)}
    for name in T:
        out[name] = []
        for g, t in enumerate(T[name]):
            some = [(x, R[name][g][k]) for k, x in J[name].items() if d.group[k[1]] != g]
            got = {v: [c in np.array(x["ids"])[x["gold"]] for x, r in some for c, y in r.items() if y == v] for v in (1, -1)}
            out[name].append({"test group": g, **dict(zip(("T_POS", "FLOOR", "T_NEG"), t)), "fitted on (questions x seeds)": len(some), "+1 per question": len(got[1]) / len(some), "+1 right": float(np.mean(got[1])),
                              "right chunks that got +1": sum(got[1]) / int(sum(x["gold"].sum() for x, _ in some)), "-1 per question": len(got[-1]) / len(some), "-1 on right chunks": sum(got[-1]) / max(len(got[-1]), 1)})
            print(name, " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in out[name][-1].items()))
    write(f"{OUT}/learn_thresholds{d.tag}.json", out)
    return out


# ------------------------------------------------------------------ learning (section 5)
def learner(memory, store, gain):
    """today's SNN with an empty store"""
    m = fresh_copy(memory[0])
    m.eta = ETA
    if store == "associations":
        return PlasticSNN(m, FeatureAssociation(m, memory[1], eta=ETA, g_a=gain))
    m.gains["word"] = gain
    return PlasticSNN(m, word_learning=True)


def study(p, d, qs, seed, rewards):
    """ask each question in its original words, then learn from its rewards"""
    for q in qs:
        text, emb = d.words(q)
        p.feedback(text, emb, p.retrieve(text, emb, top_k=N_EACH), rewards.get((seed, q), {}))


def stages(p, d, conv, seed, g, rewards):
    """learns the other four groups, then stops for the main test; learns test group g, then stops for the second test"""
    mine = [q for q in d.order if d.conv[q] == conv]
    for test, held in (("main", False), ("second", True)):
        study(p, d, [q for q in mine if (d.group[q] == g) == held], seed, rewards)
        yield test


def ask(p, d, q, kind):
    return [c for c, _ in p.retrieve(*d.words(q, kind), top_k=N_EACH)]


def piece(d, conv, seed, rewards, tests):
    """{setting: {test: {q: the SNN's list}}} for one conversation and seed"""
    out, memory = {}, d.memory(conv, seed)
    for label, how in NEURONS.items():
        out[label] = {t: {} for t in tests}
        for g in FOLDS:
            p = learner(memory, *how)
            for test in stages(p, d, conv, seed, g, rewards[g]):
                for q in d.asked(test, conv, g) if test in tests else ():
                    out[label][test][q] = " ".join(map(str, ask(p, d, q, WORDING[test])))
                if test == tests[-1]:
                    break
    return out


CODE = h._sha(*(inspect.getsource(x) for x in (assoc_layer, plastic_snn, learning.fresh_copy, learner, study, stages, ask, piece)))


def finished(d, conv, seed, name, rewards, tests, build=None):
    """one saved piece, {setting: {test: {(seed, q): list}}}; without `build` it must exist"""
    def stop():
        raise SystemExit(f"STOP: first `run {conv} {seed}` with the same options")
    mine = [q for q in d.w.qs if d.conv[q] == conv]
    second = [(q, *d.words(q, WORDING["second"])) for q in mine if d.has(q, WORDING["second"])]
    key = {"system": name, "conversation": conv, "seed": seed, "tests": tests, "groups": [d.group[q] for q in mine], "tuned": h.tuned()[ST], "settings": NEURONS, "eta": ETA, "code": CODE,
           "rewards": h._sha(repr([[r.get((seed, q)) for q in mine] for r in rewards])), "asked": h._sha(*(x for q, text, e in second for x in (q, text, np.asarray(e).tobytes())))}
    x = d.w.cached(f"learn2{d.tag}_{name}_conv{conv}_s{seed}".replace(" ", "_"), key, build or stop)
    return {label: {t: {(seed, int(q)): [int(c) for c in l.split()] for q, l in y.items()} for t, y in v.items()} for label, v in x.items()}


def check_nothing(d, x):
    """no rewards: exactly today's lists"""
    for label, y in x.items():
        for test, lists in y.items():
            wrong = [k for k, l in lists.items() if l != d.L[(*k, WORDING[test])]["snn"]]
            if wrong:
                raise SystemExit(f"STOP: without rewards {len(wrong)} lists are not today's ({label}, {test} test, first: {wrong[0]})")


def run(d, tests, conv, seed):
    conv, seed, R = int(conv), int(seed), teach(d)[2]
    for name in (NOTHING, *SYSTEMS):
        t = time.time()
        x = finished(d, conv, seed, name, R[name], tests, lambda: piece(d, conv, seed, R[name], tests))
        if name == NOTHING:
            check_nothing(d, x)
        print(f"conversation {conv}, seed {seed}, {name}: done [{time.time() - t:.0f}s]", flush=True)


def learned(d, R, tests):
    """{system: {setting: {test: {(seed, q): list}}}} from all nine pieces"""
    X = {n: {label: {t: {} for t in tests} for label in NEURONS} for n in (NOTHING, *SYSTEMS)}
    for name, conv, seed in product(X, CONVS, SEEDS):
        for label, y in finished(d, conv, seed, name, R[name], tests).items():
            for t in tests:
                X[name][label][t].update(y[t])
    check_nothing(d, X[NOTHING])
    return X


def state(R, tests):
    """names exactly these rewards and tests"""
    return h._sha(repr((R, tests)))


def merges():
    return "x1", ("R", h.frozen_R())


def changes(d, tests):
    """questions (mean of the seeds) whose SNN list, and whose top 20, are no longer today's; no recall"""
    R = teach(d)[2]
    X, out = learned(d, R, tests), {"rules_sha256": sha(PRE), "state": state(R, tests), "without rewards": "all lists are exactly today's"}
    for test in tests:
        v = Asked(d, WORDING[test], d.skip)
        today, top = v.snn(ST), {o: v.S0(ST) if o == "x1" else v.merged(ST, v.snn(ST), o) for o in merges()}
        out[test] = {"questions": len(v.qs)}
        for name, label in product(SYSTEMS, NEURONS):
            own, n = X[name][label][test], len(SEEDS)
            row = {"SNN list": sum(own[k] != today[k] for k in today) / n}
            for o in merges():
                new = v.merged(ST, own, o)
                row[f"top 20, {option_name(o)}"] = sum(set(new[k][:DEPTH]) != set(top[o][k][:DEPTH]) for k in today) / n
            out[test].setdefault(name, {})[label] = row
            print(f"{test:6s} {name:10s} {label:24s}", "  ".join(f"{k} {x:.1f}" for k, x in row.items()), f"of {len(v.qs)}")
    write(f"{OUT}/learn_changes{d.tag}.json", out)
    return out


# ------------------------------------------------------------------ the systems (section 6)
def plain_lists(d, test, rewards):
    """{times: {(seed, q): the new BM25 list}}: the text of every question with +1 is added to the chunk's entry"""
    t, out = h.tuned()[ST], {n: {} for n in TIMES}
    for s, seed, g in product(d.w.ds.settings[ST], SEEDS, FOLDS):
        more = {}
        for q in s.q_index:
            for c, r in rewards[g].get((seed, q), {}).items():
                if r > 0 and (d.group[q] != g or test == "second"):
                    more[c] = more.get(c, "") + " " + d.w.text(q)
        for n in TIMES:
            bm = BM25(t["bm25_k1"], t["bm25_b"])
            bm.add(s.chunk_ids.tolist(), [d.w.ds.chunks[c]["text"] + more.get(c, "") * n for c in s.chunk_ids.tolist()])
            for q in d.asked(test, d.conv[s.q_index[0]], g):
                out[n][seed, q] = [c for c, _ in bm.search(d.words(q, WORDING[test])[0], N_EACH)]
    return out


def plain_merge(bm25, dense, new, place, option):
    """no neurons; the reserved places go to the new BM25 list"""
    out = h.merge((new, dense, dense) if place == PLACES[0] else (bm25, dense, new), ST)
    return out if option == "x1" else h.reserve(out, new, option[1])


def chosen(d, test, X, R, pick=None):
    """-> (today's system, {system: merged orders with the settings chosen without the own conversation},
    {system: {conversation: setting}}, {system: {setting: recall@20}}). pick: settings that are already chosen"""
    v = Asked(d, WORDING[test], d.skip)
    base, keys = v.base(ST), [(s, q) for s in SEEDS for q in v.qs]
    new = plain_lists(d, test, R["IDEA"])
    of = {"S0w": {(o,): v.merged(ST, v.snn(ST), o) for o in merges()}, **{n: {(label, o): v.merged(ST, X[n][label][test], o) for label in NEURONS for o in merges()} for n in SYSTEMS},
          "PLAIN": {(n, *how): {k: plain_merge(*base[k[1]], new[n][k], *how) for k in keys} for n, *how in product(TIMES, PLACES, merges())},
          START: {how: {k: plain_merge(*base[k[1]], base[k[1]][0], *how) for k in keys} for how in product(PLACES, merges())}}
    top, pick, means = {"S0": v.S0(ST)}, dict(pick or {}), {}
    for name, tops in of.items():
        r = {how: v.recall(t).mean(0) for how, t in tops.items()}
        if name not in pick:
            pick[name] = {c: how[1:] for c, how in pick["PLAIN"].items()} if name == START else leave_one_out(r, v.conv)
        top[name] = {k: tops[pick[name][d.conv[k[1]]]][k] for k in keys}
        means[name] = {how: float(x.mean()) for how, x in r.items()}
    return v, top, pick, means


def show(how):
    return ", ".join(option_name(x) if x in merges() else f"{x} times" if isinstance(x, int) else x for x in how)


# ------------------------------------------------------------------ the two tests (section 7)
def ready(d, tests):
    """rewards and learned lists, if `changes` was shown for exactly these"""
    R, f = teach(d)[2], f"{OUT}/learn_changes{d.tag}.json"
    if not os.path.exists(f) or load(f)["state"] != state(R, tests):
        raise SystemExit("STOP: first `changes` with the same options")
    return R, learned(d, R, tests)


def beats(x):
    """the test of the verdict words"""
    return bool(enough(x["gain"]) and x["ci"][0] > 0 and x["p"] < .05)


def report(d, test, X, top, pick, skip, title, need):
    """every system against S0 and every paired difference, for the questions that are not in `skip`"""
    v = Asked(d, WORDING[test], skip)
    top = {n: {(s, q): t[s, q] for s in SEEDS for q in v.qs} for n, t in top.items()}
    h.write_missing = lambda name, pairs: need.update((q, c, ALL.index(v.kind), FORMATS.index(f)) for q, c, f in pairs)
    o = {"asked": v.kind, "questions": len(v.qs), "left out": {"this wording was dropped": sum(not d.has(q, v.kind) for q in d.w.qs), "marked": sum(d.has(q, v.kind) for q in skip)}}
    for name in pick:
        own = {k: X[name][pick[name][d.conv[k[1]]][0]][test][k] for k in top[name]} if name in SYSTEMS else None
        o[name] = {**compare(v, top[name], ST, own, name, None if name == "S0w" else top["S0w"]), "one and several right chunks, against S0": split(v, top[name], top["S0"])}
        say(f"{test}{title}", f"{name}, recall@20 {o[name]['recall@20'][name]:.4f}", o[name]["vs_S0"])
    rec = {n: v.recall(t).mean(0) for n, t in top.items()}
    D = o["differences"] = {f"{a} - {b}": paired(rec[a], rec[b]) for a, b in (("IDEA", "NO-REWRITE"), ("IDEA", "PLAIN"), ("PLAIN", START), ("ORACLE", "IDEA"))}
    o["the rewrites help learning"], o["the neurons help"] = beats(D["IDEA - NO-REWRITE"]), beats(D["IDEA - PLAIN"])
    for n, x in D.items():
        say(f"{test}{title}", n, x)
    return o


def say(test, what, x):
    print(f"{test:12s} {what:44s} {x['gain']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}] p {x['p']:.4f}")


def enough(gain):
    return round(gain, 12) >= .01


def word(verdict, gain, *without):
    """a gain that is gone without the marked questions is no success"""
    return GONE if enough(gain) and not all(map(enough, without)) else verdict


def evaluate(d, tests):
    if d.tag:
        return evaluate_unmarked(d, tests)
    R, X = ready(d, tests)
    out, need = {"rules_sha256": sha(PRE), "verdict of the step": None, "marked questions": len(d.marked), B_NEEDED: False}, set()
    for test in tests:
        _, top, pick, means = chosen(d, test, X, R)
        o = out[test] = report(d, test, X, top, pick, frozenset(), "", need)
        a = o["(a) marked questions not tested"] = report(d, test, X, top, pick, d.marked, " (a)", need)
        for name in pick:
            o[name].update({"chosen": {c: show(x) for c, x in pick[name].items()}, "recall@20_all_settings": {show(x): r for x, r in means[name].items()}})
            del a[name]["verdict"]
            o[name]["verdict on all questions"] = o[name]["verdict"]
            o[name]["verdict"] = word(o[name]["verdict"], o[name]["vs_S0"]["gain"], a[name]["vs_S0"]["gain"])
        o[B_NEEDED] = enough(o["IDEA"]["vs_S0"]["gain"])
        out[B_NEEDED] |= o[B_NEEDED]
    for test, name in product(tests, (*SYSTEMS, "S0w", "PLAIN", START) if out[B_NEEDED] else ()):
        x = out[test][name]
        x["verdict"] += "; not final before memory check (b)" if enough(x["vs_S0"]["gain"]) and x["verdict"] != GONE else ""
    finish(d, tests, out, need)
    print(f"{B_NEEDED}:", "yes: `run`, `changes` and `evaluate` with `unmarked`" if out[B_NEEDED] else "no")
    return out


def evaluate_unmarked(d, tests):
    """(b), with the settings chosen on all questions, and the final words"""
    full = copy.copy(d)
    full.tag, full.skip = "", frozenset()
    R, X = ready(full, tests)
    old = load(f"{OUT}/learn_result.json")
    if old["state"] != state(R, tests):
        raise SystemExit("STOP: first `evaluate` with the same options, without `unmarked`")
    R2, X2 = ready(d, tests)
    out, need = {"rules_sha256": sha(PRE), "verdict of the step": None}, set()
    for test in tests:
        pick = chosen(full, test, X, R)[2]
        o = out[test] = report(d, test, X2, chosen(d, test, X2, R2, pick)[1], pick, d.skip, " (b)", need)
        for name in pick:
            x, a = old[test][name], old[test]["(a) marked questions not tested"][name]
            gains = [y["vs_S0"]["gain"] for y in (x, a, o[name])]
            o[name].update({"gain: all questions, (a), (b)": gains, "verdict": word(x["verdict on all questions"], *gains)})
    finish(d, tests, out, need)
    return out


def finish(d, tests, out, need):
    out["state"] = state(teach(d)[2], tests)
    out["verdict of the step"] = out["main"]["IDEA"]["verdict"] if "main" in tests else "NO ROOM (new questions); only the second test was done"
    out["missing A0 and A3 scores"] = len(need)
    for test in tests:
        for name in ("S0w", *SYSTEMS, "PLAIN", START):
            print(f"{test:6s} {name:22s} {out[test][name]['verdict']}")
    print("verdict of the step:", out["verdict of the step"], "| missing scores:", len(need))
    write_csv(f"learn_missing_pairs{d.tag}.csv", [("q", "c", "kind", "fmt"), *sorted(need)])       # numbers as in scores.npz
    write(f"{OUT}/learn_result{d.tag}.json", out)


def write_csv(name, rows):
    with open(f"{OUT}/{name}", "w", encoding="utf-8", newline="\n") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


# ------------------------------------------------------------------ extra numbers (section 7)
CHAIN = ("missing for the original question", "found by a rewrite", "+1", "link learned", "right chunk of a test question", "missing there today", "now in its top 20")
LOST = ("now in the top 20", "no link from this question", "link learned, not in the SNN's 50", "in the SNN's 50, below 20", "in the SNN's top 20, lost in the merge")
COLUMNS = ("system", "test_group", "seed", "q", "q_is_in_test_group", "chunk", "right", "new_candidate", "bm25_rank", "dense_rank", "snn_rank")


def place(l, c):
    return l.index(c) + 1 if c in l else None


def learned_input(p, text, emb):
    """the current that only the learned links send to every chunk"""
    act = p.encode(text, emb)
    return p.snn.input_current(act, ("word",)) if p.assoc is None else p.assoc.current(p.assoc.pre(text, act))


def follow(d, test, X, R):
    """IDEA with its chosen settings is learned once more, to look at its links"""
    v, top, pick, _ = chosen(d, test, X, R)
    now, s0, far, rows, sec = top["IDEA"], top["S0"], {}, [], {"today's SNN": [], "IDEA's SNN": []}
    for conv, seed in product(CONVS, SEEDS):
        label, memory = pick["IDEA"][conv][0], d.memory(conv, seed)
        for g in FOLDS:
            p, held = learner(memory, *NEURONS[label]), d.asked(test, conv, g)
            next(t for t in stages(p, d, conv, seed, g, R["IDEA"][g]) if t == test)
            for q in held:
                t0 = time.perf_counter()
                own = ask(p, d, q, v.kind)
                t1 = time.perf_counter()
                ask(memory[0], d, q, v.kind)
                sec["IDEA's SNN"].append(t1 - t0)
                sec["today's SNN"].append(time.perf_counter() - t1)
                if own != X["IDEA"][label][test][seed, q]:
                    raise SystemExit("STOP: learning again gave another list")
                I = learned_input(p, *d.words(q, v.kind))
                for c in sorted(d.w.gold[q] - set(s0[seed, q][:DEPTH])):
                    n = place(own, c)
                    why = LOST[0] if c in now[seed, q][:DEPTH] else LOST[1] if not I[c] > 0 else LOST[2] if n is None else LOST[3] if n > DEPTH else LOST[4]
                    rows.append({"q": q, "chunk": c, "seed": seed, "right chunks": len(d.w.gold[q]), "where": why, "SNN rank today": place(v.snn(ST)[seed, q], c), "SNN rank now": n, "merged rank now": place(now[seed, q], c)})
            for q in [q for q in d.w.qs if d.conv[q] == conv and (d.group[q] == g) == (test == "second")]:
                I = learned_input(p, *d.words(q))
                for c in d.w.gold[q] - set(d.L[seed, q, "original"]["merged"][:DEPTH]):
                    wants = [t for t in held if c in d.w.gold[t] and (test == "main" or t == q)]
                    lacks = [t for t in wants if c not in s0[seed, t][:DEPTH]]
                    steps = [True, c in d.collected[seed, q], R["IDEA"][g][seed, q].get(c) == 1, bool(I[c] > 0), bool(wants), bool(lacks), any(c in now[seed, t][:DEPTH] for t in lacks), False]
                    far[seed, q, c] = max(far.get((seed, q, c), 0), steps.index(False))
    per = lambda test_: [sum(test_(x) for x in rows if x["seed"] == s) for s in SEEDS]
    mean = lambda n: {"per seed": n, "mean": sum(n) / len(SEEDS)}
    return {"the learning chain (in at least one test group)": {name: mean([sum(n > i for (s, _, _), n in far.items() if s == seed) for seed in SEEDS]) for i, name in enumerate(CHAIN)},
            "where the chunks missing today are": {name: {k: mean(per(lambda x: x["where"] == k and ok(x["right chunks"]))) for k in LOST} for name, ok in (("all", lambda n: True), ("one right chunk", lambda n: n == 1), ("several", lambda n: n > 1))},
            "seconds per question": {k: float(np.mean(x)) for k, x in sec.items()}, "chunks missing today": rows}


def plus_rows(d, R):
    """every +1, with the ranks for the original question"""
    out = []
    for name, g in product(SYSTEMS, FOLDS):
        for (s, q), r in R[name][g].items():
            today = d.L[s, q, "original"]
            for c in [c for c, x in r.items() if x > 0]:
                new = c in d.collected[s, q] and c not in today["merged"][:DEPTH]
                out.append((name, g, s, q, int(d.group[q] == g), c, int(c in d.w.gold[q]), int(new), *(place(today[x], c) for x in ("bm25", "dense", "snn"))))
    return out


def wrong_plus(rows):
    """share of wrong +1 among the learning questions (each stands in four test groups)"""
    out = {}
    for name, what in product(SYSTEMS, ("new candidates", "all")):
        some = [dict(zip(COLUMNS, r)) for r in rows if r[0] == name]
        some = [r for r in some if not r["q_is_in_test_group"] and (what == "all" or r["new_candidate"])]
        for title, x in (*((f"seed {s}", [r for r in some if r["seed"] == s]) for s in SEEDS), ("pooled", some)):
            bad = sum(not r["right"] for r in x)
            out.setdefault(name, {}).setdefault(what, {})[title] = {"+1": len(x), "wrong": bad, "share wrong": bad / len(x) if x else None}
    return out


def chain(d, tests):
    R, X = ready(d, tests)
    rows = plus_rows(d, R)
    write_csv("plus_rewards.csv", [COLUMNS, *rows])
    out = {"rules_sha256": sha(PRE), "wrong +1 (73% on new candidates in the earlier exploration test)": wrong_plus(rows), **{test: follow(d, test, X, R) for test in tests}}
    for test in tests:
        for part in list(out[test].values())[:2]:
            for k, x in part.get("all", part).items():
                print(f"{test:6s} {k:44s} {x['mean']:.1f}")
    write(f"{OUT}/learn_chain.json", out)
    return out


COMMANDS = {f.__name__: f for f in (thresholds, run, changes, evaluate, chain)}

if __name__ == "__main__":
    require_hashseed()
    options = {"second_only", "unmarked"} & set(sys.argv[1:])
    args = [a for a in sys.argv[1:] if a not in options]
    if not args or args[0] not in COMMANDS or len(args) != (3 if args[0] == "run" else 1) or ("unmarked" in options and args[0] in ("thresholds", "chain")):
        raise SystemExit(__doc__)
    T0, todo = time.time(), allowed("second_only" in options)
    data = real()
    COMMANDS[args[0]](unmarked(data) if "unmarked" in options else data, todo, *args[1:])
    print(f"[{time.time() - T0:.0f}s]")
