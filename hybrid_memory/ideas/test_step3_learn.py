"""Tests of the learning part of Step 3 on invented data. No model, no right chunk of a real question.
   PYTHONHASHSEED=1 python -m pytest hybrid_memory/ideas/test_step3_learn.py -q"""
import copy
import csv
import json
import math
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.chdir(Path(__file__).resolve().parents[2])
os.environ.setdefault("PYTHONHASHSEED", "1")

from hybrid_memory import rr_teacher as old, rr_teacher_final as final           # noqa: E402
from hybrid_memory.bench_data import Dataset, Setting                            # noqa: E402
from hybrid_memory.bm25 import BM25                                              # noqa: E402
from hybrid_memory.ideas import harness as h, step3_learn as s                   # noqa: E402
from hybrid_memory.ideas.harness import SEEDS, World                             # noqa: E402
from hybrid_memory.retrievers import bm25_for, dense_for, snn_for                # noqa: E402
from hybrid_memory.snn_memory import FeatureSNNMemory, content_words             # noqa: E402

BOTH, DIM = ("main", "second"), 24
SMALL = {"per_conversation": {"n_pop": 512, "pop_k": 32, "group_norm": True, "ent_norm_power": 0.0, "gains": {"entity": 0., "concept": 0., "population": 1., "word": 1.},
                              "bm25_k1": .9, "bm25_b": .4, "theta": .3, "rrf_weights": {"bm25": 1., "dense": 1., "snn": 1.}}}


class Toy(World):
    """3 conversations with 40 chunks and 10 questions each"""

    def __init__(self, folder):
        r, chunks, qs, X, Q, settings, self.gold = np.random.default_rng(5), [], [], [], [], [], {}
        for c in range(3):
            ids = list(range(len(chunks), len(chunks) + 40))
            word = lambda n: " ".join(f"w{x}" for x in r.integers(0, 60, n))
            chunks += [{"conv": c, "dia_id": f"D1:{i}", "text": f"Ann: {word(6)}"} for i in ids]
            X += list(r.normal(size=(40, DIM)))
            mine = list(range(len(qs), len(qs) + 10))
            for q in mine:
                right = sorted(r.choice(ids, 1 + q % 2, replace=False).tolist())
                self.gold[q] = set(right)
                qs.append({"conv": c, "question": f"{chunks[right[0]]['text'].split()[1]} {word(3)} only{q}?", "category": 1})
                Q.append(X[right[0]] + 2.5 * r.normal(size=DIM))
            settings.append(Setting(f"toy{c}", np.array(ids), mine, {q: self.gold[q] for q in mine}, {}))
        self.ds = Dataset("toy", "", chunks, qs, np.array(X, np.float32), np.array(Q, np.float32), {"per_conversation": settings}, (1,), 20, 50)
        self.qs, self.conv, self._data = sorted(self.gold), np.array([q["conv"] for q in qs]), str(folder)
        self._base, self._snn = {}, {}


def lists_of(w, ask):
    """ask: {(q, kind): (text, vector)}, as step3_search.lists"""
    L, t = {}, h.tuned()[s.ST]
    for c, x in enumerate(w.ds.settings[s.ST]):
        bm, de = bm25_for(w.ds, x), dense_for(w.ds, x)
        for seed in SEEDS:
            m = snn_for(w.ds, x, seed=seed, **s.snn_kwargs(t))
            for (q, k), (text, e) in ask.items():
                if q in x.gold:
                    b, d, n = ([i for i, _ in y] for y in (bm.search(text, 50), de.search(e, 50), m.retrieve(text, e, top_k=50)))
                    L[seed, q, k] = {"bm25": b, "dense": d, "snn": n, "merged": h.merge((b, d, n), s.ST)}
    return L


def make(folder):
    w, r = Toy(folder), np.random.default_rng(6)
    kept = {q: {k: f"{k} {w.text(q).split()[0]} w{q}" for i, k in enumerate(s.search.KINDS) if (q + i) % 7} for q in w.qs}
    E = {(q, k): (w.ds.Q[q] + r.normal(size=DIM)).astype(np.float32) for q in w.qs for k in kept[q]}
    L = lists_of(w, {**{(q, "original"): (w.text(q), w.ds.Q[q]) for q in w.qs}, **{(q, k): (kept[q][k], e) for (q, k), e in E.items()}})
    collected = {(x, q): list(dict.fromkeys(c for k in s.ALL[:5] if (x, q, k) in L for c in L[x, q, k]["merged"][:20])) for x in SEEDS for q in w.qs}
    score = {(k, f): {(q, c): float(r.normal() + 3.5 * (c in w.gold[q])) for q in w.qs for c in w.memory(s.ST, q)} for k in range(6) for f in (0, 1)}
    return s.Data(w, L, {q: q % 5 for q in w.qs}, kept, collected, lambda q, k: E[q, k], score, {2, 11, 14, 23})


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        folder = tmp_path_factory.mktemp("step3")
        mp.setattr(h, "tuned", lambda: SMALL)
        mp.setattr(h, "CACHE", str(folder / "cache"))
        mp.setattr(s, "OUT", str(folder))
        mp.setattr(h, "write_missing", h.write_missing)                         # `evaluate` replaces it
        yield make(folder)


def lists(piece, label, test):
    return {q: [int(c) for c in l.split()] for q, l in piece[label][test].items()}


# ------------------------------------------------------------------ the teacher
def judged_set(z, score=None, snn=(), gold=()):
    z = np.array(z, float)
    n = z.shape[1]
    return {"ids": list(range(n)), "z": z, "s": np.array(score, float) if score is not None else z + 10, "snn": np.isin(range(n), snn), "gold": np.isin(range(n), gold)}


def test_pass_rule():
    """T_POS 1, FLOOR 0. Chunk 0: the original. 1: the original without the floor, and one rewrite. 2: one rewrite. 3: two rewrites.
    4: rewrite 1 has only z, rewrite 2 only the floor, rewrite 3 both. 5: exactly the threshold. 6: three rewrites"""
    z = [[2, 2, 0, 0, 0, 1, 0], [0, 2, 2, 2, 2, 1, 2], [0, 0, 0, 2, 0, 1, 2], [0, 0, 0, 0, 2, 1, 2]]
    v = [[1, -1, 1, 1, 1, 1, 1], [1, 1, 1, 1, -1, 1, 1], [1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]]
    x = judged_set(z, v)
    assert s.plus(x, 1, 0).tolist() == [True, False, False, True, False, False, True]
    assert s.teacher(x, 1, 0, -9) == {0: 1, 3: 1, 6: 1}
    for rows, want in ((1, [0]), (2, [0]), (3, [0, 3, 6])):                     # rewrites that were dropped
        assert np.flatnonzero(s.plus(judged_set(z[:rows], v[:rows]), 1, 0)).tolist() == want
        assert np.flatnonzero(s.limits(np.where(np.array(z[:rows]) > 1, v[:rows], -np.inf)) > 0).tolist() == want


def test_minus_rule_and_oracle():
    x = judged_set([[-3, -1, -2, -4, 5, -5, .5, -1]], snn=(0, 1, 2, 3, 4, 6, 7), gold=(3, 4, 6))
    assert s.teacher(x, 2, 0, 1) == {4: 1, 3: -1, 0: -1, 2: -1}                 # 5 is lower, but not in the SNN's top 10; at most 3
    assert s.teacher(x, 2, 0, -2) == {4: 1, 3: -1, 0: -1}                       # -2 itself is not below T_NEG, and no other chunk takes its place
    assert s.teacher(x, -3.5, 0, 1) == {**{c: 1 for c in (0, 1, 2, 4, 6, 7)}, 3: -1}      # never a chunk with +1
    assert s.oracle(x, s.teacher(x, 2, 0, 1)) == {3: 1, 4: 1, 6: 1, 0: -1, 2: -1}      # 3 is right: no -1, and chunk 1 does not move up
    two = judged_set([[0, 0, -3], [9, 9, 9]], snn=(0, 1, 2))
    assert s.teacher(two, 2, 0, -1) == {2: -1}                                  # z of the original decides, one rewrite is not enough for +1


class Closed(dict):
    def __getitem__(self, k):
        raise AssertionError("a rewrite was used")
    get = __contains__ = __iter__ = __getitem__


def by_hand(**more):
    w = SimpleNamespace(qs=[7], conv=np.array([0]), gold={7: {4, 9}})
    L = {(1, 7, "original"): {"merged": [1, 2, *range(100, 118), 5], "snn": [3, 1, 4, *range(100, 107), 6]}}
    score = {(k, 0): {(7, c): 0. for c in [1, 2, 3, 4, 8, *range(100, 118)]} for k in range(5)}
    score[0, 0][7, 4], score[2, 0][7, 8] = 22., 46.
    return s.Data(w, L, {7: 0}, **{"rewrites": {7: {"statement": "x", "keywords": "y"}}, "collected": {(1, 7): [1, 2, *range(100, 118), 8]}, "emb": None, "score": score, **more})


def test_judged_set_and_z():
    x = s.judged(by_hand(), 1, 7)
    assert x["ids"] == [1, 2, *range(100, 118), 8, 3, 4] and x["z"].shape == (2, 23)        # 5 and 6 are below the limits; the dropped kinds have no row
    n = 23                                                                      # one value 22, the others 0: mean 22 / n, spread 22 sqrt(n - 1) / n
    assert x["z"][0][-1] == pytest.approx(math.sqrt(n - 1)) and x["z"][0][0] == pytest.approx(-1 / math.sqrt(n - 1))
    assert x["z"][1][20] == pytest.approx(math.sqrt(n - 1)) and x["s"][1][20] == 46
    assert [i for i, y in zip(x["ids"], x["snn"]) if y] == [1, *range(100, 107), 3, 4] and [i for i, y in zip(x["ids"], x["gold"]) if y] == [4]
    d = by_hand()
    del d.score[2, 0][7, 8]
    with pytest.raises(SystemExit, match="no teacher score"):
        s.judged(d, 1, 7)


def test_no_rewrite_never_touches_a_rewrite():
    d = by_hand(rewrites=Closed(), collected=Closed(), score={(0, 0): {(7, c): float(c == 4) for c in [1, 2, 3, 4, *range(100, 118)]}, **{(k, 0): Closed() for k in range(1, 6)}})
    x = s.judged(d, 1, 7, rewrites=False)
    assert x["ids"] == [1, 2, *range(100, 118), 3, 4] and len(x["z"]) == 1 and x["z"][0][-1] == pytest.approx(math.sqrt(21))
    with pytest.raises(AssertionError):
        s.judged(d, 1, 7)


def random_sets(rows, n=60):
    r, out = np.random.default_rng(rows), []
    for _ in range(n):
        gold = r.random(30) < .08
        v = r.normal(size=(rows, 30)) + 2 * gold
        out.append({"ids": list(range(30)), "s": v, "z": (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True), "gold": gold, "snn": r.random(30) < .3})
    return out


def test_thresholds_are_those_of_the_old_teacher():
    """one wording: the loops of rr_teacher.py and rr_teacher_final.py give the same three numbers"""
    X = random_sets(1)
    items = [{"cal": True, "gold": x["gold"], "snn": x["snn"], "raw": {"gte_mb": x["s"][0]}, "z": {"gte_mb": x["z"][0]}} for x in X]
    t_pos = old.calibrate({"a": items}, ("mean", ("gte_mb",)), old.grid({"a": items}, ["gte_mb"], "z"))[0]
    raw, best, floor = np.concatenate([i["raw"]["gte_mb"] for i in items]), -1, None
    for f in [-np.inf, *np.unique(np.quantile(raw, np.linspace(0, .999, 400)))]:
        m = final.measure(items, t_pos, f, -np.inf)["f05"]
        if m > best + 1e-12:
            best, floor = m, f
    zs = np.concatenate([i["z"]["gte_mb"][i["snn"]] for i in items])
    t_neg = max(t for t in np.unique(np.quantile(zs, np.linspace(0, 1, 400))) if final.measure(items, t_pos, floor, t)["minus_on_gold"] <= .015)
    assert s.fit(X) == (t_pos, floor, t_neg) and floor > -np.inf


def test_thresholds_with_rewrites():
    """five wordings: slow search with the pass rule itself"""
    X = random_sets(5, 40)

    def f05(t, f):
        p = [s.plus(x, t, f) for x in X]
        tp = sum((a & x["gold"]).sum() for a, x in zip(p, X))
        return round(1.25 * tp / (.25 * sum(x["gold"].sum() for x in X) + sum(a.sum() for a in p)), 12)
    grid = lambda k, n: np.unique(np.quantile(np.concatenate([x[k].ravel() for x in X]), np.linspace(0, .999, n)))
    t_pos, floor, t_neg = s.fit(X)
    assert t_pos == max(grid("z", 300), key=lambda t: f05(t, -np.inf)) and floor == max([-np.inf, *grid("s", 400)], key=lambda f: f05(t_pos, f))

    def bad(t):
        minus = [x["gold"][c] for x in X for c, r in s.teacher(x, t_pos, floor, t).items() if r < 0]
        return sum(minus) / max(len(minus), 1)
    g = np.unique(np.quantile(np.concatenate([x["z"][0][x["snn"]] for x in X]), np.linspace(0, 1, 400)))
    assert t_neg == max(t for t in g if bad(t) <= .015)


# ------------------------------------------------------------------ learning
class Tape:
    """notes what is asked and learned"""

    def __init__(self):
        self.said = []

    def retrieve(self, text, emb, top_k):
        self.said.append(("ask", text))
        return [(1, .5)]

    def feedback(self, text, emb, fired, rewards):
        assert fired == [(1, .5)]
        self.said.append(("learn", text, rewards))


def test_order_of_learning(toy):
    d, p, seen = toy, Tape(), {}
    rewards = {(1, q): {q: 1} for q in d.w.qs}
    for test in s.stages(p, d, 1, 1, 2, rewards):
        seen[test], p.said = p.said, []
    order = [q for q in np.random.default_rng(0).permutation(d.w.qs).tolist() if d.conv[q] == 1]
    say = lambda some: [x for q in some for x in (("ask", d.w.text(q)), ("learn", d.w.text(q), {q: 1}))]
    assert order != sorted(order) and seen["main"] == say([q for q in order if d.group[q] != 2]) and seen["second"] == say([q for q in order if d.group[q] == 2])
    assert len(seen["main"]) == 16 and len(seen["second"]) == 4


def test_one_word_link_by_hand():
    """Eta .5. Two content words, so each gives 1/2. A right chunk that is silent: .5 x 1/2 x .5; one that fires at t: .5 x 1/2 x exp(-t / tau);
    a silent chunk with -1: nothing."""
    X = np.eye(4)
    m = FeatureSNNMemory(4, n_pop=64, pop_k=8, gains={"entity": 0., "concept": 0.}, theta=.9, n_concepts=2, seed=1)
    m.add(np.arange(4), ["a"] * 4, X)
    p = s.learner((m, {}), "word links", .3)
    fired = p.retrieve("red boat", X[0], top_k=50)
    assert [c for c, _ in fired] == [0] and p.snn.gains["word"] == .3 and m.gains["word"] == 1
    p.feedback("red boat", X[0], fired, {0: 1, 2: 1, 3: -1})
    W = {(w, c): p.snn._plastic.get((i, c), 0) for w, i in p.snn.word_index.items() for c in range(4)}
    t = fired[0][1]
    assert W == {(w, c): pytest.approx(v) for w in ("red", "boat") for c, v in enumerate((.25 * math.exp(-t / m.tau_stdp), 0, .125, 0))} and not m._plastic
    assert s.learned_input(p, "a red one", X[1])[2] > 0 == s.learned_input(p, "a blue one", X[1])[2] and s.learned_input(p, "red", X[1])[3] == 0
    a = s.learner((m, {i: "a" for i in range(4)}), "associations", 9.)
    assert (a.assoc.eta, a.assoc.g_a, a.word_learning, a.assoc.lam_neg, a.assoc.delta_df) == (.5, 9., False, .5, .02)


def test_settings():
    assert list(s.NEURONS.values()) == [("word links", .1), ("word links", .3), ("word links", 1.), ("associations", 3.), ("associations", 9.), ("associations", 30.)]
    assert s.WORDING == {"main": "original", "second": "keywords"} and s.ALL.index("keywords") == 5 and "keywords" not in s.search.LEARN_KINDS


def test_no_rewards_change_nothing(toy):
    x = {l: {t: {(2, q): list(map(int, y.split())) for q, y in z.items()} for t, z in v.items()} for l, v in s.piece(toy, 0, 2, [{}] * 5, BOTH).items()}
    s.check_nothing(toy, x)
    assert all(len(v["main"]) == 10 and 5 < len(v["second"]) < 10 for v in x.values())
    x["word links, gain 1"]["second"][2, 0] = x["word links, gain 1"]["second"][2, 0][::-1]
    with pytest.raises(SystemExit, match="1 lists are not today's"):
        s.check_nothing(toy, x)


def test_no_leak_from_the_test_group(toy):
    """other right chunks and other scores in group 3 change nothing that is used to test group 3"""
    d = copy.copy(toy)
    d.w = copy.copy(toy.w)
    d.w.gold = {q: {min(d.w.memory(s.ST, q))} if d.group[q] == 3 else g for q, g in toy.w.gold.items()}
    (_, T, R), (_, T2, R2) = s.teach(toy), s.teach(d)
    for name in T:
        assert T[name][3] == T2[name][3] and T[name] != T2[name] and R[name][3] == R2[name][3]
    learn = lambda R, g: {k: r for k, r in R["ORACLE"][g].items() if d.group[k[1]] != g}
    assert learn(R, 3) == learn(R2, 3) and R["ORACLE"][3] != R2["ORACLE"][3]
    d.score = {k: {(q, c): v + 5 * (d.group[q] == 3 and c % 3 == 0) for (q, c), v in x.items()} for k, x in toy.score.items()}
    _, T3, R3 = s.teach(d)
    for name in T:
        assert T[name][3] == T3[name][3] and R[name][3] != R3[name][3]
    one = lambda R: {l: s.piece(toy, 1, 1, [R[g] if g == 3 else {} for g in range(5)], BOTH)[l] for l in s.NEURONS}
    a, b = one(R["IDEA"]), one(R3["IDEA"])                                      # what was learned from group 3 itself is seen in the second test only
    held = toy.asked("main", 1, 3)
    for l in s.NEURONS:
        assert all(a[l]["main"][q] == b[l]["main"][q] for q in held)
    assert any(a[l]["main"][q].split() != list(map(str, toy.L[1, q, "original"]["snn"])) for l in s.NEURONS for q in held)
    assert any(a[l]["second"][q] != b[l]["second"][q] for l in s.NEURONS for q in toy.asked("second", 1, 3))


def test_the_test_group_is_learned_for_the_second_test(toy):
    p = s.learner(toy.memory(0, 1), "word links", 1.)
    q = toy.asked("second", 0, 4)[0]
    rewards = {(1, x): {min(toy.w.gold[x]): 1} for x in toy.w.qs}
    known = {}
    for test in s.stages(p, toy, 0, 1, 4, rewards):
        known[test] = set(p.snn.word_index)
    assert f"only{q}" not in known["main"] and f"only{q}" in known["second"]
    assert not {"keywords", "everyday", "broader"} & known["second"]           # only the original words are learned
    x = s.piece(toy, 0, 1, [rewards] * 5, BOTH)["word links, gain 1"]
    assert lists({"a": x}, "a", "second")[q] == s.ask(p, toy, q, "keywords") != toy.L[1, q, "keywords"]["snn"]


# ------------------------------------------------------------------ PLAIN
def test_plain_entry(toy):
    """conversation 0: every question of group 0 gave +1 to chunk 5, question q of group 1 gave +1 to chunk 7; a -1 is never used"""
    d, w = toy, toy.w
    zero, (q, _) = d.asked("main", 0, 0), d.asked("main", 0, 1)
    R = [{(x, y): {5: 1, 6: -1} if y in zero else {7: 1} if y == q else {} for x in SEEDS for y in w.qs}] * 5
    main, second = s.plain_lists(d, "main", R), s.plain_lists(d, "second", R)

    def want(n, text, more):
        """n times the question texts more[chunk] in the chunk's entry"""
        bm, ids = BM25(.9, .4), w.ds.settings[s.ST][0].chunk_ids.tolist()
        bm.add(ids, [" ".join([w.ds.chunks[i]["text"], *(w.text(y) for y in more.get(i, []) for _ in range(n))]) for i in ids])
        return [i for i, _ in bm.search(text, 50)]
    for n in (1, 3, 10):
        assert main[n][1, q] == want(n, w.text(q), {5: zero})                   # q's own +1 is not in yet
        assert all(main[n][2, y] == want(n, w.text(y), {7: [q]}) for y in zero)
        for g in (0, 1):
            assert all(second[n][1, y] == want(n, d.rewrites[y]["keywords"], {5: zero, 7: [q]}) for y in d.asked("second", 0, g))
    assert len(zero) == 2 and set(main[1]) == {(x, y) for x in SEEDS for y in w.qs}


def test_plain_places():
    assert s.plain_merge([1, 2], [3, 1], [4, 3], "in BM25's place", "x1") == [3, 1, 4]           # dense stands twice
    assert s.plain_merge([1, 2], [3, 1], [4, 3], "in the SNN's place", "x1") == [1, 3, 4, 2]
    a = list(range(25))
    for place in s.PLACES:
        assert s.plain_merge(a, a, [100, 0, 101, 102], place, ("R", 2))[:20] == [*range(18), 100, 101]


# ------------------------------------------------------------------ the commands
def out(name):
    with open(f"{s.OUT}/{name}", encoding="utf-8", newline="") as f:
        return json.load(f) if name.endswith("json") else list(csv.DictReader(f))


TWO = {k: s.NEURONS[k] for k in ("word links, gain 1", "associations, gain 9")}


@pytest.fixture
def quick(toy, tmp_path, monkeypatch):
    """two settings instead of six, and an own folder for the results"""
    monkeypatch.setattr(s, "NEURONS", TWO)
    monkeypatch.setattr(s, "OUT", str(tmp_path))
    return toy


def test_all_commands(quick, monkeypatch, capsys):
    d, w = quick, quick.w
    for f in (0, 1):                                                            # A0 and A3 of a few pairs are not there
        for k in (0, 5):
            monkeypatch.setitem(d.score, (k, f), {p: v for p, v in d.score[k, f].items() if p[0] != 3 or (k, f) == (0, 0)})
    s.thresholds(d, BOTH)
    for f in (s.changes, s.evaluate, s.chain):
        with pytest.raises(SystemExit, match="first"):
            f(d, BOTH)
    for conv in range(3):
        for seed in SEEDS:
            s.run(d, BOTH, str(conv), str(seed))
    with pytest.raises(SystemExit, match="first `changes`"):
        s.evaluate(d, BOTH)
    monkeypatch.setattr(s, "piece", lambda *a: pytest.fail("a finished piece was made again"))
    s.run(d, BOTH, "0", "1")
    n = s.changes(d, BOTH)
    assert "recall" not in capsys.readouterr().out and n["main"]["IDEA"]["associations, gain 9"]["SNN list"] > 0
    r = s.evaluate(d, BOTH)
    J, T, R = s.teach(d)
    X = s.learned(d, R, BOTH)

    # the numbers once more, by a second way
    five = [q for q in w.qs if "keywords" in d.rewrites[q]]
    assert r["second"]["questions"] == len(five) < r["main"]["questions"] == 30 and r["second"]["left out"] == {"this wording was dropped": 30 - len(five), "marked": 0}
    for test, qs in (("main", w.qs), ("second", five)):
        kind = s.WORDING[test]
        rec = lambda get: np.mean([[len(w.gold[q] & set(get(x, q)[:20])) / len(w.gold[q]) for q in qs] for x in SEEDS])
        assert r[test]["IDEA"]["recall@20"]["S0"] == pytest.approx(rec(lambda x, q: d.L[x, q, kind]["merged"]))
        for name in s.SYSTEMS:
            def again(x, q):
                store, gain, option = r[test][name]["chosen"][d.conv[q]].split(", ")
                l = d.L[x, q, kind]
                return h.merge((l["bm25"], l["dense"], X[name][f"{store}, {gain}"][test][x, q]), s.ST, "x1" if option == "x1" else ("R", 2))
            assert r[test][name]["recall@20"][name] == pytest.approx(rec(again)) and len(r[test][name]["recall@20_all_settings"]) == 2 * len(TWO)
        assert len(r[test]["PLAIN"]["recall@20_all_settings"]) == 12 and list(r[test]["PLAIN"]["recall@20_all_settings"])[:3] == ["1 times, in BM25's place, x1", "1 times, in BM25's place, R2", "1 times, in the SNN's place, x1"]
        assert {c: x.split(", ", 1)[1] for c, x in r[test]["PLAIN"]["chosen"].items()} == r[test][s.START]["chosen"]
        assert r[test]["differences"]["IDEA - PLAIN"]["gain"] == pytest.approx(r[test]["IDEA"]["recall@20"]["IDEA"] - r[test]["PLAIN"]["recall@20"]["PLAIN"])
        a, rest = r[test]["(a) marked questions not tested"], [q for q in qs if q not in d.marked]      # the same lists, fewer questions
        full = {q: np.mean([len(w.gold[q] & set(again(x, q)[:20])) / len(w.gold[q]) for x in SEEDS]) for q in qs}      # `again`: ORACLE, the last one
        assert a["questions"] == len(rest) == len(qs) - a["left out"]["marked"] < len(qs) and set(a) - set(r[test]) == set() and "verdict" not in a["IDEA"]
        assert a["ORACLE"]["recall@20"]["ORACLE"] == pytest.approx(np.mean([full[q] for q in rest])) and len(a["differences"]) == 4
    assert r["verdict of the step"] == r["main"]["IDEA"]["verdict"]
    lack = out("learn_missing_pairs.csv")
    assert {(int(x["q"]), x["kind"], x["fmt"]) for x in lack} == {(3, "0", "1"), *((3, "5", f) for f in "01" if 3 in five)} and len(lack) == r["missing A0 and A3 scores"]

    # the own conversation has no say in its settings
    e = copy.copy(d)
    e.w = copy.copy(w)
    e.w.gold = {q: {min(w.memory(s.ST, q))} if d.conv[q] == 0 else g for q, g in w.gold.items()}
    a, b = s.chosen(d, "main", X, R)[2], s.chosen(e, "main", X, R)[2]
    assert all(a[name][0] == b[name][0] for name in a)

    # extra numbers
    x = s.chain(d, BOTH)
    rows = out("plus_rewards.csv")
    assert len(rows) == sum(v > 0 for name in s.SYSTEMS for fold in R[name] for y in fold.values() for v in y.values())
    for y in rows:
        q, c, seed = int(y["q"]), int(y["chunk"]), int(y["seed"])
        l = d.L[seed, q, "original"]
        assert y["right"] == str(int(c in w.gold[q])) and y["q_is_in_test_group"] == str(int(q % 5 == int(y["test_group"])))
        assert y["bm25_rank"] == (str(l["bm25"].index(c) + 1) if c in l["bm25"] else "") and y["new_candidate"] == str(int(c in d.collected[seed, q] and c not in l["merged"][:20]))
    assert not any(y["system"] == "NO-REWRITE" and y["new_candidate"] == "1" for y in rows) and all(y["right"] == "1" for y in rows if y["system"] == "ORACLE")
    wrong = x["wrong +1 (73% on new candidates in the earlier exploration test)"]["IDEA"]
    some = Counter(y["right"] for y in rows if y["system"] == "IDEA" and y["new_candidate"] == "1" and y["q_is_in_test_group"] == "0")
    assert (wrong["new candidates"]["pooled"]["+1"], wrong["new candidates"]["pooled"]["wrong"]) == (sum(some.values()), some["0"]) and wrong["all"]["pooled"]["+1"] == sum(wrong["all"][f"seed {i}"]["+1"] for i in SEEDS)
    for test, qs in (("main", w.qs), ("second", five)):
        steps = [v["per seed"] for v in x[test]["the learning chain (in at least one test group)"].values()]
        gone = lambda kind, some: [sum(len(w.gold[q] - set(d.L[seed, q, kind]["merged"][:20])) for q in some) for seed in SEEDS]
        assert steps[0] == gone("original", w.qs) and all((np.diff([a[i] for a in steps]) <= 0).all() for i in range(3)) and max(steps[3]) > 0
        assert [sum(v["per seed"][i] for v in x[test]["where the chunks missing today are"]["all"].values()) for i in range(3)] == gone(s.WORDING[test], qs)


def everything(d, tests):
    for conv in range(3):
        for seed in SEEDS:
            s.run(d, tests, conv, seed)
    s.changes(d, tests)
    return s.evaluate(d, tests)


def test_only_the_second_test(quick):
    """NO ROOM for new questions: no number of the main test"""
    r = everything(quick, ("second",))
    assert "main" not in r and r["verdict of the step"].startswith("NO ROOM") and "main" not in out("learn_changes.json")
    x = s.finished(quick, 0, 1, "IDEA", s.teach(quick)[2]["IDEA"], ("second",))
    assert all(set(v) == {"second"} for v in x.values()) and "main" not in s.chain(quick, ("second",))


def test_fallback(quick):
    """only three kinds of rewrites and only the main test; broader and keywords are not touched"""
    d = copy.copy(quick)
    d.rewrites = {q: {k: x for k, x in y.items() if k in s.search.KINDS[:3]} for q, y in quick.rewrites.items()}
    d.L = {k: x for k, x in quick.L.items() if k[2] not in s.search.KINDS[3:]}
    d.collected = {(x, q): list(dict.fromkeys(c for k in s.ALL[:4] if (x, q, k) in d.L for c in d.L[x, q, k]["merged"][:20])) for x in SEEDS for q in d.w.qs}
    d.score, d.emb = {k: Closed() if k[0] > 3 else x for k, x in quick.score.items()}, None
    r = everything(d, ("main",))
    assert "second" not in r and r["main"]["questions"] == 30 and r["verdict of the step"] == r["main"]["IDEA"]["verdict"] and "second" not in s.chain(d, ("main",))


# ------------------------------------------------------------------ memory check
def test_word():
    for gains, want in (((.02, .01, .01), "PASSED"), ((.02, .0099, .03), s.GONE), ((.02, .03, .009), s.GONE), ((.0099, -.5, -.5), "PASSED"), ((.01, .02), "PASSED"), ((.01, .0), s.GONE)):
        assert s.word("PASSED", *gains) == want


def test_marked_questions_are_not_used(quick):
    d, w, before = quick, quick.w, None
    with pytest.raises(SystemExit, match="only run if"):
        s.unmarked(d)
    r = everything(d, BOTH)
    assert r["second"][s.B_NEEDED] and r[s.B_NEEDED] and not r["main"][s.B_NEEDED]
    assert r["second"]["IDEA"]["verdict"].endswith("; not final before memory check (b)") and "not final" not in r["second"]["S0w"]["verdict"]
    before = open(f"{s.OUT}/learn_result.json", "rb").read()
    u = s.unmarked(d)
    assert (u.tag, u.skip, d.tag, d.skip) == ("_unmarked", d.marked, "", frozenset())
    J, T, R = s.teach(u)
    assert all(q not in d.marked for fold in R["IDEA"] + R["ORACLE"] + R["NO-REWRITE"] for _, q in fold) and len(R["IDEA"][0]) == 3 * 26
    assert T["IDEA"][2] == s.fit([s.judged(d, x, q) for x in SEEDS for q in w.qs if q not in d.marked and d.group[q] != 2]) != s.teach(d)[1]["IDEA"][2]

    e = everything(u, BOTH)
    assert open(f"{s.OUT}/learn_result.json", "rb").read() == before
    less = copy.copy(d)                                                         # the marked questions never existed
    less.order = [q for q in d.order if q not in d.marked]
    a, b = (s.piece(x, 0, 2, R["IDEA"], BOTH) for x in (less, u))
    assert a == b and a != s.piece(d, 0, 2, s.teach(d)[2]["IDEA"], BOTH)
    X, pick = s.learned(u, R, BOTH), {t: s.chosen(d, t, s.learned(d, s.teach(d)[2], BOTH), s.teach(d)[2])[2] for t in BOTH}
    for test in BOTH:
        qs = [q for q in w.qs if q not in d.marked and d.has(q, s.WORDING[test])]
        assert e[test]["questions"] == len(qs)
        rec = []
        for q in qs:                                                            # settings chosen on all questions
            label, option = pick[test]["IDEA"][d.conv[q]]
            for x in SEEDS:
                l = d.L[x, q, s.WORDING[test]]
                rec.append(len(w.gold[q] & set(h.merge((l["bm25"], l["dense"], X["IDEA"][label][test][x, q]), s.ST, option)[:20])) / len(w.gold[q]))
        y = e[test]["IDEA"]
        assert y["recall@20"]["IDEA"] == pytest.approx(np.mean(rec))
        gains = y["gain: all questions, (a), (b)"]
        assert gains == [z["vs_S0"]["gain"] for z in (r[test]["IDEA"], r[test]["(a) marked questions not tested"]["IDEA"], y)]
        assert y["verdict"] == s.word(r[test]["IDEA"]["verdict on all questions"], *gains) and "not final" not in y["verdict"]
    assert e["verdict of the step"] == e["main"]["IDEA"]["verdict"]


# ------------------------------------------------------------------ what may be run
def test_decision_and_files(quick, monkeypatch):
    def decide(x):
        s.write(f"{s.OUT}/decision.json", {"decision": x})
    with pytest.raises(SystemExit, match="no decision"):
        s.allowed()
    decide("NOT TESTABLE")
    with pytest.raises(SystemExit, match="NOT TESTABLE"):
        s.allowed(True)
    decide("PASS")
    assert s.allowed() == BOTH and s.allowed(True) == ("second",)

    d, w = quick, copy.copy(quick.w)
    w.scores = {"A0": dict(list(d.score[0, 0].items())[:50]), "A3": {}}
    np.savez(f"{s.OUT}/scores.npz", **dict(zip(("q", "c", "kind", "fmt", "s"), map(np.array, zip(*((q, c, k, f, v) for (k, f), x in d.score.items() for (q, c), v in x.items()))))))
    stand = {"load_rewrites": lambda w: (d.rewrites, {}), "lists": lambda w: d.L, "groups": lambda w: d.group, "collected": lambda w, L: d.collected, "embedding": lambda w, q, k: d.emb(q, k), "with_answer_words": lambda w, rw: [(q, "statement") for q in d.marked for _ in range(2)]}
    for name, f in stand.items():
        monkeypatch.setattr(s.search, name, f)
    monkeypatch.setattr(s, "World", lambda: w)
    x = s.real()
    assert x.score == d.score and x.marked == d.marked and x.words(0, "statement")[0] == d.rewrites[0]["statement"] and repr(s.teach(x)) == repr(s.teach(d))
    decide("FALLBACK")
    assert s.allowed() == ("main",)
    with pytest.raises(SystemExit, match="no second test"):
        s.allowed(True)
    with pytest.raises(SystemExit, match="broader and keywords"):
        s.real()
    decide("PASS")
    monkeypatch.setattr(s, "sha", lambda f: "another")
    with pytest.raises(SystemExit, match="not the frozen file"):
        s.real()


# ------------------------------------------------------------------ real memory, no rewards, nothing measured
def test_real_memory_without_rewards():
    w = World()
    base, snn = w.base(s.ST), w.snn(s.ST)
    L = {(1, q, k): {"bm25": base[q][0], "dense": base[q][1], "snn": snn[1, q]} for q in w.qs for k in s.WORDING.values()}
    d = s.Data(w, L, {q: q % 5 for q in w.qs}, {q: {"keywords": w.text(q)} for q in w.qs}, None, lambda q, k: w.ds.Q[q], None)     # wording 5 = the question itself
    x = s.piece(d, 1, 1, [{}] * 5, BOTH)
    assert len(x) == 6 and len(x["word links, gain 1"]["main"]) == 81
    s.check_nothing(d, {l: {t: {(1, q): list(map(int, y.split())) for q, y in z.items()} for t, z in v.items()} for l, v in x.items()})
