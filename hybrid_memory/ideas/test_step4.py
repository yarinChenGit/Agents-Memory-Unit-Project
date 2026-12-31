"""Tests of Step 4 on invented data, or on the real memories with INVENTED right chunks. No model.
   PYTHONHASHSEED=1 python -m pytest hybrid_memory/ideas/test_step4.py -q          (LINK_CHECK=1: also rebuilds the chunk links with extra0)"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.chdir(Path(__file__).resolve().parents[2])
os.environ.setdefault("PYTHONHASHSEED", "1")

from hybrid_memory.fusion import rrf                                           # noqa: E402
from hybrid_memory.ideas import extra0, harness as h, step4 as s4, two_step as ts   # noqa: E402
from hybrid_memory.snn_memory import FeatureSNNMemory, content_words, entities   # noqa: E402

TALK = ["Ann: Good morning, I went to the River Museum.", "Bob: That is good. Sorry, what's new in 2023?", "Ann: What's a museum? I'm sorry!", "Bob: Thanks Ann, thanks a lot.",
        "Ann: Door Dash came to my door.", "Bob: Hey Mel, Friday then.", "Ann: Hey you, friday is fine, a river runs."]


def small_memory(texts, version="B", dim=8, seed=1, X=None):
    X = np.random.default_rng(0).normal(size=(len(texts), dim)) if X is None else X
    m = FeatureSNNMemory(dim, n_pop=64, pop_k=8, gains={"entity": 0., "concept": 0.}, theta=.3, ent_norm_power=0, seed=seed, n_concepts=ts.n_topics(version, len(texts)))
    m.add(np.arange(len(texts)), texts, X)
    m._compile()
    return ts.Features(m, np.arange(len(texts)), texts, version), X


# ------------------------------------------------------------------ features
def test_cleaned_names():
    small, people = ts.small_words(TALK), ts.speakers(TALK)
    assert people == {"ann", "bob"} and {"good", "sorry", "what's", "museum", "river", "door", "thanks", "friday"} <= small and not {"hey", "dash", "mel", "2023", "ann"} & small
    gone = lambda n: ts.is_dropped(n, small, people)
    assert all(map(gone, ("good", "sorry", "what's", "friday", "river", "museum")))
    assert gone("thanks ann") and gone("river museum")                         # the speaker does not count; every word is written small somewhere
    assert not gone("door dash") and gone("door") and not gone("dash")         # "dash" is never small
    assert not gone("hey mel") and not gone("hey") and not gone("2023") and not gone("friday 2023") and not gone("ann") and not gone("ann bob")
    f, _ = small_memory(TALK)
    names = {n for k, n in f.label if k == "names"}
    assert names == {"ann", "bob", "2023", "i'm", "door dash", "dash", "hey mel", "hey", "mel"}, names
    assert f.names("Did Ann say Good or Sorry at the River Museum, or Door Dash?") == {"ann": 1.0, "door dash": 1.0, "dash": .5}     # questions are cleaned alike
    words = {n for k, n in f.label if k == "words"}
    assert {"good", "sorry", "what's", "door", "museum", "river", "thanks", "friday"} <= words and not words & names   # dropped names are ordinary words
    a, _ = small_memory(TALK, "A")
    assert {n for k, n in a.label if k == "names"} == {n for x in TALK for n in entities(x)} and "words" not in {k for k, _ in a.label}


def test_small_words_come_from_the_chunks_only():
    f, X = small_memory(TALK)
    before = f.clean[0].copy()
    f.asked("does ann like hey mel and dash?", X[0])
    assert f.clean[0] == before and ("names", "hey") in f.col


def test_words_and_weights():
    f, _ = small_memory(TALK)
    W = lambda c, *label: f.W[c, f.col[label]]
    assert W(4, "names", "door dash") == 1 and W(4, "names", "dash") == .5 and W(4, "words", "door") == 1 and W(1, "words", "good") == 1
    for i, x in enumerate(TALK):                                               # a word that is a kept name counts once, as the name
        kept = {n for n in entities(x) if not ts.is_dropped(n, *f.clean)}
        assert {n for (k, n), w in zip(f.label, f.W[i]) if k == "words" and w} == set(content_words(x)) - kept
        assert {n for (k, n), w in zip(f.label, f.W[i]) if k == "names" and w} == kept


def test_topics_are_the_snns_own():
    f, X = small_memory([f"Ann: word{i} again." for i in range(100)])
    assert ts.n_topics("B", 100) == 20 and ts.n_topics("B", 419) == 83 and ts.n_topics("B", 50) == 16 and ts.n_topics("A", 419) is None and (f.kind == 1).sum() == 20
    En = f.m._norm(X)
    S = En @ f.m.concepts.T
    for c in (0, 57, 99):
        top = np.argsort(-S[c])[:3]
        want = np.zeros(20)
        want[top] = np.maximum(S[c][top], 0)
        assert np.allclose(f.W[c, f.kind == 1], want, atol=1e-6)
    assert set(np.flatnonzero(f.asked("?", X[5]))) >= {f.col["topics", int(t)] for t in np.argsort(-S[5])[:3]}


class Toy(ts.Features):
    """features given by hand"""
    def __init__(self, W, kind, n=None, M=None):
        self.W, self.kind = np.array(W, float), np.array(kind)
        self.M, self.n = M or len(W), np.array(n) if n is not None else (self.W > 0).sum(0)
        self.label = [(ts.KINDS[k], i) for i, k in enumerate(kind)]
        self.rare, self.idf = self.n * ts.ONE_IN <= self.M, np.log(1 + (self.M - self.n + .5) / (self.n + .5))


def test_five_percent_and_the_question():
    f = Toy(np.ones((2, 5)), [0] * 5, n=[20, 21, 1, 1, 19], M=400)             # 20 of 400 is exactly 5%
    c, s = f.feedback([0], np.array([0, 0, 1, 0, 0], bool))
    assert c.tolist() == [3, 4, 0] and np.allclose(s, [math.log(1 + (400 - n + .5) / (n + .5)) for n in (1, 19, 20)])
    real = small_memory([f"Ann: tea{'pot' if i < 5 else 'cup'} number{'x' if i < 6 else 'y'} here{i}." for i in range(100)])[0]
    assert real.rare[real.col["words", "teapot"]] and not real.rare[real.col["words", "numberx"]] and not real.rare[real.col["names", "ann"]]


def test_ten_strongest_and_ties():
    n = [3] * 14
    f = Toy(np.ones((2, 14)), [0] * 3 + [1] * 3 + [2] * 8, n=n, M=400)
    assert f.feedback([0], np.zeros(14, bool))[0].tolist() == list(range(10))   # all equal: names, topics, words, each by number
    assert f.feedback([0], np.zeros(14, bool), kinds=("words",))[0].tolist() == list(range(6, 14))
    f.W[0, 13], f.W[0, 0] = 2, .5
    assert f.feedback([0], np.zeros(14, bool))[0].tolist() == [13, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    f = Toy([[1, 0, 0, 0], [0, 1, .5, 0], [0, .5, 0, 1], [1, 1, 1, 1]], [0, 0, 2, 2], n=[2] * 4, M=400)
    c, s = f.feedback([0, 1, 2], np.zeros(4, bool))
    assert c.tolist() == [0, 1, 3, 2] and np.allclose(s / f.idf[0], [1, 1 / 2 + 1 / 6, 1 / 3, 1 / 4])


# ------------------------------------------------------------------ the second wave
def test_by_hand():
    """tau 1, threshold .3. Chunk 0 is the only seed; feature x (strength 2) is in 0, 3 and 4 (weight 1, 1, .5).
    Extra current: 3 -> 1, 4 -> .5. With lambda .6 the inputs are 1, .8, .5, .4 + .6 = 1, .25 + .3 = .55, .2.
    First step: chunk 0 fires at ln(1 / .7) = .3567, 1 at ln(.8 / .5) = .4700, 2 at ln(.5 / .2) = .9163, 3 at ln(.4 / .1) = 1.3863, 4 and 5 never.
    At .3567 the voltages are .3 of the current: .12 for chunk 3, .075 for chunk 4. From there
    3 fires after ln((1 - .12) / (1 - .3)) = .2288, at .5855, and 4 after ln((.55 - .075) / (.55 - .3)) = .6419, at .9985."""
    I, t0 = np.array([1, .8, .5, .4, .25, .2]), math.log(1 / .7)
    t = np.where(I > .3, np.log(I / np.maximum(I - .3, 1e-9)), np.inf)
    f = Toy([[1], [0], [0], [1], [.5], [0]], [0])
    x = f.extra([0], [2.0], [0])
    assert x.tolist() == [0, 0, 0, 1, .5, 0]
    new = ts.second_wave(I, t, [0], .6 * x, .3, 1.0)
    assert np.allclose(new[:5], [.3567, .4700, .9163, .5855, .9985], atol=1e-4) and np.isinf(new[5]) and ts.wave_start(t, [0]) == pytest.approx(t0)
    assert ts.firing_order(t, 50).tolist() == [0, 1, 2, 3] and ts.firing_order(new, 50).tolist() == [0, 1, 3, 2, 4] and ts.firing_order(new, 2).tolist() == [0, 1]
    assert ts.wave_start(t, [4, 5]) == pytest.approx(t0) and ts.wave_start(t, [0, 2, 4]) == pytest.approx(math.log(2.5))      # silent seeds: the first spike
    assert ts.second_wave(I, t, [0, 2], .6 * x, .3, 1.0)[1] == t[1]            # fired before the wave
    assert ts.firing_order(np.array([2., 1, 1, 2]), 50).tolist() == [1, 2, 0, 3]
    # PLAIN on the same numbers: new scores 1, .8, .5, 1, .55, .2 (cut .3 of 1); seed 0 stays first, 3 passes 1
    assert ts.plain_list(I, .6 * x, [0], .3, 50) == [0, 3, 1, 4, 2]


def test_many_at_once_is_the_same():
    r = np.random.default_rng(3)
    I = r.random(200)
    I /= I.max()
    t = np.where(I > .3, .02 * np.log(I / np.maximum(I - .3, 1e-300)), np.inf)
    A = r.random((7, 200)) * (r.random((7, 200)) < .2)
    A[:, [4, 9]] = 0
    whole = ts.second_wave(I, t, [4, 9], A, .3, .02)
    assert all((whole[i] == ts.second_wave(I, t, [4, 9], A[i], .3, .02)).all() for i in range(7))


# ------------------------------------------------------------------ the real memories, no right chunk
@pytest.fixture(scope="module")
def w():
    """the real memories and questions; the right chunks are INVENTED (1 to 3 random chunks of the first 60 merged)"""
    w = h.World()
    rng, s0 = np.random.default_rng(99), w.S0(s4.ST)
    w.gold = {q: set(rng.choice(s0[1, q][:60], rng.integers(1, 4), replace=False).tolist()) for q in w.qs}
    return w


@pytest.fixture(scope="module")
def st(w):
    return s4.Step4(w, "B")


def some(w, n, seed):
    r = np.random.default_rng(seed)
    return [(int(r.integers(1, 4)), int(q), float(r.choice(s4.LAMBDAS)), int(r.choice(s4.KS))) for q in r.choice(w.qs, n, replace=False)]


def test_lambda_zero_is_today(w, st):
    today = w.snn(s4.ST)
    assert all(((f.W[:, f.kind == 1] > 0).sum(1) == 3).all() and (f.kind == 1).sum() == f.M // 5 for f in st.f.values())
    for K in s4.KS:
        L = st.lists("IDEA", 0.0, K)
        assert len(L) == 1149 and L == today
    P = st.lists("PLAIN", 0.0, 3)
    for (s, q), l in P.items():
        assert l == [int(st.of[q].chunk_ids[i]) for i in ts.ranked(st.one[s, q]["p"], .3, 50)]
    for q in w.qs[::40]:
        c = w.ds.X[st.of[q].chunk_ids].astype(float)
        c = c - c.mean(0)
        x = w.ds.Q[q].astype(float) - w.ds.X[st.of[q].chunk_ids].astype(float).mean(0)
        x = np.maximum(c @ x / np.linalg.norm(c, axis=1) / np.linalg.norm(x), 0)
        assert np.allclose(st.one[1, q]["p"], x / x.max(), atol=1e-12)


def test_seeds_and_earlier_neurons_keep_their_places(w, st):
    today, moved = w.snn(s4.ST), 0
    for s, q, lam, K in some(w, 150, 1):
        seeds, o = st.seeds(s, q, K), st.one[s, q]
        assert [int(st.of[q].chunk_ids[i]) for i in seeds] == st.s0[s, q][:K]
        cols, strength, x = st.feedback(s, q, seeds)
        f = st.features(s, q)
        others = np.delete(f.W[:, cols], seeds, 0).any()                       # sometimes no other chunk has any of the 10: no second wave
        assert (x[seeds] == 0).all() and x.max() == (1 if others else 0) and len(cols) <= 10 and not o["asked"][cols].any() and (f.n[cols] <= .05 * f.M).all() and (f.W[seeds][:, cols].max(0) > 0).all()
        new, start = ts.second_wave(o["I"], o["t"], seeds, lam * x, st.theta, st.tau), ts.wave_start(o["t"], seeds)
        early = o["t"] <= start
        assert (new[early] == o["t"][early]).all() and (new[~early] > start).all() and (new <= o["t"]).all() and (new[x == 0] == o["t"][x == 0]).all()
        l, n = st.own_list("IDEA", s, q, seeds, lam * x), int(early.sum())
        assert l[:n] == today[s, q][:n] and all(c not in today[s, q] or l.index(c) == today[s, q].index(c) for c in st.s0[s, q][:K] if o["t"][st.local(q, [c])[0]] <= start and c in l)
        moved += l != today[s, q]
    assert moved > 100


def test_formula_is_the_simulation(w, st):
    dt, checked = 5e-6, 0
    for s, q, lam, K in some(w, 12, 2):
        o, seeds = st.one[s, q], st.seeds(s, q, K)
        add = lam * st.feedback(s, q, seeds)[2]
        t = ts.second_wave(o["I"], o["t"], seeds, add, st.theta, st.tau)
        sim = ts.simulate(o["I"], seeds, add, st.theta, st.tau, dt, .08)
        on = np.isfinite(t) & (t < .06)
        assert np.isfinite(sim[on]).all() and np.abs(sim[on] - t[on]).max() < 1e-4 and not np.isfinite(sim[~np.isfinite(t)]).any()
        a, b = (ts.firing_order(np.where(on, x, np.inf), 50) for x in (t, sim))    # the same order, up to neurons closer than one time step
        assert all(x == y or abs(t[x] - t[y]) < 5 * dt for x, y in zip(a, b))
        checked += (add > 0).any()
    assert checked == 12


def slow_plain(w, q, first3, K, lam, topics, n_chunks):
    """PLAIN once more from the written rules: dictionaries and loops. topics: (topics of every chunk, of the question)"""
    s = next(x for x in w.ds.settings[s4.ST] if q in x.gold)
    ids = s.chunk_ids.tolist()
    text = {c: w.ds.chunks[c]["text"] for c in ids}
    small, people = {y for c in ids for y in ts.TOKEN.findall(text[c]) if "a" <= y[0] <= "z"}, {text[c][:text[c].index(":")].lower() for c in ids}
    small = {y.lower() for y in small}

    def names(x):
        return {n: v for n, v in entities(x).items() if not (n in small if " " not in n else all(p in small or p in people for p in n.split()))}

    def feats(x, top):
        n = names(x)
        return {**{("0name", k): v for k, v in n.items()}, **{("1topic", k): v for k, v in top.items() if v > 0}, **{("2word", k): 1.0 for k in content_words(x) if k not in n}}
    F, number = {c: feats(text[c], topics[0][c]) for c in ids}, {}
    for c in ids:                                                              # numbers: names as today (all entities), words by first appearance
        for e in entities(text[c]):
            number.setdefault(("0name", e), len(number))
        for k in F[c]:
            if k[0] == "2word":
                number.setdefault(k, len(number))
            elif k[0] == "1topic":
                number[k] = k[1]
    df = {}
    for c in ids:
        for k in F[c]:
            df[k] = df.get(k, 0) + 1
    seeds, asked, strength = first3[:K], set(feats(w.text(q), topics[1])), {}
    for c, v in zip(seeds, (1, 1 / 2, 1 / 3)):
        for k, x in F[c].items():
            if k not in asked and df[k] / len(ids) <= .05:
                strength[k] = strength.get(k, 0) + v * x
    strength = {k: v * math.log(1 + (len(ids) - df[k] + .5) / (df[k] + .5)) for k, v in strength.items()}
    ten = sorted(strength, key=lambda k: (-strength[k], k[0], number[k]))[:10]
    extra = {c: 0 if c in seeds else sum(strength[k] * F[c].get(k, 0) for k in ten) for c in ids}
    most = max(extra.values())
    X = w.ds.X[ids].astype(float)
    mean, e = X.mean(0), w.ds.Q[q].astype(float)
    cos = [max(0., float((x - mean) @ (e - mean) / np.linalg.norm(x - mean) / np.linalg.norm(e - mean))) for x in X]
    old = {c: v / max(cos) for c, v in zip(ids, cos)}
    new = {c: old[c] + (lam * extra[c] / most if most else 0) for c in ids}
    listed = lambda sc: [c for c in sorted(ids, key=lambda c: (-sc[c], c)) if sc[c] > .3 * max(sc.values())]
    start, rest = listed(old)[:50], [c for c in listed(new) if c not in seeds]
    for place, c in sorted((start.index(c), c) for c in seeds if c in start):
        rest.insert(place, c)
    return rest[:50], ten, {c: v / most if most else 0 for c, v in extra.items()}


def test_plain_equals_a_slow_version_and_gets_the_same_extra(w, st):
    kinds, two = {"names": "0name", "topics": "1topic", "words": "2word"}, 0
    for s, q, lam, K in some(w, 40, 4):
        ids, m, f = st.of[q].chunk_ids, st.m[s, st.of[q].name], st.features(s, q)
        idx, val = m.concept_code(m._norm(w.ds.X[ids]))
        qi = m.concept_code(m._norm(w.ds.Q[q]))[0][0].tolist()
        topics = {int(c): dict(zip(i, np.float32(v).astype(float).tolist())) for c, i, v in zip(ids, idx.tolist(), val)}, dict.fromkeys(qi, 1.0)
        l, ten, extra = slow_plain(w, q, st.s0[s, q][:3], K, lam, topics, len(ids))
        seeds = st.seeds(s, q, K)
        cols, _, x = st.feedback(s, q, seeds)
        assert [(kinds[f.label[j][0]], f.label[j][1]) for j in cols] == ten and np.allclose(x, [extra[int(c)] for c in ids], atol=1e-12)
        assert st.own_list("PLAIN", s, q, seeds, lam * x) == l
        two += K == 3
    assert two > 5
    seen = {}                                                                   # IDEA and PLAIN are handed the same extra current
    real = st.own_list
    try:
        st.own_list = lambda system, s, q, seeds, add: seen.setdefault((system, s, q), (tuple(seeds), add)) and []
        for system in s4.SYSTEMS:
            st.lists(system, .3, 3, qs=w.qs[::10])
    finally:
        del st.own_list
    assert st.own_list == real
    for s, q in {k[1:] for k in seen}:
        a, b = seen["IDEA", s, q], seen["PLAIN", s, q]
        assert a[0] == b[0] and (a[1] == b[1]).all()


def test_plain_seeds_keep_their_places():
    p, add = np.array([1, .9, .8, .7, .6, .31, .1]), np.array([0, 0, 0, 0, .6, .6, .6])
    assert ts.plain_list(p, add, [1, 3], .3, 50) == [4, 1, 0, 3, 5, 2, 6]       # new: 4 1.2, 0 1, 5 .91, 2 .8, 6 .7
    assert ts.plain_list(p, add * 0, [1, 3], .3, 50) == [0, 1, 2, 3, 4, 5]
    assert ts.plain_list(p, add * 10, [3], .3, 50) == [4, 5, 6, 3]              # cut at .3 x 6.6: too few others, the seed moves up
    assert ts.plain_list(p, add, [6], .3, 50) == [4, 0, 5, 1, 2, 3]             # a seed without a place stays out


def test_ceiling_place_is_the_idea_with_one_feature(w, st):
    """lifts() against own_list + merge, one feature at a time"""
    n = 0
    for s, q, _, _ in some(w, 25, 5):
        f, seeds, o = st.features(s, q), st.seeds(s, q, 3), st.one[s, q]
        chunks = [c for c in st.s0[s, q][20:] if c not in st.s0[s, q][:3]][:6]
        X = s4.lifts(st, s, q, chunks, 2)
        for c in chunks:
            i = st.local(q, [c])[0]
            want = [j for j in range(len(f.label)) if f.W[i, j] > 0 and not o["asked"][j] and any(f.W[y, j] > 0 for y in seeds)]
            assert [j for j, *_ in X[c]] == want
            for j, rare, place in X[c]:
                x = f.W[:, j].copy()
                x[seeds] = 0
                own = st.own_list("IDEA", s, q, seeds, .6 * x / x.max())
                P = [st.merged(q, own, m) for m in ("x1", ("R", 2))]
                assert rare == (f.n[j] <= .05 * f.M) and place == min((l.index(c) + 1 for l in P if c in l), default=None)
                n += 1
    assert n > 50


# ------------------------------------------------------------------ the commands, with invented right chunks
@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(s4, "OUT", str(tmp_path))
    monkeypatch.setattr(s4, "TRIAL", True)
    monkeypatch.setattr(h, "write_missing", h.write_missing)
    return tmp_path


def put(folder, **files):
    for name, x in files.items():
        (folder / f"{name}.json").write_text(json.dumps(x))


def test_refusals(folder, monkeypatch):
    monkeypatch.setattr(s4, "World", lambda: pytest.fail("nothing may be loaded"))
    good = {"rules_sha256": s4.sha(s4.PRE), "ceiling": {"A": .5, "B": .02}}
    for f in (s4.run, s4.extras):
        for p in folder.iterdir():
            p.unlink()
        with pytest.raises(SystemExit, match="VERSION.json is missing"):
            f("B")
        put(folder, VERSION={"version": "B"})
        with pytest.raises(SystemExit, match="no ceiling check"):
            f("B")
        put(folder, ceiling={**good, "ceiling": {"A": .5, "B": .0199}})
        with pytest.raises(SystemExit, match="NO ROOM"):
            f("B")
        put(folder, ceiling={**good, "rules_sha256": "0"})
        with pytest.raises(SystemExit, match="other rules"):
            f("B")
        put(folder, ceiling=good)
        with pytest.raises(SystemExit, match="version B counts, not A"):
            f("A")
    s4.allowed("B")
    monkeypatch.setattr(s4, "load", lambda p, load=s4.load: {s4.PRE: "0"} if p == s4.FROZEN else load(p))
    with pytest.raises(SystemExit, match="not the frozen file"):
        s4.allowed("B")


def test_whole_step_with_invented_right_chunks(w, folder, monkeypatch):
    qs, s0 = w.qs, w.S0(s4.ST)
    fake = [[("S0", "x1", 0), ("S0", "R", 0)], [(a, o, g) for a in s4.LINK_ARMS for o in ("x1", "R") for g in s4.lt.GRID]]
    monkeypatch.setattr(s4, "saved_link_lists", lambda: (qs, {k: [s0[1, q][:20] for q in qs] for part in fake for k in part}))
    put(folder, VERSION={"version": "B"})
    first = {}
    for turn in (1, 2):
        c = s4.ceiling(w)
        r = s4.run("B", w)
        e = s4.extras("B", w)
        files = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file() and p.name != "seconds_B.json"}
        assert all(b"\r" not in x for x in files.values())
        first = first or files
    same = files == first
    assert same and {"ceiling.json", "ceiling_rows.json", "result_B.json", "per_question_B.json", "extras_B.json", "missing_chunks_B.json", "features_B.json"} <= set(files)
    miss = s4.missing_chunks(w)
    # ceiling: from the rows alone
    rows = json.loads(files["ceiling_rows.json"])
    for v in "AB":
        assert abs(sum(x["reached"] / len(y["right chunks of the question"]) for y in rows for x in y[v].values()) / 3 / 383 - c["ceiling"][v]) < 1e-12
    G = c["versions"]["B"]["groups"]
    for rule in ("with the 5% rule", "without the 5% rule"):
        assert abs(sum(G[g][rule]["any feature"]["gain in recall@20"] for g in s4.GROUPS[1:]) - G["all"][rule]["any feature"]["gain in recall@20"]) < 1e-12
    assert len(rows) == len(miss) == G["all"]["missing right chunks"] and c["versions"]["B"]["luck"]["all"]["with the 5% rule"]["random wrong chunks"]["pairs"] == 20 * sum(len(sd) for *_, sd in miss)
    # run: the numbers again from the file with every question
    per = json.loads(files["per_question_B.json"])
    for k in ("S0", "IDEA", "PLAIN"):
        rec = np.mean([[len(set(x["right"]) & set(x[k]["merged top 20"][s])) / len(x["right"]) for x in per.values()] for s in "123"])
        assert abs(rec - (r["IDEA"]["recall@20"]["S0"] if k == "S0" else r[k]["recall@20"][k])) < 1e-12
    assert len(r["IDEA"]["recall@20_all_settings"]) == len(r["PLAIN"]["recall@20_all_settings"]) == 12
    assert [x[:2] for x in r["IDEA"]["recall@20_all_settings"][:5]] == [["lambda 0.1, K 1", "x1"], ["lambda 0.1, K 1", "R2"], ["lambda 0.1, K 3", "x1"], ["lambda 0.1, K 3", "R2"], ["lambda 0.3, K 1", "x1"]]
    # extras
    for k in s4.SYSTEMS:
        x = e["what each kind of feature contributed"][k]
        assert abs(x["with all kinds"]["recall@20"] - r[k]["recall@20"][k]) < 1e-12 and set(x["(a) only this kind"]) == set(ts.KINDS)
        n = x["(c) share of the extra current"]
        assert n["new finds"]["cases in the three seeds"] == round(3 * r[k]["new_finds"]["chunks"]) and n["losses"]["cases in the three seeds"] == round(3 * r[k]["losses"]["chunks"])
        assert all(y["mean share"] is None or abs(sum(y["mean share"].values()) - 1) < 1e-9 for y in n.values())
        where = e["where the missing right chunks are lost"][k]["all"]
        assert abs(sum(where["first stage that failed, mean of the seeds"].values()) - sum(len(sd) for *_, sd in miss) / 3) < 1e-9
        assert abs(sum(a for a, _ in where["why (all; of them with a right chunk among the seeds), mean of the seeds"].values()) - sum(len(sd) for *_, sd in miss) / 3) < 1e-9
        both = e["wrong seeds"][k]
        assert sum(both[y]["all"]["questions"] for y in ("a right chunk among the seeds", "no right chunk among the seeds")) == 383
        d = e["drift"][k]
        assert d["came in"]["chunks (three seeds)"] == d["left"]["chunks (three seeds)"] and d["today's top 20"]["chunks (three seeds)"] == 1149 * 20
    assert e["compared with last night's chunk links (questions)"]["IDEA and SNN-T x1"]["better"]["links"] == 0


def test_an_invented_good_second_step_is_seen(w, st, monkeypatch, folder):
    """the invented right chunk is one that a feature of the first chunk brings in: the ceiling and the run must show it"""
    gold, conv = {}, dict(zip(w.qs, w.conv))
    for q in w.qs:
        s0, seeds = st.s0[1, q], st.seeds(1, q, 1)
        l = st.merged(q, st.own_list("IDEA", 1, q, seeds, .6 * st.feedback(1, q, seeds)[2]), ("R", 2))
        new = [c for c in l[:20] if all(c not in st.s0[s, q][:20] for s in h.SEEDS)]
        gold[q] = {new[0]} if new else {s0[0]}
        if q % 10 == 0:                                                         # some questions with two, so that no group is empty
            gold[q].add(s0[0] if new else s0[1])
    monkeypatch.setattr(w, "gold", gold)
    put(folder, VERSION={"version": "B"})
    c, r = s4.ceiling(w), s4.run("B", w)
    assert r["IDEA"]["vs_S0"]["gain"] > .3 and set(map(tuple, r["IDEA"]["chosen"].values())) == {("lambda 0.6, K 1", "R2")} and c["ceiling"]["B"] > .3
    assert r["IDEA"]["losses"]["chunks"] <= 1 and set(conv.values()) == {0, 1, 2}


@pytest.mark.skipif(os.environ.get("LINK_CHECK") != "1", reason="slow; needs LINK_CHECK=1")
def test_links_equal_extra0(monkeypatch):
    """extra0.links on invented right chunks stops at its own check of last night's numbers; its lists are read from there"""
    world = s4.lt.world()
    ds, s, t, snn = world
    rng = np.random.default_rng(5)
    s.gold = {q: {int(rng.integers(len(ds.chunks)))} for q in s.q_index}
    monkeypatch.setattr(extra0.lt, "world", lambda: world)
    monkeypatch.setattr(extra0, "save_json", lambda *a: None)
    with pytest.raises(AssertionError) as e:
        extra0.links()
    want = next(f.frame.f_locals["top"] for f in e.traceback if f.frame.code.name == "links")
    qs, top = s4.link_lists(world)
    assert set(top) == set(want) and all(top[k] == want[k] for k in top) and len(qs) == 383
