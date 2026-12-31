"""Tests of the harness on invented data, a few seconds:  python -m pytest hybrid_memory/ideas/test_harness.py -q"""
import itertools
import os
from pathlib import Path

import numpy as np
import pytest

os.chdir(Path(__file__).resolve().parents[2])

from hybrid_memory.ideas import harness as h                                   # noqa: E402

W = {"bm25": 1.0, "dense": 1.0, "snn": 1.0}
BM, DE, SNN = list(range(100, 150)), list(range(100, 110)) + list(range(200, 240)), [103] + list(range(300, 349))


def by_hand(lists, weights):
    s = {c: sum(w / (61 + l.index(c)) for l, w in zip(lists, weights) if c in l) for c in dict.fromkeys(sum(lists, []))}
    return sorted(s, key=lambda c: -s[c])


# ------------------------------------------------------------------ merge
def test_merge_weights():
    assert h.merge((BM, DE, SNN), W) == by_hand([BM, DE, SNN], [1, 1, 1])
    assert h.merge((BM, DE, SNN), W, "x2") == by_hand([BM, DE, SNN], [1, 1, 2]) != by_hand([BM, DE, SNN], [1, 1, 1])
    assert h.merge((BM, DE, SNN), "pooled") == by_hand([BM, DE, SNN], [1, 1, .5])
    assert h.merge((BM, DE, SNN), "pooled", "x2") == by_hand([BM, DE, SNN], [1, 1, 1])


def test_merge_unknown_option():
    for o in ("x3", "R", ("R", 0), ("Q", 1)):
        with pytest.raises(ValueError):
            h.merge((BM, DE, SNN), W, o)


def test_reserved_places():
    x1 = h.merge((BM, DE, SNN), W)
    free = [c for c in SNN if c not in x1[:20]]
    for r in (1, 2, 3, 5):
        m = h.merge((BM, DE, SNN), W, ("R", r))
        assert m[:20] == x1[:20 - r] + free[:r]
        assert sorted(m) == sorted(x1) and m[20:] == [c for c in x1 if c not in m[:20]]


def test_reserved_skips_chunks_already_in_the_top():
    merged = list(range(30))
    assert h.reserve(merged, [0, 19, 25, 3, 22, 21], 2)[:20] == list(range(18)) + [25, 22]


def test_reserved_with_too_few_snn_chunks():
    merged = list(range(30))
    assert h.reserve(merged, [4, 27, 5], 3) == list(range(19)) + [27] + [c for c in range(19, 30) if c != 27]
    assert h.reserve(merged, [4, 5], 3) == merged and h.reserve(merged, [], 5) == merged


def test_reserved_needs_the_frozen_file(monkeypatch, tmp_path):
    f = tmp_path / "frozen_R.json"
    monkeypatch.setattr(h, "FROZEN_R", str(f))
    with pytest.raises(RuntimeError):
        h._options(["x1", "R"])
    f.write_text('{"R": 2}')
    assert h._options(["x1", "R"]) == ["x1", ("R", 2)]
    with pytest.raises(ValueError):
        h._options([("R", 3)])


# ---------------------------------------------------------- fair settings
def test_leave_one_out():
    conv = [0, 0, 1, 1, 2, 2]
    s = {"a": np.array([0, 0, 1, 1, 1, 1.]), "b": np.array([1, 1, 0, 0, 1, 1.])}
    assert h.leave_one_out(s, conv) == {0: "a", 1: "b", 2: "a"}             # for 2 they tie: the one listed first
    assert h.leave_one_out({"b": s["b"], "a": s["a"]}, conv)[2] == "b"


def test_ties_ignore_rounding_noise():
    conv, x = [0, 0, 0, 1, 1, 1], np.array([.1, .2, .3] * 2)
    assert set(h.leave_one_out({"first": x, "second": x + 1e-16 * np.arange(6)}, conv).values()) == {"first"}


def test_a_left_out_conversation_cannot_choose():
    conv = np.repeat([0, 1, 2], 4)
    a, b = np.full(12, .5), np.where(conv == 0, 1., .4)                    # b is only good in conversation 0
    assert h.leave_one_out({"a": a, "b": b}, conv)[0] == "a"


# ------------------------------------------------------------- statistics
def test_no_difference():
    r = h.paired(np.ones(50), np.ones(50))
    assert r["gain"] == 0 and r["ci"] == [0, 0] and r["p"] == 1


def test_sign_flip_against_all_flips():
    d = np.array([.5, 1, 1, .25, -.5, 1, .5, .75, 0, 1])
    exact = np.mean([abs(np.dot(s, d)) >= abs(d.sum()) - 1e-12 for s in itertools.product((-1, 1), repeat=10)])
    assert abs(h.flip_p(d) - exact) < .01
    six = np.r_[np.ones(6), np.zeros(94)]
    assert abs(h.flip_p(six) - 2 / 64) < .006
    assert np.allclose(h.flip_p(np.array([d, -d])), h.flip_p(d))


def test_bootstrap_interval():
    x = np.random.default_rng(5).normal(.3, 1, 400)
    r, half = h.paired(x, np.zeros(400)), 1.96 * x.std() / 20
    assert abs(r["gain"] - x.mean()) < 1e-12
    assert abs(r["ci"][0] - (x.mean() - half)) < .01 and abs(r["ci"][1] - (x.mean() + half)) < .01


def test_verdicts():
    v = lambda g, lo, p: {"gain": g, "ci": [lo, 1], "p": p}
    good = v(.02, .001, .01)
    assert h.verdict(good, True, 0, 2) == "PASSED"
    assert h.verdict(good, True).startswith("PASSED so far")
    assert h.verdict(good, False, 0, 2).startswith("NOT PASSED") and h.verdict(good, True, -.02, 2).startswith("NOT PASSED")
    assert h.verdict(v(.01, -.001, .2), True) == h.verdict(v(.01, .001, .06), True) == "PROMISING"
    assert h.verdict(v(.0099, .001, .01), True) == h.verdict(v(-.01, -.1, .01), True) == "NO GAIN SHOWN"
    assert h.verdict(v(-.011, -.1, .01), True) == "HARMFUL"


# ---------------------------------------------- the whole test, invented world
class TinyWorld(h.World):
    """three conversations of four questions, 200 chunks each; the last right chunk is 190 + question"""
    def __init__(self):
        self.qs, self.conv = list(range(12)), np.repeat([0, 1, 2], 4)
        self.gold = {q: {100, 190 + q % 4} for q in self.qs}
        self.lists, self._S0w = {(s, q): [103] + list(range(20, 60)) for s in h.SEEDS for q in self.qs}, {}

    scores = {"A0": {(q, c): -abs(c - 100.) for q in range(12) for c in range(200)}, "A3": {(q, c): -abs(c - 100.) for q in range(12) for c in range(200)}}

    def memory(self, setting, q):
        return set(range(200))

    def base(self, setting, n_each=50):
        return {q: (list(range(100, 150)), list(range(100, 125)) + list(range(60, 85))) for q in self.qs}

    def snn(self, setting, **k):
        return self.lists


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    (tmp_path / "R.json").write_text('{"R": 2}')
    monkeypatch.setattr(h, "FROZEN_R", str(tmp_path / "R.json"))
    monkeypatch.setattr(h, "RES", str(tmp_path))
    return TinyWorld()


def test_evaluate_copy_of_today(tiny):
    r = h.evaluate(tiny, "copy", {"same": tiny.lists})
    assert r["vs_S0"] == {"gain": 0, "ci": [0, 0], "p": 1, "questions_better": 0, "questions_worse": 0}
    assert r["new_finds"]["chunks"] == r["losses"]["chunks"] == 0 and r["verdict"] == "NO GAIN SHOWN"
    assert r["questions_top20_changed"]["content_or_order"] == r["questions_own_list_changed"]["content_or_order"] == 0
    assert set(map(tuple, r["chosen"].values())) == {("same", "x1")}       # reserved places tie: today's merge wins


def test_evaluate_a_perfect_list(tiny):
    r = h.evaluate(tiny, "perfect", {"none": tiny.lists, "good": lambda s, q: [190 + q % 4] + list(range(20, 60))})
    assert set(map(tuple, r["chosen"].values())) == {("good", "R2")}       # at x1 the chunk cannot get in
    assert r["recall@20"] == {"S0": .5, "perfect": 1, "S0w": .5} and r["new_finds"]["chunks"] == 12 and r["losses"]["chunks"] == 0
    assert r["snn_only_finds"]["S0"]["chunks"] == 0 and r["snn_only_finds"]["perfect"]["chunks"] == 12
    assert r["verdict"] == "PASSED so far, not measured: seconds per question"


def test_evaluate_writes_missing_scores(tiny, tmp_path):
    tiny.scores = {"A0": dict(tiny.scores["A0"]), "A3": {k: v for k, v in tiny.scores["A3"].items() if k != (5, 100)}}
    r = h.evaluate(tiny, "copy", {"same": tiny.lists})["final_ranking"]
    assert r["missing_pairs"] == 1 and open(r["file"]).read() == "q,c,format\n5,100,A3\n"


def test_evaluate_refuses_bad_lists(tiny):
    for bad in ([1, 1], [500], list(range(51))):
        with pytest.raises(ValueError):
            h.evaluate(tiny, "bad", {"x": lambda s, q: bad})
    with pytest.raises(ValueError):
        h.evaluate(tiny, "many", {str(i): tiny.lists for i in range(13)})
