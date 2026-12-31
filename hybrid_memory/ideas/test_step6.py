"""Tests of Step 6 on invented data. No model, no real question, no right chunk.
   PYTHONHASHSEED=1 python -m pytest hybrid_memory/ideas/test_step6.py -q"""
import json
import os
from math import comb
from pathlib import Path

import numpy as np
import pytest

os.chdir(Path(__file__).resolve().parents[2])
os.environ.setdefault("PYTHONHASHSEED", "1")

from hybrid_memory.ideas import order as o, step6 as s6                         # noqa: E402
from hybrid_memory.snn_memory import FeatureSNNMemory                          # noqa: E402


# ------------------------------------------------------------------ word rule
@pytest.mark.parametrize("question, kind, cue", [
    ("Why did Ann move?", "Why", "why"), ("WHY did Ann move?", "Why", "why"),
    ("Did Ann move because of work?", "Why", "because"),
    ("What was the reason for Ann's move?", "Why", "reason"), ("What reasons did Ann give?", "Why", "reasons"),
    ("What made Ann move?", "Why", "what made"), ("What led to Ann's move?", "Why", "what led to"),
    ("What does motivate Ann?", "Why", "motivate"), ("What motivates Ann?", "Why", "motivates"), ("Who motivated Ann?", "Why", "motivated"),
    ("What can inspire Ann?", "Why", "inspire"), ("Who inspires Ann?", "Why", "inspires"), ("Who inspired Ann?", "Why", "inspired"),
    ("Where did Ann live before Rome?", "Before", "before"), ("What did Ann do prior to the trip?", "Before", "prior to"),
    ("Who stayed until noon?", "Before", "until"), ("What did Ann say earlier?", "Before", "earlier"),
    ("What did Ann use to play, or what she used to play?", "Before", "used to"),
    ("What did Ann do after the race?", "After", "after"), ("What did Ann do then?", "After", "then"), ("What is Ann's next plan?", "After", "next"),
    ("How often has Ann run since May?", "After", "since"), ("What did Ann do the following day?", "After", "following"), ("What came later?", "After", "later"),
    ("What was the result of the race?", "After", "result"), ("What were the results?", "After", "results"), ("What resulted from it?", "After", "resulted"),
    ("Where will Ann end up?", "After", "end up"), ("Where does Ann ends up?", "After", "ends up"), ("Where did it, she says, ended up?", "After", "ended up"),
])
def test_every_cue_and_ending(question, kind, cue):
    k, c, found = o.kind_of(question)
    assert (k, c) == (kind, cue) and found == [(cue, kind)]


def test_the_table_is_complete():
    assert o.KINDS == ("Why", "Before", "After", "None") and [len(o.CUES[k]) for k in ("Why", "Before", "After")] == [12, 5, 12]
    assert o.EXPECTED == {"Why": "earlier", "Before": "earlier", "After": "later"}
    for kind, all_cues in o.CUES.items():
        for cue in all_cues:
            assert o.kind_of(f"Did Ann {cue}?") == (kind, cue, [(cue, kind)]), cue


@pytest.mark.parametrize("question", [
    "What happened thereafter?", "Did Ann ascend up the hill?", "Did the bend up the road scare Ann?", "What did Ann do in the afternoon?", "Did Ann go beforehand?",
    "Is Ann's reasoning good?", "Was it unreasonable?", "What is Ann's motivation?", "Is it motivating or inspiring?", "What inspiration did Ann find?", "Will Ann be ending up in Rome?",
    "Did Ann go to an after-school club?", "What was made by Ann?", "What, made of wood, does Ann own?", "What led Ann to Rome?", "What did Ann use to cook?", "Is she prior or to blame?",
    "Did it end in an upset?", "Whys and wherefores?", "What did the authentic nextdoor lattes cost?", "What does Ann like?", ""])
def test_no_cue(question):
    assert o.kind_of(question) == ("None", None, [])


def test_two_cues():
    assert o.kind_of("What did Ann do after the race and before lunch?") == ("After", "after", [("after", "After"), ("before", "Before")])
    assert o.kind_of("What did Ann do before lunch and after the race?")[:2] == ("Before", "before")
    assert o.kind_of("After the race, why did Ann cry?") == ("Why", "why", [("after", "After"), ("why", "Why")])      # Why first
    assert o.kind_of("Before Rome, what inspired Ann, and why?")[:2] == ("Why", "inspired")                            # the first Why cue
    assert o.kind_of("What did Ann used to do until May, since then?") == ("Before", "used to", [("used to", "Before"), ("until", "Before"), ("since", "After"), ("then", "After")])


def test_when_is_stronger():
    for q in ("When did Ann run after the race?", "when did Ann say why?", "'When' did Ann stay until noon, and then?"):
        kind, cue, found = o.kind_of(q)
        assert (kind, cue) == ("None", None) and found and o.begins_with_when(q)
    assert o.kind_of("Whenever Ann ran, what came next?")[0] == "After" and o.kind_of("Since when does Ann run?")[0] == "After"
    assert o.kind_of("What did Ann do when she came home?") == ("None", None, []) and not o.begins_with_when("What about when?") and not o.begins_with_when("")


def test_quotes_and_signs():
    assert o.kind_of("What is meant by 'after'?")[:2] == ("After", "after") and o.kind_of("And then? (why)")[:2] == ("Why", "why")
    assert o.kind_of("Did Ann ended\n up there?")[1] == "ended up"


# ------------------------------------------------------------------ links
def test_links_within_a_session():
    L = o.Links([1] * 8 + [2] * 3, [set()] * 11, [set()] * 11)
    assert list(L.to(0, "later")) == [1, 2, 3, 4, 5] and list(L.to(5, "later")) == [6, 7] and L.to(7, "later") == {} and list(L.to(8, "later")) == [9, 10]
    assert sorted(L.to(7, "earlier")) == [2, 3, 4, 5, 6] and L.to(8, "earlier") == {} and sorted(L.to(10, "earlier")) == [8, 9]
    assert {t for a in range(11) for t in L.to(a, "later").values()} == {o.WITHIN}


def test_next_mention_between_sessions():
    #           0       1       2       3       4         5       6       7
    sessions = [1,      1,      1,      2,      2,        3,      3,      4]
    names =    [{"ann"}, {"bob"}, {"eve"}, {"ann"}, {"ann", "bob"}, {"ann"}, {"bob"}, {"bob", "ann"}]
    topics =   [{1, 2}, {5, 6}, {1, 2}, {3, 4}, {2, 9},     {4, 1}, {6, 1}, {6, 3}]
    L = o.Links(sessions, names, topics)
    far = lambda a: {b for b, t in L.to(a, "later").items() if t == o.BETWEEN}
    assert far(0) == {4}                                                       # 3 shares only the name, 4 shares ann and topic 2; only the first counts, not 5 too
    assert far(1) == {6}                                                       # 4 shares bob but no topic
    assert far(2) == set()                                                     # 0's topics, but the name comes nowhere again
    assert far(3) == {5} and far(4) == set()                                   # 4: nobody later has topic 2 or 9
    assert far(5) == set() and far(6) == {7} and far(7) == set()
    assert {a for a, t in L.to(4, "earlier").items() if t == o.BETWEEN} == {0} and {a for a, t in L.to(5, "earlier").items() if t == o.BETWEEN} == {3}
    same = o.Links([1, 1, 1, 1, 1, 1, 1], [{"ann"}] * 7, [{1}] * 7)            # never inside a session, also when it is more than 5 turns away
    assert 6 not in same.to(0, "later")
    many = o.Links([1, 1, 2, 2, 5], [{"ann"}, {"ann"}, {"x"}, {"y"}, {"ann"}], [{1}] * 5)
    assert many.to(4, "earlier") == {0: o.BETWEEN, 1: o.BETWEEN}               # a session may be skipped; several chunks may point to one


def test_backward_is_forward_reversed():
    r = np.random.default_rng(0)
    n = 120
    sessions = sorted(r.integers(1, 9, n).tolist())
    pick = lambda k, m: [set(r.choice(m, k, replace=False).tolist()) for _ in range(n)]
    names, topics = pick(2, 12), pick(3, 16)
    L = o.Links(sessions, names, topics)
    f = {(a, b, t) for a in range(n) for b, t in L.to(a, "later").items()}
    assert f == {(a, b, t) for b in range(n) for a, t in L.to(b, "earlier").items()}
    want = {(a, b, o.WITHIN) for a in range(n) for b in range(n) if 0 < b - a <= 5 and sessions[a] == sessions[b]}
    for a in range(n):                                                         # slow and plain
        for b in range(n):
            if sessions[b] > sessions[a] and names[a] & names[b] and topics[a] & topics[b]:
                want.add((a, b, o.BETWEEN))
                break
    assert f == want and sum(t == o.BETWEEN for *_, t in f) > 30


def test_names_are_cleaned_and_hold_the_speaker():
    n = o.names_of(["Ann: Good morning, I saw the River Otters.", "Bob: That is good. Hey Ann!", "Ann: Sorry, in 2023 a river."])
    assert n[0] == {"ann", "river otters", "otters"} and n[1] == {"bob", "hey ann", "hey", "ann"} and n[2] == {"ann", "sorry", "2023"}


def test_topics_are_the_three_of_the_snn():
    X = np.random.default_rng(0).normal(size=(60, 12))
    m = FeatureSNNMemory(12, n_pop=64, pop_k=8, seed=2)
    m.add(np.arange(100, 160), [f"Ann: word{i}" for i in range(60)], X)
    m._compile()
    S = m._norm(X) @ m.concepts.T
    assert S.shape[1] == 16 and o.topics_of(m, np.arange(100, 160)) == [set(np.argsort(-s)[:3].tolist()) for s in S]


# ------------------------------------------------------------------ ceiling and direction, worked out by hand
class Toy:
    """60 chunks in 3 sessions of 20. Links between sessions: only 10 -> 45."""
    qs, conv = [0, 1, 2, 3, 4], np.zeros(5, int)
    gold = {0: {4}, 1: {10, 45}, 2: {22}, 3: {9}, 4: {30, 31}}
    kind = {0: "After", 1: "Before", 2: "Why", 3: "None", 4: "After"}
    first = {0: [2, 50, 30], 1: [12, 45, 33], 2: [21, 3, 44], 3: [8, 40, 41], 4: [30, 29, 2]}

    def S0(self, setting):
        rest = [c for c in range(60) if c not in {4, 10, 22, 9, 31}]
        out = {}
        for s in (1, 2, 3):
            for q in self.qs:
                a = [5, 45, 33] if (s, q) == (2, 1) else self.first[q]
                more = [c for c in rest if c not in a]
                if (s, q) == (3, 1):                                           # seed 3 finds chunk 10 at place 7
                    more.insert(3, 10)
                if q == 4 and s > 1:                                           # only seed 1 misses chunk 31: not counted
                    more.insert(16, 31)
                out[s, q] = a + more
        return out

    def memory(self, setting, q):
        return set(range(60))


@pytest.fixture
def toy():
    names, topics = [set() for _ in range(60)], [{1, 2, 3} for _ in range(60)]
    names[10], names[45] = {"ann"}, {"ann", "bob"}
    L = o.Links([1] * 20 + [2] * 20 + [3] * 20, names, topics)
    return s6.Check(Toy(), Toy.kind, lambda seed, q: L, lambda c: c)


def test_ceiling_by_hand(toy):
    assert toy.miss == [(0, 4, [1, 2, 3]), (1, 10, [1, 2]), (2, 22, [1, 2, 3])]                # not the None question, not chunk 31 (1 seed)
    S = s6.splits(toy)
    c = toy.ceilings(S["all"][s6.ORDER])
    assert (c["questions"], c["right chunks"], c["missing right chunks"], c["missing, per seed"], c["questions with a missing right chunk"]) == (4, 6, 3, [3, 3, 2], 3)
    # question 0: chunk 2 leads to 4, all seeds. Question 1: 12 leads back to 10 in seed 1, 45 in seeds 1 and 2. Question 2: 22 comes after 21, the wrong side.
    full = c["any link"]
    assert full["reached, per seed"] == [2, 2, 1] and full["chunks reached in at least 1 seed"] == full["in at least 2 seeds"] == 2 and full["reached, mean of the seeds"] == 5 / 3
    assert full["ceiling over all questions"] == pytest.approx((3 * 1 + 2 * .5) / 3 / 5) and full["ceiling within these questions"] == pytest.approx((3 + 1) / 3 / 4)
    assert c[o.WITHIN]["reached, per seed"] == [2, 1, 1] and c[o.WITHIN]["ceiling over all questions"] == pytest.approx(3.5 / 15)
    assert c[o.BETWEEN]["reached, per seed"] == [1, 1, 0] and c[o.BETWEEN]["ceiling over all questions"] == pytest.approx(1 / 15)
    assert c["only through starting chunks that are right chunks"]["reached, per seed"] == [1, 1, 0]          # only 45 is one
    p = c["perfect starting chunks (the other right chunks)"]
    assert p["questions with two or more right chunks"] == 2 and p["missing right chunks"] == 1 and p["any link"]["ceiling over all questions"] == pytest.approx(1 / 15)
    assert p["any link"]["ceiling within these questions"] == pytest.approx(1 / 3 / 2) and p[o.WITHIN]["reached, per seed"] == [0, 0, 0]
    one, two = (toy.ceilings(S[g][s6.ORDER]) for g in ("one right chunk", "two or more"))
    assert one["any link"]["ceiling over all questions"] + two["any link"]["ceiling over all questions"] == pytest.approx(4 / 15) and (one["questions"], two["questions"]) == (2, 2)
    assert toy.ceilings(S["all"]["Why"])["any link"]["ceiling over all questions"] == 0 and toy.ceilings(S["all"]["After"])["any link"]["ceiling within these questions"] == pytest.approx(1 / 2)
    r = toy.right_starts(S["all"][s6.ORDER])
    assert r["all"]["per seed"] == [2, 2, 2] and r["all"]["share, mean of the seeds"] == .5 and r["with a missing right chunk"]["share, mean of the seeds"] == pytest.approx(1 / 3)


def test_links_that_reach_a_chunk(toy):
    assert toy.hops(1, 1, [12, 45, 33], 10) == [{"from": 12, "side": "earlier", "type": o.WITHIN, "turns": -2}, {"from": 45, "side": "earlier", "type": o.BETWEEN, "turns": -35}]
    assert toy.hops(1, 2, [21, 3, 44], 22) == [{"from": 21, "side": "later", "type": o.WITHIN, "turns": 1}]
    assert not toy.reached(1, 2, [21, 3, 44], 22) and toy.reached(1, 2, [23], 22) and not toy.reached(1, 2, [28], 22) and toy.reached(1, 2, [27], 22)


def test_direction_by_hand(toy):
    d = toy.direction(s6.splits(toy)["all"][s6.ORDER])
    one = lambda m, s: tuple(d[m][f"seed {s}"][k] for k in ("right chunks", "expected", "opposite", "both alike", "no link"))
    # seed 1: chunk 4 (after 2, before 30 and 50), 10 (before all), 22 (after 21 and 3), 31 (after all); 45 and 30 are starting chunks
    assert one("whole conversation", 1) == (4, 2, 2, 0, 0) and one("within 5 turns", 1) == (4, 3, 1, 0, 0) and one("through links between sessions", 1) == (4, 1, 0, 0, 3)
    assert one("whole conversation", 2) == (4, 2, 2, 0, 0) and one("within 5 turns", 2) == (4, 2, 2, 0, 0)                 # chunk 5 lies before 10
    assert d["whole conversation"]["seed 1"]["pairs"]["expected"] == 1 + 3 + 1 + 3 and d["whole conversation"]["seed 1"]["pairs"]["opposite"] == 2 + 0 + 2 + 0
    assert d["within 5 turns"]["seed 1"]["p"] == pytest.approx(2 * (1 + 4) / 16) and d["through links between sessions"]["seed 3"]["p"] == 1
    n = toy.direction(s6.splits(toy)["all"]["None"])                                                                     # "later" is taken as expected: 9 comes after 8, before 40 and 41
    assert n["within 5 turns"]["seed 1"]["expected"] == 1 and n["whole conversation"]["seed 1"]["opposite"] == 1


def test_sides_and_the_binomial_test():
    assert [s6.side_of(*x) for x in ((0, 0), (1, 1), (2, 1), (0, 1), (3, 0))] == [None, "both alike", "expected", "opposite", "expected"]
    assert s6.p_half(0, 0) is None and s6.p_half(5, 5) == 1 and s6.p_half(3, 9) == s6.p_half(9, 3)
    for a, b in ((9, 3), (20, 9), (0, 6)):
        n, k = a + b, max(a, b)
        assert s6.p_half(a, b) == pytest.approx(min(1, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n))


def test_luck(toy):
    wrong = s6.lucky_chunks(toy.w, toy.miss)
    assert wrong == s6.lucky_chunks(toy.w, toy.miss) and set(wrong) == {(0, 4), (1, 10), (2, 22)}
    for (q, c), x in wrong.items():
        assert len(set(x)) == 20 and not set(x) & Toy.gold[q] and not any(set(x) & set(toy.s0[s, q][:20]) for s in (1, 2, 3))
    r = toy.luck({0, 1, 2, 4}, wrong)["any link"]
    assert r["missing right chunks"] == {"pairs (chunk, seed)": 8, "reached": 5, "part": 5 / 8} and r["random wrong chunks"]["pairs (chunk, seed)"] == 160
    assert r["random wrong chunks"]["reached"] == sum(toy.reached(s, q, toy.starts(s, q), x) for q, c, sd in toy.miss for s in sd for x in wrong[q, c])


def test_the_reviewers_starting_chunks(toy):
    x = s6.through(toy, s6.splits(toy), {0: [50], 1: [45, 12], 2: [], 4: [30]})["all"][s6.ORDER]
    assert x["all"] == {"questions": 4, "one of the first 3 is about the event": 3} and x["with a missing right chunk"] == {"questions": 3, "one of the first 3 is about the event": 2}
    assert x["ceiling through them"]["ceiling over all questions"] == pytest.approx(.5 / 5) and x["ceiling through all first 3, same seed"]["ceiling over all questions"] == pytest.approx(1.5 / 5)


def test_decision():
    d = s6.decide
    assert d(29, .5, .5).startswith("NOT TESTABLE (fewer") and d(30, .02, .2) == "GO ON" and d(30, .0199, .05).startswith("NOT TESTABLE (ceiling") and d(30, .0199, .0499) == "NO ROOM"


def test_count_and_answer_files(tmp_path, monkeypatch):
    class Questions:
        qs, conv = list(range(5, 105)), np.arange(100) % 3

        def text(self, q):
            return f"What did Ann do after race {q}?" if q % 2 else f"When did Ann run, before or after race {q}?" if q % 10 == 0 else f"Who ran race {q}?"
    monkeypatch.setattr(s6, "OUT", str(tmp_path))
    out = s6.count(Questions())
    assert out["kinds"]["After"]["all"] == 50 and out["kinds"]["None"]["all"] == 50 and out["at least 30"] and out["begins with When and holds a cue"]["all"] == 10
    assert out["kinds"]["After"]["all"] == sum(out["kinds"]["After"][f"conversation {c}"] for c in range(3)) and [len(v) for v in out["5 examples of each kind"].values()] == [0, 0, 5, 5]
    f = tmp_path / "review40.json"
    a = json.load(open(f, encoding="utf-8"))
    assert len(a) == 40 and sum(r["kind"] == "After" for r in a) == 30 and len({r["q"] for r in a}) == 40 and all(r[s6.ANSWERS[0]] is None for r in a)
    first = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    s6.count(Questions())
    assert first == {p.name: p.read_bytes() for p in tmp_path.iterdir()} and not any(b"\r" in x for x in first.values())
    a[3][s6.ANSWERS[1]] = False
    f.write_text(json.dumps(a), encoding="utf-8")
    s6.count(Questions())
    assert json.load(open(f, encoding="utf-8")) == a                           # a file with answers is kept
