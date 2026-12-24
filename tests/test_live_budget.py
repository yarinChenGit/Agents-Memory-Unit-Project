"""Tests for the total live-scoring budget (hybrid_memory/live_budget.py).

A fake scorer and temporary files: no model is loaded and the real count in
results/live_budget.json is never touched."""
import json
import os
from types import SimpleNamespace

import pytest

from hybrid_memory.live_budget import LIMIT, PATH, LiveBudget, LiveBudgetExceeded
from hybrid_memory.live_cache import LiveCache


class FakeScorer:
    def __init__(self):
        self.n = 0

    def score(self, pairs):
        self.n += len(pairs)
        return [0.5] * len(pairs)


@pytest.fixture
def make(tmp_path):
    ds = SimpleNamespace(work=str(tmp_path), chunks=[{"text": f"c{i}"} for i in range(1000)],
                         qs=[{"question": "q0"}])

    def _make(key="gte_mb"):
        c = LiveCache(ds, key, str(tmp_path / f"live_{key}.npz"), budget=LiveBudget(tmp_path / "budget.json"))
        c._scorer = FakeScorer()
        return c
    return _make


def pairs(a, b):
    return [(0, c) for c in range(a, b)]


def test_the_rule_and_the_shared_file():
    assert LIMIT == 300
    assert os.path.isabs(PATH)                         # the same file from any working folder
    b = LiveBudget()
    assert (b.path, b.limit) == (PATH, 300)


def test_total_holds_across_runs_models_and_restarts(make):
    a = make()
    a.new_run("run 1")
    a.ensure(pairs(0, 200))
    a.new_run("run 2")                                 # used to reset the cap
    a.ensure(pairs(200, 250))
    b = make("minilm6")                                # another model, new object = new process
    b.ensure(pairs(0, 50))                             # exactly 300 is allowed
    assert b.budget.used() == 300
    for c in (a, b, make()):
        c.new_run("run 3")
        before = c._scorer.n
        with pytest.raises(LiveBudgetExceeded, match="300 of 300 pairs used"):
            c.ensure(pairs(900, 901))
        assert c._scorer.n == before
    assert make().budget.used() == 300


def test_too_large_request_is_refused_whole(make):
    c = make()
    c.ensure(pairs(0, 290))
    with pytest.raises(LiveBudgetExceeded, match="ask the user"):
        c.ensure(pairs(290, 301))
    assert c._scorer.n == 290 and c.budget.used() == 290
    c.ensure(pairs(290, 300))


def test_cached_pairs_are_free_and_paid_pairs_survive_a_stop(make):
    c = make()
    c.ensure(pairs(0, 300))
    with pytest.raises(LiveBudgetExceeded):
        c.ensure(pairs(300, 301))
    d = make()                                         # no save() was called by the run
    assert d.ensure(pairs(0, 300)) == 0 and d._scorer.n == 0


def test_unreadable_count_is_an_error_not_a_reset(tmp_path):
    p = tmp_path / "budget.json"
    for bad in ("", "{}", "[]", json.dumps({"used": "x"}), json.dumps({"used": -5})):
        p.write_text(bad)
        with pytest.raises(RuntimeError, match="repair it"):
            LiveBudget(p).charge(1)
        assert p.read_text() == bad
