"""Tests for the stream-learning modules (docs/PLAN_STREAM_LEARNING.md section 7).

Uses the real pooled LoCoMo memory (tuned settings, seed 1), so it needs the
work/ folder; about a minute.
"""
import json

import numpy as np
import pytest

from hybrid_memory import bench_data
from hybrid_memory.assoc_layer import FeatureAssociation
from hybrid_memory.hybrid_benchmark import snn_kwargs
from hybrid_memory.learned_code import QueryCodeAdapter
from hybrid_memory.learning import fresh_copy
from hybrid_memory.plastic_snn import PlasticSNN
from hybrid_memory.retrievers import snn_for


@pytest.fixture(scope="module")
def world():
    ds = bench_data.load("locomo")
    s = ds.settings["pooled"][0]
    tuned = json.load(open("tuning/locomo.json"))["pooled"]
    snn = snn_for(ds, s, seed=1, **snn_kwargs(tuned))
    texts = {int(c): ds.chunks[int(c)]["text"] for c in s.chunk_ids}
    return ds, s, snn, texts


def test_untrained_plastic_equals_base(world):
    ds, s, snn, texts = world
    base = fresh_copy(snn)
    p = PlasticSNN(fresh_copy(snn), FeatureAssociation(fresh_copy(snn), texts),
                   QueryCodeAdapter(fresh_copy(snn)))
    for i in s.q_index[:300]:
        t, e = ds.qs[i]["question"], ds.Q[i]
        assert p.retrieve(t, e, top_k=50) == base.retrieve(t, e, top_k=50)


def test_code_keeps_pop_k_winners_and_bounds(world):
    ds, s, snn, texts = world
    ad = QueryCodeAdapter(fresh_copy(snn), eta=0.5, a_max=2.0)
    rng = np.random.default_rng(0)
    for i in s.q_index[:200]:
        idx, val = ad.code(ds.Q[i])
        assert len(set(idx.tolist())) == snn.pop_k
        cids = rng.choice(s.chunk_ids, 3, replace=False)
        ad.update(ds.Q[i], {int(cids[0]): 1, int(cids[1]): 1, int(cids[2]): -1}, winners=idx)
        assert ad.frob() <= 2.0 + 1e-9
    assert ad.active


def test_association_bounds(world):
    ds, s, snn, texts = world
    a = FeatureAssociation(fresh_copy(snn), texts, eta=0.5, row_budget=32)
    p = PlasticSNN(a.snn, a, None)
    rng = np.random.default_rng(1)
    for i in s.q_index[:150]:
        fired = p.retrieve(ds.qs[i]["question"], ds.Q[i], top_k=50)
        cids = rng.choice(s.chunk_ids, 4, replace=False)
        p.feedback(ds.qs[i]["question"], ds.Q[i], fired, {int(cids[0]): 1, int(cids[1]): 1, int(cids[2]): -1})
    assert a.max_abs() <= a.m_max + 1e-12
    assert a.max_row() <= 32
    assert a.nnz() > 0


def test_no_leakage_in_prequential_metrics():
    """a stream question's recorded metrics are computed before its own update:
    the first answer of a run equals the untrained system's answer"""
    from hybrid_memory.stream_eval import System, World
    w = World()
    q = w.stream[0]
    a = System(w, "tuned", 1, "a").answer(q)[0]
    e = System(w, "tuned", 1, "e")
    m, lists = e.answer(q)
    assert m == a
    e.learn(q, lists, e.rewards(q, lists, "oracle"))
    m2, _ = e.answer(w.stream[1])
    assert set(m2) == set(m)


def test_state_holds_no_text(world):
    ds, s, snn, texts = world
    a = FeatureAssociation(fresh_copy(snn), texts)
    keys = [k for row in a.rows.values() for k in row] + list(a.rows)
    assert all(isinstance(k[1], (int, np.integer)) or k[0] == "w" for k in keys)
    assert not hasattr(a, "chunk_texts")
