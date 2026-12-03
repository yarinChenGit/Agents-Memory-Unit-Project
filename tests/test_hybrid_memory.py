"""Tests for hybrid_memory.   Run:  python -m pytest tests -q"""
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import locomo_benchmark as lb                                         # noqa: E402
from hybrid_memory.bm25 import BM25, tokenize                         # noqa: E402
from hybrid_memory.chunk_store import ChunkStore, contiguous_chunks   # noqa: E402
from hybrid_memory.dense import DenseRetriever                        # noqa: E402
from hybrid_memory.embedding_store import EmbeddingStore              # noqa: E402
from hybrid_memory.fusion import rrf                                  # noqa: E402
from hybrid_memory.memory_unit import MemoryUnit                      # noqa: E402
from hybrid_memory.rerank import TextReranker                         # noqa: E402
from hybrid_memory.snn_memory import FeatureSNNMemory                 # noqa: E402

HAVE_LOCOMO = (ROOT / "stores/locomo/memory.sqlite").exists() and (ROOT / "work/emb.f32").exists()
HAVE_LIMIT_SMALL = (ROOT / "work_limit_small/emb.f32").exists()


# ------------------------------------------------------------ helpers
def fake_embed(texts, is_query=False, dim=32):
    """Deterministic bag-of-words embedding (for tests only)."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in tokenize(t):
            out[i, hash(w) % dim] += 1.0
        out[i] += 0.01
        out[i] /= np.linalg.norm(out[i])
    return out


def overlap_scores(pairs):
    return [len(set(tokenize(a)) & set(tokenize(b))) - 0.5 for a, b in pairs]


DOC = """# Payment
Payment is due within thirty days of the invoice date. Acme Corp pays by wire.

Invoices are sent by Acme Corp at the end of each month.

# Penalty
Late payment incurs a penalty of two percent per month. The penalty is capped.

# Termination
Either party may terminate with ninety days notice. Zürich law applies (Swiss).
"""


@pytest.fixture
def unit(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "contract.md").write_text(DOC, encoding="utf-8")
    mu = MemoryUnit(tmp_path / "mem", dim=32, source_root=tmp_path, embed_fn=fake_embed,
                    reranker=TextReranker(score_fn=overlap_scores),
                    snn_params=dict(n_pop=512, pop_k=16, theta=0.01, n_concepts=2),
                    n_each=10, rerank_depth=10)
    return mu, src


# ------------------------------------------------------------ pointers
@pytest.mark.skipif(not HAVE_LOCOMO, reason="run prepare_sources first")
def test_locomo_pointer_round_trip():
    st = ChunkStore(ROOT / "stores/locomo/memory.sqlite", ROOT)
    chunks = json.load(open(ROOT / "work/chunks.json", encoding="utf-8"))
    ids = random.Random(0).sample(range(len(chunks)), 300) + [0, len(chunks) - 1]
    for row in st.get(ids):
        assert st.read_source(row["chunk_id"]) == row["text"] == chunks[row["chunk_id"]]["text"]
    assert len(st) == len(chunks)


def test_round_trip_and_contiguous(unit):
    mu, src = unit
    ids = mu.ingest_file(src / "contract.md", chunker=lambda t: contiguous_chunks(t, 60))
    rows = mu.store.get(ids)
    assert len(rows) >= 3
    for a, b in zip(rows, rows[1:]):
        assert a["end_byte"] == b["start_byte"]                     # contiguous: shared boundaries
    data = (src / "contract.md").read_bytes()
    assert rows[0]["start_byte"] == 0 and rows[-1]["end_byte"] == len(data)
    for r in rows:
        assert mu.store.read_source(r["chunk_id"]) == r["text"]
        assert data[r["start_byte"]:r["end_byte"]].decode("utf-8") == r["text"]
    assert any("Zürich" in r["text"] for r in rows)                  # multi-byte UTF-8 round-trips


def test_hash_change_and_id_permanence(unit):
    mu, src = unit
    f = src / "contract.md"
    first = mu.ingest_file(f)
    assert mu.ingest_file(f) == []                                   # unchanged hash: nothing
    f.write_text(DOC.replace("thirty", "forty-five"), encoding="utf-8")
    second = mu.ingest_file(f)
    assert min(second) > max(first)                                  # new ids above all old ones
    live = {r["chunk_id"] for r in mu.store.iter_live()}
    assert live == set(second) and set(first) <= set(mu.store.deleted_ids())
    # ids never reused, even after deleting the newest chunks
    mu.delete_file("src/contract.md")
    f.write_text(DOC + "\nAppendix.\n", encoding="utf-8")
    third = mu.ingest_file(f)
    assert min(third) > max(second)


def test_deleted_chunks_never_returned(unit):
    mu, src = unit
    f = src / "contract.md"
    old = set(mu.ingest_file(f))
    f.write_text(DOC.replace("ninety", "sixty"), encoding="utf-8")
    mu.ingest_file(f)
    for q in ("When is payment due?", "What is the penalty for late payment?", "termination notice",
              "Acme Corp wire", "Zürich law"):
        for retr in (("bm25",), ("dense",), ("snn",), ("bm25", "dense", "snn")):
            res = mu.query(q, top_k=10, retrievers=retr)
            assert not old & {h.chunk_id for h in res.hits}


def test_save_load_identical(unit, tmp_path):
    mu, src = unit
    mu.ingest_file(src / "contract.md")
    qs = ["When is payment due?", "penalty per month", "terminate notice"]
    for q in qs:                                                      # some learning first
        mu.query(q, learn=True)
    before = [[(h.chunk_id, round(h.score, 9), h.spike_time) for h in mu.query(q).hits] for q in qs]
    mu.save(tmp_path / "saved")
    mu2 = MemoryUnit.load(tmp_path / "saved", embed_fn=fake_embed,
                          reranker=TextReranker(score_fn=overlap_scores))
    after = [[(h.chunk_id, round(h.score, 9), h.spike_time) for h in mu2.query(q).hits] for q in qs]
    assert before == after
    h = mu2.query(qs[0]).hits[0]
    assert h.embedding.shape == (32,) and h.text and h.file_path == "src/contract.md"


def test_memory_result_embeddings(unit):
    mu, src = unit
    mu.ingest_file(src / "contract.md")
    res = mu.query("When is payment due?", top_k=3)
    for h in res.hits:
        np.testing.assert_array_equal(h.embedding, mu.emb.get([h.chunk_id])[0])
    assert abs(np.linalg.norm(res.context_embedding) - 1) < 1e-5


# ---------------------------------------------------------------- SNN
def test_snn_stores_no_text(unit):
    mu, src = unit
    mu.ingest_file(src / "contract.md")
    mu.query("When is payment due?", learn=True)
    st = mu.snn.state()
    vocab = set(st["vocab"]["entity"]) | set(st["vocab"]["word"])
    texts = {r["text"] for r in mu.store.iter_live()}

    def strings(x, path=""):
        if isinstance(x, str):
            yield path, x
        elif isinstance(x, dict):
            for k, v in x.items():
                if path == "/vocab":                          # keys = feature vocabularies
                    continue
                yield from strings(v, f"{path}/{k}")
        elif isinstance(x, (list, tuple)):
            for v in x:
                yield from strings(v, path)
        elif isinstance(x, np.ndarray):
            assert x.dtype.kind in "biuf", f"non-numeric array at {path}"
    found = [(p, s) for p, s in strings(st) if not p.startswith("/vocab")]
    # only parameter names / scalar settings may be strings outside the vocabularies
    assert all(p.startswith("/params") for p, _ in found), found
    assert not texts & vocab


def _snn_small(seed=0, **kw):
    ds_chunks = json.load(open(ROOT / "work_limit_small/chunks.json", encoding="utf-8"))
    qs = json.load(open(ROOT / "work_limit_small/questions.json", encoding="utf-8"))
    E = np.fromfile(ROOT / "work_limit_small/emb.f32", dtype=np.float32).reshape(len(ds_chunks) + len(qs), -1)
    m = FeatureSNNMemory(E.shape[1], seed=seed, **kw)
    m.add(range(len(ds_chunks)), [c["text"] for c in ds_chunks], E[:len(ds_chunks)])
    return m, qs, E[len(ds_chunks):]


@pytest.mark.skipif(not HAVE_LIMIT_SMALL, reason="embed limit-small first")
@pytest.mark.parametrize("group_norm,theta", [(True, 0.1), (False, 0.01), (True, 0.01)])
def test_lif_euler_matches_analytic_and_raw_order(group_norm, theta):
    m, qs, Q = _snn_small(group_norm=group_norm, theta=theta)
    for i in range(300):
        a = [c for c, _ in m.retrieve(qs[i]["question"], Q[i], top_k=46)]
        e = [c for c, _ in m.simulate_lif(qs[i]["question"], Q[i], top_k=46)]
        assert a == e, i
        I = m.input_current(m.encode_query(qs[i]["question"], Q[i]))
        fire = np.flatnonzero(m.normalised_current(I) > m.theta)
        raw = fire[np.lexsort((fire, -I[fire]))].tolist()
        assert a == raw, i                     # normalisation never changes the ranking


def test_rstdp_learns_missed_chunk():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(50, 16))
    m = FeatureSNNMemory(16, n_pop=256, pop_k=8, theta=0.01, n_concepts=4, seed=0)
    m.add(range(50), [f"doc number {i}" for i in range(50)], E)
    q, qe = "zebra unicorn", rng.normal(size=16)
    target = 37
    before = [c for c, _ in m.retrieve(q, qe, top_k=50)].index(target) if target in \
        [c for c, _ in m.retrieve(q, qe, top_k=50)] else 99
    for _ in range(3):
        fired = m.retrieve(q, qe, top_k=10)
        assert m.feedback(q, fired, {target: 1}) > 0
    after = [c for c, _ in m.retrieve(q, qe, top_k=10)]
    assert after[0] == target and before > 0
    # punishment pushes a fired chunk down
    first = after[1]
    for _ in range(5):
        m.feedback(q, m.retrieve(q, qe, top_k=10), {first: -1})
    assert first not in [c for c, _ in m.retrieve(q, qe, top_k=3)]
    w = np.array(list(m._plastic.values()))
    assert np.all(np.abs(w) <= m.w_max)


# ------------------------------------------------ BM25 / RRF / dense
def _brute(docs, q, k1, b):
    N, avg = len(docs), sum(map(len, docs)) / len(docs)
    df = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    return np.array([sum(math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5)) * d.count(t) * (k1 + 1)
                         / (d.count(t) + k1 * (1 - b + b * len(d) / avg)) for t in q if t in df)
                     for d in docs])


def test_bm25_matches_brute_force():
    rng = random.Random(0)
    words = [f"w{i}" for i in range(40)] + ["don't", "o'neil"]
    docs = [" ".join(rng.choice(words) for _ in range(rng.randint(3, 30))) for _ in range(80)]
    for k1, b in ((0.9, 0.4), (1.2, 0.75)):
        m = BM25(k1, b)
        m.add(range(80), docs[:50])
        m.add(range(50, 80), docs[50:])                              # incremental add
        toks = [tokenize(d) for d in docs]
        for _ in range(30):
            q = " ".join(rng.choice(words) for _ in range(4))
            np.testing.assert_allclose(m.scores(q), _brute(toks, tokenize(q), k1, b), atol=1e-12)
    assert tokenize("Don't stop O'Neil's 'quoted'") == ["don't", "stop", "o'neil's", "quoted"]


def test_rrf_matches_locomo_benchmark():
    rng = np.random.default_rng(1)
    for _ in range(300):
        lists = [list(rng.choice(100, rng.integers(5, 40), replace=False)) for _ in range(rng.integers(1, 4))]
        assert [c for c, _ in rrf(lists, top=30)] == lb.rrf(*lists, top=30)


@pytest.mark.skipif(not HAVE_LOCOMO, reason="needs work/emb.f32")
def test_dense_matches_cosine_ranker():
    chunks, qs, X, Q = lb.load("work")
    st, Qe = EmbeddingStore.from_work("work")
    d = DenseRetriever(st)
    cr = lb.cosine_ranker(X, top=50)
    for i in range(0, len(qs), 5):
        assert [c for c, _ in d.search(Qe[i], 50)] == [int(x) for x in cr(Q[i])]


@pytest.mark.skipif(not HAVE_LIMIT_SMALL, reason="embed limit-small first")
def test_learning_copy_is_independent():
    from hybrid_memory.learning import fresh_copy
    m, qs, Q = _snn_small(theta=0.01)
    m2, _, _ = _snn_small(theta=0.01)                     # an independent fresh build
    c = fresh_copy(m)
    ask = lambda mem, i: [x for x, _ in mem.retrieve(qs[i]["question"], Q[i], top_k=46)]
    assert all(ask(c, i) == ask(m2, i) for i in range(50))   # copy == fresh build
    for i in range(20):                                   # learn in the copy only
        c.feedback(qs[i]["question"], c.retrieve(qs[i]["question"], Q[i], top_k=10), {(i * 7) % 46: 1})
    assert c._plastic and not m._plastic and not m.word_index
    assert all(ask(m, i) == ask(m2, i) for i in range(50))   # the original is untouched
