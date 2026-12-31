"""Tests for the default reranking of MemoryUnit: gte_mb on the merged top 20, A0+A3.

    python -m pytest tests/test_default_rerank.py -q

No model is loaded and nothing is scored: the big tests read saved scores
through score_fn, by exact text. They only check equality with the saved runs
(no gold labels, no recall). They need the work folders; the LIMIT memory takes
about two minutes and 5 GB.

The one test with the real model scores exactly 100 pairs outside the live
budget, so it runs only when asked for:  REAL_MODEL_CHECK=1
"""
import csv
import importlib
import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from hybrid_memory.bm25 import tokenize                                        # noqa: E402
from hybrid_memory.chunk_store import ChunkStore                               # noqa: E402
from hybrid_memory.memory_unit import MemoryUnit                               # noqa: E402
from hybrid_memory.rerank import ContextReranker, TextReranker                 # noqa: E402
from hybrid_memory.reward import FLOOR, NEG_CAP, T_NEG, T_POS, teacher_rewards  # noqa: E402

HAVE_LOCOMO = all((ROOT / f).exists() for f in (
    "work/emb.f32", "work/rr_cache_gte_mb.npz", "data/locomo/locomo10.json", "colab_lists/out/lists_pooled.npz",
    "colab_heldout/out/scores.npz"))
HAVE_LIMIT = all((ROOT / f).exists() for f in (
    "work_limit/emb.f32", "work_limit/rr_cache_gte_mb.npz", "results/gte_mb/limit_perq.csv"))
OLD = "b9d3131"            # the last commit before gte_mb became the default


# =============================================== a and b: the saved runs
class SavedScores:
    """score_fn: saved scores by exact (question, text); an unknown text is an error"""
    def __init__(self):
        self.s, self.n = {}, 0

    def put(self, question, text, score):
        assert self.s.setdefault((question, text), score) == score

    def __call__(self, pairs):
        self.n += len(pairs)
        return [self.s[p] for p in pairs]


def build(folder, ds, X, tuned, rows, fn):
    """the tuned system in a MemoryUnit with the default reranker, its model replaced by saved scores"""
    from hybrid_memory.hybrid_benchmark import snn_kwargs
    mu = MemoryUnit(folder, X.shape[1], snn_params=snn_kwargs(tuned), n_each=ds.n_each, seed=1,
                    bm25_params={"k1": tuned["bm25_k1"], "b": tuned["bm25_b"]}, rrf_weights=tuned["rrf_weights"])
    assert type(mu.reranker) is ContextReranker and not mu.learning
    mu.reranker = ContextReranker(fn)
    mu.add_chunks(rows, X)
    return mu


class Locomo:
    """50 held-out questions, their saved top 20 (seed 1) and scores"""
    def __init__(self):
        from hybrid_memory import bench_data
        from hybrid_memory.bonus_test import cached, read_scores
        from hybrid_memory.colab_ctx_rerank import file_sha
        from hybrid_memory.context_text import ContextText
        from hybrid_memory.heldout_check import OUT, shortlists
        self.ds, self.tuned = bench_data.load("locomo"), json.load(open("tuning/locomo.json"))
        a0, a3, lists = cached(self.ds)["A0"], read_scores(OUT), shortlists(self.ds)
        assert file_sha(f"{OUT}/texts.json") == json.load(open(f"{OUT}/manifest.json"))["texts.json"]
        a3_text = json.load(open(f"{OUT}/texts.json", encoding="utf-8"))["chunks"]["A3"]       # what was scored
        report = sorted({q for _, q in lists["pooled"]["W"]})
        self.qs = sorted(np.random.default_rng(0).choice(report, 50, replace=False).tolist())
        assert {self.ds.qs[q]["conv"] for q in self.qs} == set(range(3, 10))
        self.ctx, self.fn, self.want = ContextText(self.ds.chunks), SavedScores(), {}
        for sname, x in lists.items():
            assert x["g"] == 0                                 # the held-out run used no neighbour bonus
            for q in self.qs:
                ids = x["W"][1, q]
                s0, s3 = {c: a0[q, c] for c in ids}, {c: a3["A3", q, c] for c in ids}
                self.want[sname, q] = (ids, s0, s3)
                for c in ids:
                    self.fn.put(self.ds.qs[q]["question"], self.ds.chunks[c]["text"], s0[c])
                    self.fn.put(self.ds.qs[q]["question"], a3_text[str(c)], s3[c])

    def memory(self, folder, sname, s):
        rows = []
        for c in map(int, s.chunk_ids):
            x = self.ds.chunks[c]
            rows.append(dict(chunk_id=c, file_path=f"conv_{x['conv']}.txt", start_byte=10 * c, end_byte=10 * c + 5,
                             section=x["dia_id"], file_hash=f"h{x['conv']}", text=x["text"], date=self.ctx.date[c],
                             session=x["dia_id"].split(":")[0]))
        return build(folder, self.ds, self.ds.X[s.chunk_ids], self.tuned[sname], rows, self.fn)

    def check(self, mu, sname, qs):
        from hybrid_memory.bonus_test import ranked
        wrong = []
        for q in qs:
            ids, s0, s3 = self.want[sname, q]
            before = self.fn.n
            r = mu.query(self.ds.qs[q]["question"], self.ds.Q[q])
            if [h.chunk_id for h in r.hits] != ranked(ids, s0, s3)[:10] or list(r.scores.items()) != list(s0.items()):
                wrong.append((sname, q, [h.chunk_id for h in r.hits], ranked(ids, s0, s3)[:10]))
            assert self.fn.n == before + 40                    # every LoCoMo turn has a date: A0 and A3 for all 20
            for h in r.hits:                                   # the user gets the original text and pointer
                assert (h.text, h.start_byte, h.section) == (self.ds.chunks[h.chunk_id]["text"], 10 * h.chunk_id,
                                                             self.ds.chunks[h.chunk_id]["dia_id"])
        assert not wrong, f"{len(wrong)} of {len(qs)} differ: {wrong[:3]}"


@pytest.fixture(scope="module")
def locomo():
    return Locomo()


@pytest.fixture(scope="module")
def pooled(locomo, tmp_path_factory):
    return locomo.memory(tmp_path_factory.mktemp("pooled"), "pooled", locomo.ds.settings["pooled"][0])


@pytest.fixture(scope="module")
def limit(tmp_path_factory):
    """(memory of all 50,000 documents, {q: (query, embedding, saved top 10)} for 50 tuning queries, saved scores)"""
    from hybrid_memory import bench_data
    from hybrid_memory.reranker_zoo import ZooCache
    ds, tuned = bench_data.load("limit"), json.load(open("tuning/limit.json"))["limit"]
    tune = sorted(json.load(open("work_limit/split.json"))["tune"])
    qs, fn = sorted(np.random.default_rng(0).choice(tune, 50, replace=False).tolist()), SavedScores()
    with open("results/gte_mb/limit_perq.csv", encoding="utf-8") as f:
        want = {int(r["q"]): [int(c) for c in r["top10"].split()] for r in csv.DictReader(f)
                if r["split"] == "tune" and r["seed"] == "1" and r["method"] == "BM25 + dense + SNN (RRF) + rerank gte_mb@20"}
    assert set(want) == set(tune)
    for (q, c), v in ZooCache(ds.work, ds.chunks, ds.qs, "gte_mb").scores.items():
        if q in qs:
            fn.put(ds.qs[q]["question"], ds.chunks[c]["text"], v)
    rows = [dict(file_path="corpus.txt", start_byte=c, end_byte=c + 1, section=x["dia_id"], file_hash="h", text=x["text"])
            for c, x in enumerate(ds.chunks)]
    asked = {q: (ds.qs[q]["question"], ds.Q[q].copy(), want[q]) for q in qs}
    mu = build(tmp_path_factory.mktemp("limit"), ds, ds.X, tuned, rows, fn)
    del ds, rows                       # wiring 51 million synapses needs the room ...
    mu.snn._compile()                  # ... and is done before the first query adds the dense matrix (as in snn_for)
    return mu, asked, fn


# LIMIT comes first: nothing else is in memory yet while its memory is built
@pytest.mark.skipif(not HAVE_LIMIT, reason="needs the LIMIT work folder and results")
def test_limit_equals_gte_alone(limit):
    mu, asked, fn = limit
    wrong, before = [], fn.n
    for q, (text, emb, want) in asked.items():
        r = mu.query(text, emb)
        if [h.chunk_id for h in r.hits] != want:
            wrong.append((q, [h.chunk_id for h in r.hits], want))
        assert all(h.score == r.scores[h.chunk_id] for h in r.hits)      # plain gte_mb: the raw A0 score
    assert not wrong, f"{len(wrong)} of 50 differ: {wrong[:3]}"
    assert len(asked) == 50 and fn.n == before + 50 * 20       # no date or session: every chunk is scored once


@pytest.mark.skipif(not HAVE_LOCOMO, reason="needs the LoCoMo work folder and the held-out scores")
def test_locomo_pooled_equals_heldout(locomo, pooled):
    locomo.check(pooled, "pooled", locomo.qs)


@pytest.mark.skipif(not HAVE_LOCOMO, reason="needs the LoCoMo work folder and the held-out scores")
def test_locomo_per_conversation_equals_heldout(locomo, tmp_path):
    n = 0
    for s in locomo.ds.settings["per_conversation"]:
        qs = [q for q in locomo.qs if q in s.gold]             # s.gold only tells which conversation q belongs to
        if qs:
            locomo.check(locomo.memory(tmp_path / s.name, "per_conversation", s), "per_conversation", qs)
            n += len(qs)
    assert n == 50


# ==================================================== c: invented data
def fake_embed(texts, is_query=False, dim=32):
    out = np.full((len(texts), dim), 0.01, dtype=np.float32)
    for i, t in enumerate(texts):
        for w in tokenize(t):
            out[i, zlib.crc32(w.encode()) % dim] += 1.0
    return out / np.linalg.norm(out, axis=1, keepdims=True)


class RandomScores:
    """score_fn: a fixed pseudo-random score per pair; keeps the pairs it was asked for"""
    def __init__(self, scale=1.0):
        self.pairs, self.scale = [], scale

    def of(self, q, t):
        return self.scale * float(np.random.default_rng(zlib.crc32(f"{q}|{t}".encode())).standard_normal())

    def __call__(self, pairs):
        self.pairs += pairs
        return [self.of(*p) for p in pairs]


SMALL = dict(dim=32, embed_fn=fake_embed, snn_params=dict(n_pop=512, pop_k=16, theta=0.01, n_concepts=2))


def small(folder, reranker, **kw):
    return MemoryUnit(folder, reranker=reranker, **{**SMALL, **kw})


def row(text, file="chat.txt", **kw):
    n = len(text.encode())
    return dict(file_path=file, start_byte=100, end_byte=100 + n, section="s", file_hash="abc", text=text, **kw)


def fill(mu, rows):
    return mu.add_chunks(rows, fake_embed([r["text"] for r in rows]))


def many(n, seed=0):
    rng, words = np.random.default_rng(seed), [f"word{i}" for i in range(60)] + ["Anna", "Ben", "Rome", "Oslo"]
    return [" ".join(rng.choice(words, rng.integers(4, 12))) for _ in range(n)]


def test_context_forms_and_what_the_user_gets(tmp_path):
    from hybrid_memory.bonus_test import ranked
    fn = RandomScores()
    mu = small(tmp_path, ContextReranker(fn))
    long_prev = " ".join(f"w{i}" for i in range(80))
    rows = [row("Ann: hi", date="1 May", session=1), row("Ben: tea?", date="1 May", session=1),
            row("a plain note", "notes.txt"), row("Ann: later", session="2"), row("Ben: " + long_prev, session="2"),
            row("Ann: ok", date="3 May", session="2"), row("Zoe: only a date", "z.txt", date="4 May")]
    ids = fill(mu, rows)
    a3 = {0: "[1 May] Ann: hi", 1: "[1 May] [Before] Ann: hi | Ben: tea?", 4: "[Before] Ann: later | " + rows[4]["text"],
          5: "[3 May] [Before] Ben: " + " ".join(f"w{i}" for i in range(59)) + " | Ann: ok", 6: "[4 May] Zoe: only a date"}
    q = "tea with Ann?"
    r = mu.query(q)
    short = list(r.scores)                                     # merged order; chunks 2 and 3 have no context
    assert sorted(short) == ids
    assert fn.pairs == [(q, rows[c]["text"]) for c in short] + [(q, a3[c]) for c in short if c in a3]
    A0 = {c: fn.of(q, rows[c]["text"]) for c in ids}
    A3 = {c: fn.of(q, a3[c]) if c in a3 else A0[c] for c in ids}
    assert [h.chunk_id for h in r.hits] == ranked(short, A0, A3) and r.scores == A0
    assert [h.score for h in r.hits] == sorted((h.score for h in r.hits), reverse=True)
    for h in r.hits:
        x = rows[h.chunk_id]
        assert (h.text, h.file_path, h.start_byte, h.end_byte, h.section, h.file_hash) == tuple(
            x[k] for k in ("text", "file_path", "start_byte", "end_byte", "section", "file_hash"))
        np.testing.assert_array_equal(h.embedding, fake_embed([x["text"]])[0])


def test_neither_date_nor_session_is_plain_gte(tmp_path):
    fn = RandomScores()
    mu = small(tmp_path, ContextReranker(fn))
    fill(mu, [row(t) for t in many(30)])
    r = mu.query("word1 word2 Anna")
    assert len(r.scores) == len(fn.pairs) == 20                # 20 = the default depth, each scored once
    assert [h.chunk_id for h in r.hits] == sorted(r.scores, key=lambda c: (-r.scores[c], c))[:10]
    assert all(h.score == r.scores[h.chunk_id] for h in r.hits)
    assert not mu.store.con.execute("SELECT 1 FROM sqlite_master WHERE name='context'").fetchone()


def test_previous_turn_sessions_files_and_deletion(tmp_path):
    st = ChunkStore(tmp_path / "m.sqlite")
    add = lambda text, file, session=None, **kw: st.add_chunk(file, 0, 1, "", "h", text, session=session, **kw)
    a, b = add("a", "x", 1), add("b", "x", 2)                  # two sessions of one file, interleaved
    c, d = add("c", "x", 1), add("d", "x", 2)
    e = add("e", "y", 1)                                       # same session name, other file
    f, g = add("f", "x", date="1 May"), add("g", "x", date="1 May")      # no session: no previous turn
    assert st.context([g, a, b, c, d, e, f]) == {a: (None, None), b: (None, None), c: (None, "a"), d: (None, "b"),
                                                 e: (None, None), f: ("1 May", None), g: ("1 May", None)}
    st.con.execute("UPDATE chunks SET deleted=1 WHERE chunk_id=?", (a,))
    assert st.context([c]) == {c: (None, None)}                # its previous turn is gone
    h = add("h", "x", 1)
    st.con.execute("UPDATE chunks SET deleted=1 WHERE chunk_id=?", (h,))
    assert st.context([add("i", "x", 1)]) == {h + 1: (None, "c")}        # the last LIVE turn before it
    st.mark_deleted("x")
    assert st.context([add("j", "x", 1)]) == {h + 2: (None, None)}


def test_long_chunk_is_never_cut_for_its_context():
    from hybrid_memory.reranker_zoo import MODELS
    assert ContextReranker.max_length == MODELS["gte_mb"][3]
    r = ContextReranker(RandomScores(), count_fn=lambda q, t: len(f"{q} {t}".split()))
    prev = " ".join(f"p{i}" for i in range(100))
    a3 = lambda n, date="May", prev=prev: r._a3("q", " ".join(["x"] * n), date, prev)
    for n, kept in ((100, 60), (448, 60), (449, 50), (478, 30), (507, 0)):
        before = "[Before] " + " ".join(prev.split()[:kept]) + " | " if kept else ""
        assert a3(n) == "[May] " + before + " ".join(["x"] * n), n
    assert a3(510, prev=None) == "[May] " + " ".join(["x"] * 510)
    for n in (511, 600):                                       # no room for the date either: A3 = A0
        assert a3(n) == a3(n, prev=None) == " ".join(["x"] * n)
    r.score("q", [(0, " ".join(["x"] * 600), "May", prev), (1, "short", "May", None)])
    assert len(r._fn.pairs) == 3


def test_combined_order_equals_the_frozen_rule():
    from hybrid_memory.bonus_test import ranked
    rng, s = np.random.default_rng(0), {}
    r = ContextReranker(lambda pairs: [s[p[1]] for p in pairs])
    for k in range(400):
        ids = rng.choice(1000, rng.integers(1, 21), replace=False).tolist()
        dated = {c: rng.random() < (0.0, 0.5, 1.0)[k % 3] for c in ids}
        s = {t: float(np.round(rng.normal(), k % 2 * 6)) for c in ids for t in (f"t{c}", f"[d] t{c}")}     # half with many ties
        total, raw = r.score("q", [(c, f"t{c}", "d" if dated[c] else None, None) for c in ids])
        A0, A3 = {c: s[f"t{c}"] for c in ids}, {c: s[f"[d] t{c}" if dated[c] else f"t{c}"] for c in ids}
        assert raw == A0 and list(raw) == ids
        assert sorted(ids, key=lambda c: (-total[c], c)) == ranked(ids, *((A0, A3) if any(dated.values()) else (A0,)))


# ------------------------------------------------- learning and the teacher
def test_teacher_rule_equals_rr_teacher_final():
    from hybrid_memory.rr_teacher_final import rewards
    saved = json.load(open("results/reranker_choice/teacher_final.json"))
    assert (T_POS, FLOOR, T_NEG, NEG_CAP) == tuple(saved[k] for k in ("t_pos", "floor", "t_neg", "neg_cap"))
    rng, plus, minus, low = np.random.default_rng(0), 0, 0, 0
    for k in range(500):
        ids = rng.choice(1000, rng.integers(1, 111), replace=False)
        raw = np.round(rng.standard_t(2, len(ids)) + rng.normal(0, 4), (6, 1)[k % 2])       # heavy tail; half with ties
        fired = rng.permutation(ids)[:rng.integers(0, 30)].tolist()
        z = (raw - raw.mean()) / (raw.std() + 1e-9)
        pos, neg = rewards({"z": {"gte_mb": z}, "raw": {"gte_mb": raw}, "snn": np.isin(ids, fired[:10])}, T_POS, FLOOR, T_NEG)
        want = {**{int(c): 1 for c in ids[pos]}, **{int(c): -1 for c in ids[neg]}}
        assert teacher_rewards(dict(zip(ids.tolist(), raw.tolist())), fired) == want
        plus, minus, low = plus + pos.sum(), minus + neg.sum(), low + ((z > T_POS) & (raw <= FLOOR)).sum()
    assert min(plus, minus, low) >= 20 and teacher_rewards({}, []) == {}         # low: +1 stopped by the raw floor


def learner(folder, **kw):
    """120 chunks, all with a date; the SNN is left out of the merged list, so its top 10 adds judged chunks"""
    fn = RandomScores(3.0)
    mu = small(folder, ContextReranker(fn), rrf_weights={"snn": 0.0}, **kw)
    fill(mu, [row(t, date="1 May") for t in many(120)])
    return mu, fn


def test_learning_is_off_by_default(tmp_path):
    mu, fn = learner(tmp_path)
    for t in many(10, seed=5):
        fn.pairs.clear()
        r = mu.query(t)
        assert len(fn.pairs) == 40 and len(r.scores) == 20     # the shortlist's A0 and A3, no more
    assert not mu.snn._plastic and not mu.snn.word_index


def test_learning_uses_the_new_rule_and_judged_set(tmp_path):
    mu, fn = learner(tmp_path / "on", learning=True)
    hand, fh = learner(tmp_path / "hand")
    off, _ = learner(tmp_path / "off", learning=True)
    seen, feedback = [], mu.snn.feedback
    mu.snn.feedback = lambda text, fired, rewards: seen.append(rewards) or feedback(text, fired, rewards)
    outside = 0
    for t in many(40, seed=5):
        fn.pairs.clear(), fh.pairs.clear()
        lists, fired = mu.retrieve_lists(t, fake_embed([t])[0])
        from hybrid_memory.fusion import rrf
        merged = [c for c, _ in rrf([lists["bm25"], lists["dense"]])]
        judged = list(dict.fromkeys(merged[:30] + [c for c, _ in fired[:10]]))
        text = {x["chunk_id"]: x["text"] for x in mu.store.get(judged)}
        r = mu.query(t)
        assert r.judged == judged and set(r.scores) == set(judged)
        assert sorted(fn.pairs[40:]) == sorted((t, text[c]) for c in judged if c not in merged[:20])
        assert seen[-1] == teacher_rewards({c: fn.of(t, text[c]) for c in judged}, [c for c, _ in fired])
        outside += len(set(judged) - set(merged[:30]))
        # by hand on an earlier result: the same learning; the missing pairs are scored then, and only once
        x = hand.query(t)
        assert len(fh.pairs) == 40
        hand.feedback(t, None, x)
        assert fh.pairs == fn.pairs and dict(hand.snn._plastic) == dict(mu.snn._plastic)
        n, keep = len(fh.pairs), dict(hand.snn._plastic)
        hand.feedback(t, None, x)
        assert len(fh.pairs) == n
        hand.snn._plastic.clear(), hand.snn._plastic.update(keep)
        hand.snn._plastic_dirty = True
        off.query(t, learn=False)
    assert outside > 20 and mu.snn._plastic and not off.snn._plastic
    assert {v for x in seen for v in x.values()} == {1, -1}
    mu.teacher_depth = 5                                       # settable; then only part of the shortlist is judged
    r = mu.query("word1 word2 word3", learn=False)
    fired = [c for c, _ in r.snn_fired]
    assert r.judged[:5] == list(r.scores)[:5] and len(r.judged) <= 15
    c = next(c for c in r.scores if c not in r.judged)
    r.scores[c] = 99.0                                         # would earn +1, but it is not judged
    assert teacher_rewards(r.scores, fired)[c] == 1
    mu.feedback("word1 word2 word3", None, r)
    assert c not in seen[-1] and seen[-1] == teacher_rewards({x: r.scores[x] for x in r.judged}, fired)


# ------------------------------------------------- the old system
@pytest.fixture(scope="module")
def old(tmp_path_factory):
    """memory_unit and rerank as committed before the change"""
    root = tmp_path_factory.mktemp("old")
    (root / "old_memory").mkdir()
    for m in ("__init__", "bm25", "chunk_store", "dense", "embedding_store", "fusion", "memory_unit", "rerank",
              "reward", "snn_memory"):
        p = subprocess.run(["git", "show", f"{OLD}:hybrid_memory/{m}.py"], capture_output=True, cwd=ROOT)
        if p.returncode:
            pytest.skip(f"needs git and commit {OLD}")
        (root / "old_memory" / f"{m}.py").write_bytes(p.stdout)
    sys.path.insert(0, str(root))
    yield importlib.import_module("old_memory.memory_unit")
    sys.path.remove(str(root))


def overlap(pairs):
    return [len(set(tokenize(a)) & set(tokenize(b))) - 1.5 for a, b in pairs]


def flat(r):
    """a whole result, exactly"""
    return [{**vars(h), "embedding": h.embedding.tobytes()} for h in r.hits], r.context_embedding.tobytes(), \
        r.snn_fired, list(r.scores.items())


def test_minilm_equals_the_committed_version(old, tmp_path):
    texts, asked = many(300), {"old": [], "new": []}
    a = old.MemoryUnit(tmp_path / "a", reranker=old.TextReranker(score_fn=lambda p: asked["old"].extend(p) or overlap(p)), **SMALL)
    b = small(tmp_path / "b", "minilm", n_each=100)
    assert type(b.reranker) is TextReranker and b.reranker._model is None
    b.reranker._fn = lambda p: asked["new"].extend(p) or overlap(p)
    for mu in (a, b):
        fill(mu, [row(t) for t in texts])
    changed = 0
    for i, t in enumerate(many(40, seed=9)):
        for kw in ({}, dict(learn=i % 2 == 0), dict(top_k=150), dict(rerank=False), dict(retrievers=("snn",))):
            ra, rb = a.query(t, **kw), b.query(t, **kw)
            assert flat(ra) == flat(rb) and rb.judged == []
        n = a.feedback(t, None, ra)
        assert n == b.feedback(t, None, rb)
        changed += n
    assert changed and asked["old"] == asked["new"]
    assert dict(a.snn._plastic) == dict(b.snn._plastic) and a.snn.word_index == b.snn.word_index
    assert len(b.query("word1 word2 word3 word4").scores) >= 100         # the old depth


def test_old_folder_opens_unchanged_and_works(old, tmp_path):
    a = old.MemoryUnit(tmp_path / "a", **SMALL)
    fill(a, [row(t) for t in many(150)])
    a.save()
    a.store.close()
    files = {f.name: f.read_bytes() for f in (tmp_path / "a").iterdir()}
    st = ChunkStore(tmp_path / "a" / "memory.sqlite")
    assert st.context([0, 1]) == {0: (None, None), 1: (None, None)} and len(st) == 150
    st.close()
    b, c = old.MemoryUnit.load(tmp_path / "a", fake_embed), MemoryUnit.load(tmp_path / "a", fake_embed)
    d = MemoryUnit.load(tmp_path / "a", fake_embed, reranker=TextReranker(score_fn=overlap))
    b2 = old.MemoryUnit.load(tmp_path / "a", fake_embed, reranker=old.TextReranker(score_fn=overlap))
    g = MemoryUnit.load(tmp_path / "a", fake_embed, reranker=ContextReranker(RandomScores()))
    assert c.reranker is None and not c.learning
    for t in many(20, seed=9):
        assert flat(b.query(t, top_k=150)) == flat(c.query(t, top_k=150))
        assert flat(b2.query(t, top_k=150)) == flat(d.query(t, top_k=150))
        assert len(g.query(t).scores) == 20                    # gte_mb keeps its own depth
    assert {f.name: f.read_bytes() for f in (tmp_path / "a").iterdir()} == files
    new = fill(g, [row("Ann: hello", date="1 May", session=1), row("Ben: hi", session=1)])
    assert g.store.context([0, *new]) == {0: (None, None), new[0]: ("1 May", None), new[1]: (None, "Ann: hello")}


# ------------------------------------------------- settings
@pytest.mark.parametrize("kind", ["gte_mb", "minilm", None, "object"])
def test_save_and_load(kind, tmp_path):
    fn = RandomScores()
    mu = small(tmp_path / "m", TextReranker(score_fn=fn) if kind == "object" else kind, learning=True, teacher_depth=25)
    if kind in ("gte_mb", "minilm"):
        mu.reranker._fn = fn
    fill(mu, [row(t, date="1 May", session=i // 10) for i, t in enumerate(many(60))])
    for t in many(5, seed=3):
        mu.query(t)
    if kind == "minilm":
        mu.reranker._fn = None                                 # a score_fn of your own makes it "custom"
    mu.save()
    mu.save(tmp_path / "copy")
    if kind == "object":
        with pytest.warns(UserWarning, match="pass it to load"):
            assert MemoryUnit.load(tmp_path / "m", fake_embed).reranker is None
        new = MemoryUnit.load(tmp_path / "copy", fake_embed, reranker=TextReranker(score_fn=fn))
    else:
        new = MemoryUnit.load(tmp_path / "copy", fake_embed)
        assert type(new.reranker) is {"gte_mb": ContextReranker, "minilm": TextReranker, None: type(None)}[kind]
    for x in (mu, new):
        if kind == "minilm":
            x.reranker = TextReranker(score_fn=fn)
        elif kind == "gte_mb":
            x.reranker._fn = fn
    assert (new.learning, new.teacher_depth, new.rerank_depth) == (True, 25, None)
    for t in many(10, seed=4):
        assert flat(mu.query(t)) == flat(new.query(t))
    assert dict(mu.snn._plastic) == dict(new.snn._plastic) and (kind is None or new.snn._plastic)
    # an explicit argument wins, None too
    assert MemoryUnit.load(tmp_path / "m", reranker=None).reranker is None
    assert type(MemoryUnit.load(tmp_path / "m", reranker="minilm").reranker) is TextReranker
    assert type(MemoryUnit.load(tmp_path / "m", reranker="gte_mb").reranker) is ContextReranker


def test_settings_of_the_constructor(tmp_path):
    with pytest.raises(ValueError, match="unknown reranker"):
        MemoryUnit(tmp_path / "x", 32, reranker="minilm6")
    mu = small(tmp_path / "y", ContextReranker(RandomScores()), rerank_depth=7)
    fill(mu, [row(t) for t in many(120)])
    assert len(mu.query("word1 word2").scores) == 7
    mu.rerank_depth = None
    assert len(mu.query("word1 word2 word3", top_k=150, rerank=False).hits) > 20         # no reranking: depth 100


def test_import_stays_light():
    code = "import sys, hybrid_memory.memory_unit; print([m for m in ('torch', 'transformers', 'sentence_transformers', " \
           "'hybrid_memory.reranker_zoo', 'hybrid_memory.bonus_test', 'hybrid_memory.heldout_check') if m in sys.modules])"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert p.stdout.strip() == "[]", p.stdout + p.stderr


# =============================================== d: the real model, once
@pytest.mark.skipif(os.environ.get("REAL_MODEL_CHECK") != "1" or not (HAVE_LOCOMO and HAVE_LIMIT),
                    reason="scores 100 real pairs outside the live budget; only with REAL_MODEL_CHECK=1")
def test_real_model(limit, locomo, pooled, monkeypatch):      # LIMIT first, see above
    from hybrid_memory.reranker_zoo import Scorer
    count, sent, load, score = [0], [], Scorer._load, Scorer.score

    def counted_load(self):
        m = load(self)

        def hook(module, args, kwargs):                        # before the forward pass: never more than 100 pairs
            count[0] += kwargs["input_ids"].shape[0]
            assert count[0] <= 100
        m.register_forward_pre_hook(hook, with_kwargs=True)
        return m

    def kept_score(self, pairs):
        s = score(self, pairs)
        sent.extend(zip(pairs, s.tolist()))
        return s
    monkeypatch.setattr(Scorer, "_load", counted_load)
    monkeypatch.setattr(Scorer, "score", kept_score)
    lm, asked, lfn = limit
    real, tops = ContextReranker(), []
    from hybrid_memory.bonus_test import ranked
    monkeypatch.setattr(pooled, "reranker", real)
    monkeypatch.setattr(lm, "reranker", real)
    for q in (locomo.qs[0], locomo.qs[-1]):
        r = pooled.query(locomo.ds.qs[q]["question"], locomo.ds.Q[q])
        tops.append(([h.chunk_id for h in r.hits], ranked(*locomo.want["pooled", q])[:10]))
    text, emb, want = next(iter(asked.values()))
    tops.append(([h.chunk_id for h in lm.query(text, emb).hits], want))
    saved = {**locomo.fn.s, **lfn.s}
    diff = [abs(v - saved[p]) for p, v in sent]
    print(f"\nreal pairs {count[0]}, largest score difference {max(diff):.2e}, "
          f"top 10 equal {[a == b for a, b in tops]}, dtype {next(real._scorer.model.parameters()).dtype}, truncated {real._scorer.truncated}")
    assert count[0] == len(sent) == 100
    assert max(diff) < 1e-3
    assert all(a == b for a, b in tops), tops
