"""Tests of the search part of Step 3 on invented data only, no model, under a minute:
   PYTHONHASHSEED=1 python -m pytest hybrid_memory/ideas/test_step3_search.py -q"""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.chdir(Path(__file__).resolve().parents[2])
os.environ.setdefault("PYTHONHASHSEED", "1")

from hybrid_memory import bench_data                                                       # noqa: E402
from hybrid_memory.assoc_layer import FeatureAssociation                                   # noqa: E402
from hybrid_memory.hybrid_benchmark import snn_kwargs                                      # noqa: E402
from hybrid_memory.ideas import harness as h, step3_search as s3                           # noqa: E402
from hybrid_memory.retrievers import snn_for                                               # noqa: E402

PEOPLE = {"ann", "Bob"}
Q = "When did Ann's team visit Rome in 2023?"


# ------------------------------------------------------------------ the automatic check
@pytest.mark.parametrize("question, rewrite, why", [
    (Q, "On what day was the team of Ann in Rome, 2023?", None),
    (Q, "Ann: We went to Rome with my team in 2023, and I'm so glad I've done it. It was great!", None),   # It: first word
    (Q, "Ann: My people and I saw rome some day in 2023.", None),                       # My: first word after the name
    (Q, "Ann and Carl saw Rome in 2023.", "new name"),
    (Q, "Carl saw Rome in 2023, some say.", None),                                      # a first word that is nobody's name
    (Q, "Bob saw Rome in 2023, some say.", "new name"),                                 # a speaker, also as first word
    (Q, "They saw it all. bob did too. Bob's glad.", "new name"),
    (Q, "July was when they saw Rome.", "new name"),
    (Q, "Friday they saw Rome.", "new name"),
    (Q, "They saw Rome in July 2023.", "new name"),
    (Q, "They saw Rome\u2019s streets with Ann\u2019s group.", None),                    # curly 's
    (Q, "They took an iPhone to Rome.", "new name"),
    (Q, "Was it nice there? Sunny? Did they like it?", None),
    (Q, "Ann saw it 3 years ago.", "new number"),
    (Q, "Ann saw it three years ago.", "new number"),
    (Q, "Ann saw it for the third time.", "new number"),
    (Q, "One day the first of them saw it with Ann.", None),
    (Q, "Ann saw it on the 20th.", "new number"),
    (Q, "Ann saw it with Carl and 3 friends.", "new name"),                             # the first reason counts
    ("Where did Ann live 4 years ago?", "Ann's home four years back", None),
    ("Where did Ann live four years ago?", "Ann's home 4 years back", None),
    ("Did Ann earn 1,000 dollars?", "Ann got 1000 of them", None),
    ("Is Ann's one-year-old dog ill?", "health of the 1-year-old pet of Ann", None),
    (Q, "in 2023 did Ann's team visit Rome when", "nearly the same"),                   # the same words
    (Q, "When did Ann's team visit Rome in 2023", "nearly the same"),
    (Q, "When did ANN'S team visit rome, in 2023, ever?", "nearly the same"),
    (Q, "", "empty"), (Q, "  \n", "empty"), (Q, "?!", "empty")])
def test_check(question, rewrite, why):
    assert s3.check(question, rewrite, PEOPLE) == why


def test_similarity_limit():
    a = "a" * 90 + "b" * 10
    assert s3.nearly_same(a, "a" * 90 + "c" * 10) and not s3.nearly_same(a, "a" * 89 + "c" * 11)


# ------------------------------------------------------------------ an invented world with real searches
def fake_model():
    def encode(texts):
        x = np.array([np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=1024) for t in texts])
        return x / np.linalg.norm(x, axis=1, keepdims=True)
    return encode, {"device": "invented"}


NAMES, WORDS = [("Ann", "Bob"), ("Cleo", "Dan"), ("Eve", "Finn")], [f"{a}{b}o" for a in "bdfgklmnprst" for b in ("ar", "el", "im", "un")]


class SmallWorld(h.World):
    """three conversations of 60 chunks and 20 questions; every question has two right chunks"""
    _data, scores = "invented", {"A0": {}, "A3": {}}

    def __init__(self):
        rng, encode = np.random.default_rng(7), fake_model()[0]
        say = lambda n: " ".join(rng.choice(WORDS, n))
        chunks = [{"conv": c, "dia_id": f"D1:{i}", "text": f"{NAMES[c][i % 2]}: {say(8)}"} for c in range(3) for i in range(60)]
        qs = [{"conv": c, "question": f"Did {NAMES[c][i % 2]} {say(4)}?"} for c in range(3) for i in range(20)]
        ids = lambda c: np.arange(60 * c, 60 * c + 60)
        S = [bench_data.Setting(f"conv{c + 1}", ids(c), list(range(20 * c, 20 * c + 20)),
                                {q: set(rng.choice(ids(c), 2, replace=False).tolist()) for q in range(20 * c, 20 * c + 20)}, {}) for c in range(3)]
        self.ds = bench_data.Dataset("invented", "", chunks, qs, encode([x["text"] for x in chunks]).astype(np.float32),
                                     encode([s3.PREFIX + x["question"] for x in qs]).astype(np.float32), {s3.ST: S}, (1,), 20, 50)
        self.gold = {q: g for s in S for q, g in s.gold.items()}
        self.qs, self.conv = list(range(60)), np.repeat([0, 1, 2], 20)
        self._base, self._snn, self._S0w = {}, {}, {}


def answer(w, q):
    """kept: everyday, statement2, keywords; statement is new only for odd questions; broader always has a new name"""
    a, *rest = w.text(q)[4:-1].split()
    return {"everyday": f"Is it so that {a} {WORDS[q % 48]} {rest[0]}", "statement": f"{a} {WORDS[-1 - q % 48]} or not" if q % 2 else w.text(q),
            "statement2": f"{a}: I {rest[1]} {WORDS[(q * 5) % 48]}", "broader": f"What of {a} and Zoe", "keywords": f"{a} {rest[2]} {WORDS[(q * 7) % 48]} {rest[3]}"}


def write_rewrites(w, prompt=None, skip=()):
    ok = lambda q: {"text": json.dumps(answer(w, q)), "finish": "stop"}
    bad = {"text": "{", "finish": "length"}
    rows = [{"head": {"prompt_sha256": prompt or s3.load(s3.FROZEN)[s3.PROMPT]}}, {"session": {}}]
    for q in w.qs:
        first, second = (bad, bad) if q == 0 else (bad, ok(q)) if q == 1 else (ok(q), None)
        rows += [] if q in skip else [{"id": q, "first": first, "first_problem": "cut off" if first is bad else None, "second": second, "second_problem": "cut off" if second is bad else None}]
    Path(s3.OUT, "out").mkdir(parents=True, exist_ok=True)
    Path(s3.OUT, "out/rewrites.jsonl").write_text("\n".join(map(json.dumps, rows + [{"batch": 0}])) + "\n", encoding="utf-8")


@pytest.fixture
def small(monkeypatch, tmp_path):
    monkeypatch.setattr(s3, "OUT", str(tmp_path / "step3"))
    monkeypatch.setattr(h, "RES", str(tmp_path))
    monkeypatch.setattr(h, "CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(s3, "FIRST_CHECK", str(tmp_path / "old_key.json"))
    monkeypatch.setattr(s3, "SRC", str(tmp_path / "src.json"))
    monkeypatch.setattr(s3, "JUDGED", 40)
    (tmp_path / "old_key.json").write_text(json.dumps({"leak": {str(n): q for n, q in enumerate(range(10, 24), 1)}, "meaning": {"1": [30, "everyday"]}}))
    w = SmallWorld()
    write_rewrites(w)
    write_source(w, {})
    return w


def write_source(w, say):
    """an invented LoCoMo file: the answers in `say`, otherwise a word that is in no rewrite"""
    data = [{"qa": [{"question": "x", "category": 5}] + [{"question": w.text(q), "category": 1, "evidence": ["D1:1"], "answer": say.get(q, "secretword")}
                                                         for q in range(20 * c, 20 * c + 20)]} for c in range(3)] + [{"qa": "never read"}]
    Path(s3.SRC).write_text(json.dumps(data))
    return data


def verdict(leaks, n=None):
    """the reviewer's file: {item: its kinds} leak, all others do not"""
    Path(s3.OUT, "judge").mkdir(parents=True, exist_ok=True)
    Path(s3.OUT, "judge/leak_verdict.json").write_text(json.dumps({"items": [
        {"n": i, "leak": "yes" if i in leaks else "no", "kinds": leaks.get(i, []), "why": ""} for i in range(1, (n or s3.JUDGED) + 1)]}))


def decided(leaks=()):
    verdict(dict(leaks))
    Path(s3.OUT, "decision.json").unlink(missing_ok=True)
    s3.decide()
    return s3.load(f"{s3.OUT}/decision.json")


FALL = {i: ["broader", "keywords"] for i in range(1, 6)}                                   # five questions, none in the first three kinds


def test_load_rewrites(small):
    rw, r = s3.load_rewrites(small)
    assert rw[0] == {} and list(rw[1]) == ["everyday", "statement", "statement2", "keywords"] and list(rw[2]) == ["everyday", "statement2", "keywords"]
    assert (r["first try used"], r["second try used"], r["invalid answers, no rewrites"]) == (58, 1, 1)
    assert r["kept"] == {"everyday": 59, "statement": 30, "statement2": 59, "broader": 0, "keywords": 59}
    assert r["dropped"] == {"everyday": {}, "statement": {"nearly the same": 29}, "statement2": {}, "broader": {"new name": 59}, "keywords": {}}
    assert rw[2]["everyday"] == answer(small, 2)["everyday"]


def test_load_rewrites_refuses(small):
    write_rewrites(small, prompt="other")
    with pytest.raises(SystemExit):
        s3.load_rewrites(small)
    write_rewrites(small, skip=(5,))
    with pytest.raises(SystemExit):
        s3.load_rewrites(small)


def test_judge(small):
    s3.judge(small)
    D, rw = Path(s3.OUT, "judge"), s3.load_rewrites(small)[0]
    A, B, key = (json.loads((D / f"{f}.json").read_text()) for f in ("leak_items", "meaning_items", "key"))
    assert [x["n"] for x in A] == list(range(1, 41)) and [x["n"] for x in B] == list(range(1, 101))
    assert set(A[0]) == {"n", "question", "rewrites"} and set(B[0]) == {"n", "question", "kind", "rewrite"}
    assert len(set(key["leak"].values())) == 40 and not {0, *range(10, 24)} & set(key["leak"].values()) and len(set(map(tuple, key["meaning"].values()))) == 100
    assert all(x["question"] == small.text(key["leak"][str(x["n"])]) and x["rewrites"] == rw[key["leak"][str(x["n"])]] for x in A)
    for x in B:
        q, k = key["meaning"][str(x["n"])]
        assert (x["question"], x["kind"], x["rewrite"]) == (small.text(q), k, rw[q][k])
    with pytest.raises(SystemExit):
        s3.judge(small)


def test_answer_words_and_marked_questions(small, capsys):
    """question 2 gets a word of its everyday rewrite in another form, 3 a word of the question, 5 a word of its keywords only"""
    say = {2: [answer(small, 2)["everyday"].split()[5] + "s"], 3: small.text(3).split()[2], 4: 1999, 5: answer(small, 5)["keywords"].split()[2]}
    data = write_source(small, say)
    s3.answer_words(small)
    out = s3.load(f"{s3.OUT}/answer_words.json")
    assert out["with a word of the answer that is not in the question"]["everyday"] >= 1 and out["questions with such a rewrite"] == 2
    with pytest.raises(SystemExit):
        s3.marked(small)                                                                  # nothing is decided yet
    decided()
    assert s3.marked(small) == {2, 5} and s3.load(f"{s3.OUT}/marked.json") == {"marked questions": 2, "of questions": 60, "questions": [2, 5]}
    decided(FALL)
    assert s3.marked(small) == {2}                                                        # keywords are not in use
    s3.answer_words(small)
    assert s3.load(f"{s3.OUT}/answer_words.json") == out                                  # always all kinds
    text = capsys.readouterr().out
    assert not any(x in text for x in ("secretword", say[2][0], say[5]))
    data[0]["qa"].pop()
    Path(s3.SRC).write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        s3.answer_words(small)


def test_decide(small, monkeypatch):
    monkeypatch.setattr(s3, "JUDGED", 80)
    word = lambda leaks: decided(leaks)["decision"]
    assert word({}) == word({i: ["statement"] for i in range(4)}) == word({i: ["statement2"] for i in range(77, 81)}) == "PASS"
    x = decided({**FALL, 6: ["everyday", "keywords"], 7: ["statement"], 8: ["statement2"], 80: ["everyday"]})
    assert (x["decision"], x["questions with a leak"], x["with a leak in everyday, statement or statement2"]) == ("FALLBACK", 9, 4)
    assert x["by kind"] == {"everyday": 2, "statement": 1, "statement2": 1, "broader": 5, "keywords": 6}
    assert word({i: ["everyday"] for i in range(1, 6)}) == "NOT TESTABLE"
    x = decided({**{i: [] for i in range(1, 5)}, 5: ["broader"]})                         # yes without kinds: every kind
    assert x["decision"] == "FALLBACK" and x["by kind"]["statement"] == 4 and x["by kind"]["broader"] == 5
    assert word({i: [] for i in range(1, 6)}) == "NOT TESTABLE"
    with pytest.raises(SystemExit):
        s3.decide()                                                                       # one time only


@pytest.mark.parametrize("change", [lambda V: V.pop(), lambda V: V.append(V[0]), lambda V: V[3].update(n=5), lambda V: V[3].update(leak="maybe"),
                                    lambda V: V[3].update(leak="yes", kinds=["first_person"]), lambda V: V[3].update(kinds=["broader"])])
def test_decide_refuses(small, change):
    verdict({})
    f = Path(s3.OUT, "judge/leak_verdict.json")
    V = json.loads(f.read_text())["items"]
    change(V)
    f.write_text(json.dumps({"items": V}))
    with pytest.raises(SystemExit):
        s3.decide()
    assert not Path(s3.OUT, "decision.json").exists()


def test_nothing_runs_without_a_good_decision(small):
    def refused():
        for f in (s3.embed, s3.ceiling, s3.rewrite_at_query, s3.export_pairs, s3.lists, s3.marked):
            with pytest.raises(SystemExit):
                f(small)
        assert not Path(s3.OUT, "emb").exists()
    refused()
    decided({i: [] for i in range(1, 6)})
    refused()                                                                             # NOT TESTABLE
    assert "keywords" in s3.load_rewrites(small, s3.KINDS)[0][1]
    decided()
    write_rewrites(small, skip=())
    with open(f"{s3.OUT}/out/rewrites.jsonl", "a") as f:
        f.write('{"batch": 1}\n')
    refused()                                                                             # other rewrites than the judged ones


def test_fallback_uses_three_kinds(small):
    decided(FALL)
    rw, r = s3.load_rewrites(small)
    assert {k for x in rw.values() for k in x} == {"everyday", "statement", "statement2"} and r["kept"]["keywords"] == 59
    s3.embed(small, fake_model)
    L = s3.lists(small)
    assert {k for _, _, k in L} == {"original", "everyday", "statement", "statement2"}
    s3.export_pairs(small)
    assert set(np.load(f"{s3.OUT}/pairs.npz")["kind"].tolist()) == {0, 1, 2, 3}
    Path(s3.OUT, "decision.json").unlink()                                                # the embeddings exist, but nothing is decided
    for f in (s3.lists, s3.ceiling, s3.rewrite_at_query, s3.export_pairs):
        with pytest.raises(SystemExit):
            f(small)


def test_prefix():
    assert f'"{s3.PREFIX}" + q' in open("Embed_modeles/embed_model.py", encoding="utf-8").read()


def test_embeddings_refusals(small):
    decided()
    rw = s3.load_rewrites(small)[0]
    with pytest.raises(SystemExit):
        s3.embeddings(rw)
    with pytest.raises(SystemExit):                                                       # another model: nothing but the check is embedded
        s3.embed(small, lambda: (lambda texts: fake_model()[0](texts)[:, ::-1], {}))
    assert not Path(s3.OUT, "emb/emb.f32").exists()


def test_embed_continues_and_belongs_to_its_rewrites(small):
    calls = []
    decided()

    def stops(n):
        def encode(texts):
            calls.append(len(texts))
            if len(calls) == n:
                raise KeyboardInterrupt
            return fake_model()[0](texts)
        return lambda: (encode, {})
    with pytest.raises(KeyboardInterrupt):
        s3.embed(small, stops(3))                                                         # 50 stored, 128 rewrites, stop
    s3.embed(small, stops(0))
    assert calls == [50, 128, 79, 79]
    rw = s3.load_rewrites(small)[0]
    E = s3.embeddings(rw)
    assert len(E) == 207 and np.allclose(E[7, "keywords"], fake_model()[0]([s3.PREFIX + rw[7]["keywords"]])[0], atol=1e-6)
    assert (s3.embedding(small, 7, "keywords") == E[7, "keywords"]).all()
    rw[7]["keywords"] += " more"
    with pytest.raises(SystemExit):
        s3.embeddings(rw)


def test_lists_and_all_later_steps(small, tmp_path):
    decided()
    write_source(small, {q: answer(small, q)["everyday"].split()[5] for q in (2, 30, 31)})
    s3.embed(small, fake_model)
    L, rw = s3.lists(small), s3.load_rewrites(small)[0]
    assert len(L) == 3 * (60 + 207) and set(L[1, 2, "keywords"]) == {"bm25", "dense", "snn", "merged"}
    E, ds, s = s3.embeddings(rw), small.ds, small.ds.settings[s3.ST][1]
    m = snn_for(ds, s, seed=2, **snn_kwargs(h.tuned()[s3.ST]))
    x = L[2, 27, "keywords"]
    assert x["snn"] == [c for c, _ in m.retrieve(rw[27]["keywords"], E[27, "keywords"], top_k=50)] and x["merged"] == h.merge((x["bm25"], x["dense"], x["snn"]), s3.ST)
    assert s3.lists(small) == L                                                           # from the cache
    broken = {**L, (3, 9, "original"): {**L[3, 9, "original"], "snn": L[3, 9, "original"]["snn"][::-1]}}
    with pytest.raises(AssertionError):
        s3.same_as_today(small, broken)

    out = s3.ceiling(small)
    assert out["missing"]["chunks per seed"][0] == sum(len(small.gold[q] - set(small.S0(s3.ST)[1, q][:20])) for q in small.qs)
    M = s3.marked(small)
    assert {2, 30, 31} <= M and out["without the marked questions"]["questions"] == 60 - len(M)
    r = s3.rewrite_at_query(small)["REWRITE-AT-QUERY"]
    T, stay = s3.query_tops(small, L), [q for q in small.qs if q not in M]
    score = lambda t, q: np.mean([len(small.gold[q] & set(t[k, q][:20])) / 2 for k in h.SEEDS])
    less, own = r["without the marked questions"], np.mean([score(T[r["chosen"][q // 20]], q) for q in stay])       # the same choice
    assert less["n_questions"] == len(stay) and abs(less["recall@20"]["REWRITE-AT-QUERY without marked"] - own) < 1e-12
    assert abs(less["recall@20"]["S0"] - np.mean([score(small.S0(s3.ST), q) for q in stay])) < 1e-12
    assert set(r["chosen"]) == {0, 1, 2} and set(r["chosen"].values()) <= {"x1", "R2"} and Path(r["final_ranking"]["file"]).parent == tmp_path

    small.scores = {"A0": {(5, c): 0.0 for c in range(60)}, "A3": {}}
    s3.export_pairs(small)
    z = np.load(f"{s3.OUT}/pairs.npz")
    P = list(zip(*(z[k].tolist() for k in ("q", "c", "kind", "fmt"))))
    T, J, want = s3.query_tops(small, L), s3.judged(small, L), set()
    for k in h.SEEDS:
        for q in small.qs:
            assert J[k, q][:20] == L[k, q, "original"]["merged"][:20] and set(L[k, q, "original"]["snn"][:10]) <= set(J[k, q])
            want |= {(q, c, i, 0) for i, kind in enumerate(s3.WORDINGS[:5]) if (k, q, kind) in L for c in J[k, q]}
            want |= {(q, c, 0, f) for c in J[k, q] + L[k, q, "original"]["merged"][:50] + T["x1"][k, q][:20] + T["R2"][k, q][:20] for f in (0, 1)}
            want |= {(q, c, 5, f) for c in (L[k, q, "keywords"]["merged"][:50] if q else []) for f in (0, 1)}
    assert len(set(P)) == len(P) and set(P) == {p for p in want if not (p[0] == 5 and p[2] == p[3] == 0)}


def test_kernels_are_the_features_of_the_association_layer(small):
    s, dot = small.ds.settings[s3.ST][2], lambda a, b: sum(v * b.get(f, 0) for f, v in a.items())
    XX, YY = s3.kernels(small, s, 3)
    m = snn_for(small.ds, s, seed=3, **snn_kwargs(h.tuned()[s3.ST]))
    a = FeatureAssociation(m, {c: small.ds.chunks[c]["text"] for c in s.chunk_ids.tolist()})
    x = {q: a.pre(small.text(q), m.encode_query(small.text(q), small.ds.Q[q])) for q in (41, 50)}
    assert abs(XX[1, 10] - dot(x[41], x[50])) < 1e-12 and XX.shape == (20, 20)
    assert abs(YY[3, 13] - dot(a.post(123), a.post(133))) < 1e-12 and YY.shape == (60, 60)


# ------------------------------------------------------------------ groups
def test_groups():
    text = [f"question {i}" for i in range(33)]
    text[7] = text[2]                                                                     # same text, same group
    text[20] = text[3]                                                                    # another conversation
    w = SimpleNamespace(qs=list(range(33)), conv=np.repeat([0, 1, 2], [13, 10, 10]), text=text.__getitem__)
    G = s3.groups(w)
    assert G == s3.groups(w) and list(G) != sorted(G) and set(G) == set(range(33)) and G[7] == G[2]
    assert sorted(Counter(G[q] for q in range(13, 23)).values()) == [2] * 5 and max(Counter(G[q] for q in range(13)).values()) <= 4
    rng = np.random.default_rng(0)
    rng.permutation(12)                                                                   # 12 different texts in the first conversation
    assert [G[13 + j] for j in rng.permutation(10)] == [0, 1, 2, 3, 4] * 2


# ------------------------------------------------------------------ ceiling, worked out by hand
FILL = list(range(20, 60))                                                                # wrong chunks


def hand_world():
    """right chunks 10-14. Missing today: 11 for question 1, 12 for 3 and for 4, 14 for 5"""
    text = {1: "Where does Ann hike?", 2: "Which hike was best?", 3: "Did Ann bake?", 4: "Is Ann a baker?", 5: "Ann hike again?", 6: "Ann hike pictures"}
    gold = {1: {10, 11}, 2: {11}, 3: {12}, 4: {12, 13}, 5: {10, 14}, 6: {14}}
    today = {1: [10], 2: [11], 3: [], 4: [13], 5: [10], 6: [14]}
    after = {1: [11], 3: [59, 12]}                                                        # today's next places 21, 22
    new = {(1, "everyday"): [11], (3, "statement"): [12], (3, "broader"): [12], (4, "statement2"): [12], (5, "keywords"): [14]}
    order = lambda first, then=(): (first + FILL)[:20] + list(then) + [c for c in (first + FILL)[20:] if c not in then]
    L = {(s, q, "original"): {"merged": order(today[q], after.get(q, ()))} for s in h.SEEDS for q in text}
    L.update({(s, q, k): {"merged": order(x)} for s in h.SEEDS for (q, k), x in new.items()})
    chunks = [10, 11, 12, 13, 14] + FILL
    w = SimpleNamespace(qs=list(text), conv=np.zeros(6, int), gold=gold, text=text.__getitem__, ds=SimpleNamespace(
        chunks=[{"conv": 0, "text": "Ann: hello"}], settings={s3.ST: [SimpleNamespace(name="one", chunk_ids=np.array(chunks), q_index=list(text))]}))
    return w, L, {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 4}


def hand_kernels(w, s, seed):
    """questions 1 and 5 are alike, and so are the chunks 10 and 14. In seed 3 twenty wrong chunks are more like 10"""
    XX, YY = np.eye(6), np.eye(45)
    XX[0, 4] = XX[4, 0] = YY[0, 4] = YY[4, 0] = .5
    YY[0, 5:25] = 2 if seed == 3 else 0
    return XX, YY


def test_collected():
    w, L, _ = hand_world()
    C = s3.collected(w, L)
    assert C[1, 3] == L[1, 3, "original"]["merged"][:20] + [12] and C[2, 5] == L[2, 5, "original"]["merged"][:20]      # keywords are not collected


def test_ceiling_by_hand(monkeypatch, tmp_path):
    w, L, G = hand_world()
    monkeypatch.setattr(s3, "lists", lambda w: L)
    monkeypatch.setattr(s3, "groups", lambda w: G)
    monkeypatch.setattr(s3, "kernels", hand_kernels)
    monkeypatch.setattr(s3, "marked", lambda w: {3, 6})
    monkeypatch.setattr(s3, "in_use", lambda: s3.KINDS)
    monkeypatch.setattr(s3, "OUT", str(tmp_path))
    F = s3.found(w, L, G, 1)
    assert F["missing"] == {(1, 11), (3, 12), (4, 12), (5, 14)}
    assert F["1 brought in by a rewrite"] == {(1, 11), (3, 12), (4, 12)} == F["2 of (1), also a right chunk of another question"]
    assert F["1 by everyday"] == {(1, 11)} and F["1 by statement"] == F["1 by broader"] == {(3, 12)} and F["1 by statement2"] == {(4, 12)}
    assert F["3 through words"] == {(1, 11), (3, 12), (4, 12)}                            # 5 and 6 share words, but are in one group
    assert F["3 through words, speakers' names not counted"] == {(1, 11)}                 # 3 and 4 share only "ann"
    assert F["3 through associations"] == {(5, 14)}
    assert F["3 with the top 20 of the original questions only"] == {(1, 11), (5, 14)} and F["3 only a rewrite makes it possible"] == {(3, 12), (4, 12)}
    assert F["S0's own next places, as many chunks as collected"] == {(1, 11)}            # 21 chunks: place 21, not 22
    w.gold[2] = {10}                                                                      # now nobody else needs 11
    assert s3.found(w, L, G, 1)["2 of (1), also a right chunk of another question"] == {(3, 12), (4, 12)}
    w.gold[2] = {11}
    out = s3.ceiling(w)
    assert out["decision"] == "GO ON" and out == json.loads((tmp_path / "ceiling.json").read_text())
    assert out["1 brought in by a rewrite"]["chunks"] == 3 and abs(out["1 brought in by a rewrite"]["gain"] - 2 / 6) < 1e-12
    x = out["3 usable for new questions"]                                                 # seed 3: 14 is only the 21st
    assert x["chunks per seed"] == [4, 4, 3] and np.allclose(x["gain per seed"], [2.5 / 6, 2.5 / 6, 2 / 6]) and abs(x["gain"] - 7 / 18) < 1e-12
    less = out["without the marked questions"]                                            # question 3 is gone, but still helps question 4
    assert less["questions"] == 4 and less["1 brought in by a rewrite"]["chunks"] == 2 and abs(less["1 brought in by a rewrite"]["gain"] - 1 / 4) < 1e-12
    assert less["3 usable for new questions"]["chunks per seed"] == [3, 3, 2] and w.qs == [1, 2, 3, 4, 5, 6]


def test_ceiling_decisions(monkeypatch, tmp_path):
    w, L, G = hand_world()
    for k, x in (("lists", lambda w: L), ("groups", lambda w: dict.fromkeys(w.qs, 0)), ("kernels", hand_kernels), ("OUT", str(tmp_path)),
                 ("marked", lambda w: set()), ("in_use", lambda: s3.KINDS)):
        monkeypatch.setattr(s3, k, x)
    assert s3.ceiling(w)["decision"] == "NO ROOM for new questions"                       # no question in another group
    monkeypatch.setattr(s3, "in_use", lambda: s3.KINDS[:3])
    assert s3.ceiling(w)["decision"] == "NO ROOM for new questions: Step 3 ends here, because the fallback has no second test"
    L = {k: x for k, x in L.items() if k[2] in ("original", "keywords")}
    assert s3.ceiling(w)["decision"] == "NO ROOM"


def test_strength_uses_the_mean_and_skips_zero():
    w = SimpleNamespace(gold={1: {10, 11}, 2: {12}, 3: {13}})
    s = SimpleNamespace(q_index=[1, 2, 3], chunk_ids=np.array(range(10, 14)))
    XX, YY = np.array([[1, 1, 0], [1, 1, .5], [0, .5, 1.]]), np.array([[1, 0, .2, 0], [0, 1, .4, 0], [.2, .4, 1, 0], [0, 0, 0, 1.]])
    G, have = {1: 0, 2: 1, 3: 2}, {1: [10, 11, 13], 2: [12, 13], 3: [10]}
    # question 1: only question 2 is like it, so chunk 12's likeness: 10 .2, 11 .4, 12 1, 13 0; question 2: the mean of 10 and 11
    assert s3.by_associations(w, s, (XX, YY), G, have) == {(1, 10), (1, 11), (1, 12), (2, 10), (2, 11), (2, 12), (3, 10), (3, 11), (3, 12)}


def test_two_right_chunks_do_not_count_double(monkeypatch):
    monkeypatch.setattr(s3, "DEPTH", 1)
    w, s = SimpleNamespace(gold={1: {10, 11}, 2: {12}, 3: {13}}), SimpleNamespace(q_index=[1, 2, 3], chunk_ids=np.array(range(10, 14)))
    XX = np.array([[1, 0, 1], [0, 1, .8], [1, .8, 1]])                                    # question 3: 10 and 11 get 1/2 each, 12 gets .8
    assert (3, 12) in s3.by_associations(w, s, (XX, np.eye(4)), {1: 0, 2: 1, 3: 2}, {1: [10, 11], 2: [12], 3: []})


# ------------------------------------------------------------------ REWRITE-AT-QUERY
def test_fourth_list_and_reserved_places(monkeypatch):
    monkeypatch.setattr(h, "frozen_R", lambda: 2)
    A, B, C = list(range(100, 150)), list(range(100, 150)), list(range(100, 150))
    o = {"bm25": A, "dense": B, "snn": C, "merged": A}
    L = {(s, 1, "original"): o for s in h.SEEDS}
    L.update({(s, 1, k): {"merged": x} for s in h.SEEDS for k, x in (("everyday", [7, 100] + list(range(200, 260))), ("broader", [100, 8]), ("keywords", [9]))})
    L.update({(s, 2, "original"): o for s in h.SEEDS})                                    # a question without rewrites
    T = s3.query_tops(SimpleNamespace(qs=[1, 2]), L)
    new = [100, 7, 8] + list(range(200, 247))                                             # 100: 1/62 + 1/61, 7: 1/61, 8: 1/62, 200: 1/63; cut to 50
    score = Counter()
    for l in (A, B, C, new):
        score.update({c: 1 / (61 + i) for i, c in enumerate(l)})
    assert T["x1"][1, 1] == sorted(score, key=lambda c: -score[c]) and T["R2"][1, 1][:20] == A[:18] + [7, 8]
    assert T["x1"][1, 2] == T["R2"][1, 2] == T["equal"][1, 2] == A
    e = Counter()
    for l in (A, new[1:2] + [100] + list(range(200, 248)), [100, 8]):
        e.update({c: 1 / (61 + i) for i, c in enumerate(l)})
    assert T["equal"][3, 1] == sorted(e, key=lambda c: -e[c]) and 9 not in T["equal"][3, 1]


def test_a_gain_that_disappears(monkeypatch):
    """100 questions, today finds nothing"""
    class W(h.World):
        def __init__(self):
            self.qs, self.conv, self.gold = list(range(100)), np.arange(100) % 3, {q: {1} for q in range(100)}
        base = lambda self, st, n=50: {q: ([2], [2]) for q in self.qs}
        snn = lambda self, st: {(s, q): [2] for s in h.SEEDS for q in range(100)}
        scores = {f: {(q, c): 0.0 for q in range(100) for c in (1, 2)} for f in ("A0", "A3")}
    w = W()
    monkeypatch.setattr(h, "write_missing", lambda name, pairs: None)

    def run(good, gone):
        tops = {(s, q): [1, 2] if q in good else [2] for s in h.SEEDS for q in w.qs}
        x = s3.both(w, s3.without(w, gone), tops, "X", None)
        return x["gain disappears without the marked questions"], x["verdict"]
    assert run({5, 6}, {5, 6}) == (True, s3.GONE) == run(set(range(20)), set(range(20)))
    assert run({5}, {6})[0] is False and run({5}, {6})[1] != s3.GONE                      # 1 of 100, 1 of 99
    assert run(set(range(20)), {0, 1})[0] is False and run(set(), {1}) == (False, "NO GAIN SHOWN")
    assert len(w.qs) == 100


def test_frozen_files_are_unchanged(monkeypatch, tmp_path):
    s3.rules()
    (tmp_path / "F.json").write_text(json.dumps({"docs/ideas/PRE_3.md": "0"}))
    monkeypatch.setattr(s3, "FROZEN", str(tmp_path / "F.json"))
    with pytest.raises(SystemExit):
        s3.rules()
