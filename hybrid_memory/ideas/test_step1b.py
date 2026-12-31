"""Tests of Step 1B on invented answers, events and right chunks; no GPU, no model, about a minute and a half:
   PYTHONHASHSEED=1 python -m pytest hybrid_memory/ideas/test_step1b.py -q"""
import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.chdir(Path(__file__).resolve().parents[2])
os.environ.setdefault("PYTHONHASHSEED", "1")
sys.dont_write_bytecode = True                                                 # nothing extra in the bundle

from hybrid_memory.ideas import harness as h, multi_rep as mr, step1, step1b as b   # noqa: E402

BUNDLE = Path(b.BUNDLE)
CHUNKS = {x["id"]: x for x in json.load(open(BUNDLE / "chunks.json", encoding="utf-8"))}
ORDER = json.load(open(BUNDLE / "order.json"))
STAGE = dict(zip(("no event", "no match", "silent", "below 20", "merge", "found"), b.STAGES))


# ------------------------------------------------------------------ an invented LLM and an invented embedding model
def extract():
    spec = importlib.util.spec_from_file_location("extract_under_test", BUNDLE / "extract.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def invented(c):
    """an answer: every third chunk has no event; the event is made of words of the chunk"""
    x = CHUNKS[c]
    writer, message = x["text"].split(": ", 1)
    if c % 3 == 0:
        return {"evidence": "", "event": "", "who": [], "relations": []}
    w = [v.lower() for v in message.split() if v.isalpha() and v.lower() not in ("may", "march")][:6]
    return {"evidence": " ".join(message.split()[:3]), "event": f"{writer} told about {' '.join(w)} number{c}.", "who": [writer], "relations": []}


def answers(folder, step, answer=invented, wrong=()):
    """step.jsonl and its report, written by the bundle's own extract.py. wrong: chunks whose answer is never valid"""
    e = extract()
    number = {e.user_message(x): c for c, x in CHUNKS.items()}

    def chat(ms, sampling):
        ids = [number[m[-1]["content"]] for m in ms]
        return [{"text": "{" if c in wrong else json.dumps(answer(c)), "finish": "stop", "prompt_tokens": 10, "output_tokens": 5} for c in ids]
    for f in (f"{step}.jsonl", f"{step}_report.json"):
        (folder / "out" / f).unlink(missing_ok=True)
    e.run(step, str(folder / "out"), load=lambda sessions: (chat, {"gpu": "invented"}))


def invented_model(X, shift=0.0):
    """stored chunks get their stored embedding, every other text a random mixture of three chunks that depends on the text only"""
    stored = {x["text"]: c for c, x in reversed(list(CHUNKS.items()))}

    def encode(texts):
        out = []
        for t in texts:
            r = np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:12], 16))
            v = X[stored[t]] + shift * X[0] if t in stored else X[r.choice(1451, 3)].sum(0)
            out.append(v / np.linalg.norm(v))
        return np.array(out, np.float32)
    return lambda: (encode, {"device": "invented"})


@pytest.fixture(scope="module")
def X():
    return np.fromfile("work/emb.f32", np.float32).reshape(-1, 1024)[:1451]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "OUT", str(tmp_path))
    monkeypatch.setattr(b, "TRIAL", True)
    monkeypatch.setattr(h, "write_missing", h.write_missing)
    return tmp_path


def fill(folder, wrong_fields=0, wrong_messages=0):
    """a reviewer's file with this many "no" """
    A, k = b.load(folder / "answers_pilot_empty.json"), 0
    for i, a in enumerate(A):
        a["message"] = i >= wrong_messages
        for f in a["fields"]:
            a["fields"][f] = k >= wrong_fields
            k += 1
    b.write(str(folder / "a.json"), A)
    return k


def passed_pilot(folder):
    answers(folder, "pilot")
    b.check("pilot")
    b.judge("pilot")
    fill(folder)
    b.verdict("pilot", str(folder / "a.json"))


def prepared(folder, X):
    passed_pilot(folder)
    answers(folder, "full")
    b.check("full")
    b.embed(invented_model(X))


# ------------------------------------------------------------------ rules and bundle
def test_frozen_rules_and_order(monkeypatch):
    F = b.load(b.FROZEN)
    assert b.rules() == (F[b.PRE], F[b.PROMPT]) and b.sha(b.PROMPT) == b.sha(BUNDLE / "prompt.json") == F[b.PROMPT]
    assert ORDER == b.load(f"{step1.BUNDLE}/order.json") and b.sha(BUNDLE / "chunks.json") == b.sha(f"{step1.BUNDLE}/chunks.json")
    assert b.step_ids("pilot") == ORDER[120:180] and len(set(ORDER[120:180]) - set(ORDER[:120])) == 60 and b.step_ids("full") == ORDER
    e, old = extract(), importlib.util.spec_from_file_location("old", f"{step1.BUNDLE}/extract.py")
    m = importlib.util.module_from_spec(old)
    old.loader.exec_module(m)
    assert (e.REPO, e.REV, e.FIRST, e.SECOND, e.BATCH) == (m.REPO, m.REV, m.FIRST, m.SECOND, m.BATCH)
    for wrong in (b.PRE, b.PROMPT, f"{b.BUNDLE}/chunks.json"):
        with monkeypatch.context() as mp:
            mp.setattr(b, "sha", lambda f, sha=b.sha: "0" if f == wrong else sha(f))
            with pytest.raises(SystemExit, match="STOP"):
                b.rules()


def test_no_carriage_returns():
    assert not [f for f in ("step1b", "test_step1b") if b"\r" in Path(f"hybrid_memory/ideas/{f}.py").read_bytes()]


# ------------------------------------------------------------------ automatic checks
X0 = {"id": 0, "date": "Monday, 8 May 2023", "speakers": ["Tomas", "Ingrid"], "prev": "Ingrid: Is Aunt Rosa\u2019s caf\u00e9 open?", "text": "Tomas: Yes! My sister's friend went yesterday"}


def test_checks():
    c = b.clean({"evidence": "My sister's friend went", "event": " Tomas's sister went. ", "who": ["Tomas", "Aunt Rosa"], "relations": [{"a": 1}]}, X0)
    assert c["texts"] == {"event": "Tomas's sister went.", "who": "Aunt Rosa"} and not c["emptied"] and [n["kind"] for n in c["notes"]] == ["only a speaker, left out"]
    assert set(c["fields"]) == {"event", "who", "evidence", "relations"} and c["fields"]["relations"] == [{"a": 1}]
    kinds = lambda a: [(e["field"], e["kind"]) for e in b.clean(a, X0)["emptied"]]
    good = {"evidence": "", "event": "", "who": [], "relations": []}
    assert kinds(good) == [] == kinds({}) == kinds(None)                       # no word about cause, result and time
    assert kinds({**good, "event": "Then Zebulon sang.", "who": ["Quentin"], "evidence": "he sang"}) == [("who", "a person without support"), ("event", "a name that is not in the text"), ("evidence", "not in the text")]
    assert kinds({"event": "Tomas sang."}) == [("who", "key is missing"), ("relations", "key is missing"), ("evidence", "key is missing")] and kinds({**good, "event": 3}) == [("event", "wrong type")]
    c = b.clean({**good, "cause": "Zebulon", "time": "yesterday"}, X0)          # not asked for: dropped, not an error
    assert not c["texts"] and not c["emptied"] and [(n["field"], n["kind"]) for n in c["notes"]] == [("cause", "not asked for, ignored"), ("time", "not asked for, ignored")]
    y = {k: b.sf.clean({**good, "cause": "", "result": "", "time": "", "event": "Rosa sang."}, X0)[k] for k in ("emptied", "notes")}
    assert {k: b.clean({**good, "event": "Rosa sang."}, X0)[k] for k in y} == y


def test_check_judge_verdict(folder, capsys):
    ids = ORDER[120:160]
    # exactly 40 filled fields in the 40 messages: 39 events and one other person (the first message has no usable answer)
    who = next(c for c in ids[1:] if any(v.islower() and len(v) > 5 and v.isalpha() for v in CHUNKS[c]["text"].split()))
    extra = lambda c: [next(v for v in CHUNKS[c]["text"].split() if v.islower() and len(v) > 5 and v.isalpha())] if c == who else []
    answers(folder, "pilot", lambda c: {"evidence": "", "event": "Somebody did it." if c in ids or c == ORDER[179] else "", "who": extra(c), "relations": []}, wrong=(ids[0], ORDER[170]))
    capsys.readouterr()
    b.check("pilot")
    F = b.load(folder / "fields_pilot.json")
    n = F["counts"]
    assert json.loads(capsys.readouterr().out) == n and n["chunks"] == 60 and [c["id"] for c in F["chunks"]] == ORDER[120:180]
    assert n["answers"]["unusable answer: all fields empty"] == n["answers"]["asked twice"] == 2 and F["chunks"][0]["raw"] == {"first": "{", "second": "{"}
    assert n["chunks with the field filled"] == {"event": 40, "who": 1, "evidence": 0, "relations": 0} and n["filled fields (event and who)"] == 41
    assert n["chunks WITHOUT an event"]["chunks"] == 20 == n["chunks without any field (event, who)"]["chunks"]

    b.judge("pilot")
    md, J, A = (folder / "judge_pilot.md").read_text(encoding="utf-8"), b.load(folder / "judge_pilot.json"), b.load(folder / "answers_pilot_empty.json")
    assert [x["id"] for x in J["messages"]] == ids == [a["id"] for a in A] and md.count("\n## ") == 40 and "raw" not in J["messages"][0]
    head, body = md.split("\n## ", 1)
    assert not [w for w in ("cause", "result", "relation", "`time`") if w in head] and "(event, who)" in head and "evidence" not in head
    assert body.count("| event |") == body.count("| who |") == body.count("| evidence |") == body.count("- Previous message: ") == body.count("- Date: ") == 40 and "| cause" not in body
    keep = [x for x in step1.JUDGE.split("\n") if not any(w in x for w in ("cause", "relation", "`time`"))]
    assert [x for x in b.judge_text().split("\n") if "(event, who)" not in x and x] == [x for x in keep if x]            # nothing else changed
    qs = [q["question"] for q in json.load(open("work/questions.json", encoding="utf-8")) if len(q["question"]) > 25]
    assert not [q for q in qs if q in md]

    def says(wrong_fields, wrong_messages):
        (folder / "verdict_pilot.json").unlink(missing_ok=True)
        assert fill(folder, wrong_fields, wrong_messages) == 40
        b.verdict("pilot", str(folder / "a.json"))
        return b.load(folder / "verdict_pilot.json")["passed"]
    assert says(4, 8) and not says(5, 8) and not says(4, 9) and says(0, 0)     # 36 of 40 = exactly 90%, 35 = 87.5%; exactly 32 messages, 31
    b.need_quality()
    b.verdict("pilot", str(folder / "a.json"))                                 # the same file again: fine
    fill(folder, 1)
    with pytest.raises(SystemExit, match="one try"):
        b.verdict("pilot", str(folder / "a.json"))
    A = b.load(folder / "answers_pilot_empty.json")
    b.write(str(folder / "a.json"), A)
    with pytest.raises(SystemExit, match="an answer is missing"):
        b.verdict("pilot", str(folder / "a.json"))
    b.write(str(folder / "fields_pilot.json"), {**F, "answers_sha256": "0"})
    for f in (lambda: b.judge("pilot"), lambda: b.verdict("pilot", str(folder / "a.json"))):
        with pytest.raises(SystemExit, match="does not belong to"):
            f()
    b.write(str(folder / "fields_pilot.json"), {**F, "counts": {}})
    fill(folder)
    with pytest.raises(SystemExit, match="fields changed"):
        b.verdict("pilot", str(folder / "a.json"))


# ------------------------------------------------------------------ refusals
def test_refusals(folder, X, monkeypatch):
    monkeypatch.setattr(b, "World", lambda: pytest.fail("nothing may be loaded"))
    no = lambda f, *a, say: pytest.raises(SystemExit, f, *a).match(say)
    no(b.check, "pilot", say="is missing")
    for f in (b.judge, lambda s: b.verdict(s, "x")):
        no(f, "full", say="only the pilot")
    for f in (b.embed, b.ceiling, b.run, b.extras, lambda: b.check("full")):
        no(f, say="has not passed the quality check")
    answers(folder, "pilot")
    b.check("pilot")
    b.judge("pilot")
    fill(folder, 0, 9)                                                         # 31 messages: failed
    b.verdict("pilot", str(folder / "a.json"))
    answers(folder, "full")
    for f in (b.embed, b.ceiling, b.run, b.extras, lambda: b.check("full")):
        no(f, say="has not passed the quality check")
    (folder / "verdict_pilot.json").unlink()
    passed_pilot(folder)
    no(b.embed, say="run `check full`")
    p = folder / "out/full.jsonl"
    whole = p.read_bytes()
    p.write_bytes(whole[:-200])                                                # half an answer file
    no(b.check, "full", say="broken line|not a complete")
    p.write_bytes(b"\n".join(whole.split(b"\n")[:-2]) + b"\n")
    no(b.check, "full", say="not a complete")
    p.write_bytes(whole.replace(b"told about", b"told abuot", 1))
    no(b.check, "full", say="its report")
    p.write_bytes(whole)
    b.check("full")
    for f in (b.ceiling, b.run, b.extras):
        no(f, say="run `embed`")
    no(lambda: b.embed(invented_model(X, shift=.1)), say="not the same embeddings")
    no(b.ceiling, say="run `embed`")
    for f in ("emb.f32", "emb.json"):
        (folder / "embed" / f).unlink()
    b.embed(invented_model(X))
    b.embed(lambda: pytest.fail("finished: the model may not be loaded again"))
    F, ck = b.load(folder / "fields_full.json"), b.load(folder / "embed/check.json")
    good = {**{k: F[k] for k in ("rules_sha256", "answers_sha256")}, "embeddings_sha256": ck["embeddings_sha256"], "ceiling": .02, "decision": "GO ON"}
    put = lambda **x: b.write(str(folder / "ceiling.json"), {**good, **x})
    for f in (b.run, b.extras):
        (folder / "ceiling.json").unlink(missing_ok=True)
        no(f, say="no ceiling check")
        for x in ({"ceiling": .0199}, {"decision": "NO ROOM"}):
            put(**x)
            no(f, say="NO ROOM")
        for k in ("rules_sha256", "answers_sha256", "embeddings_sha256"):
            put(**{k: "0"})
            no(f, say="other rules")
    put()
    b.need_room()
    no(b.extras, say="run `run` first")
    monkeypatch.setattr(b, "load", lambda p, load=b.load: {**load(p), b.PRE: "0"} if p == b.FROZEN else load(p))
    for f in (lambda: b.check("pilot"), lambda: b.judge("pilot"), lambda: b.verdict("pilot", "x"), b.embed, b.ceiling, b.run, b.extras):
        no(f, say="not the frozen file")


# ------------------------------------------------------------------ embedding
def test_texts_and_embedding(folder, X):
    prepared(folder, X)
    F, T = b.load(folder / "fields_full.json"), b.load(folder / "embed/texts.json")
    E = [(c["id"], c["texts"]["event"]) for c in F["chunks"] if "event" in c["texts"]]
    assert 900 < len(E) < 968 and F["counts"]["chunks WITHOUT an event"]["chunks"] == 1451 - len(E)
    assert T["texts"][:50] == [CHUNKS[c]["text"] for c in T["stored_chunks_for_the_check"]] and T["texts"][50:] == [e for _, e in E] + [f"{CHUNKS[c]['text']}\n{e}" for c, e in E]
    ck = b.load(folder / "embed/check.json")
    assert ck["ok"] and ck["lowest cosine of 50 stored chunks"] > .9999


# ------------------------------------------------------------------ IDEA and PLAIN by hand
IDS, HAND = {"event": np.array([1, 3, 4])}, {"full": np.array([1, .5, .2, 0, .1]), "event": np.array([.4, 1, .62])}


def test_one_event_neuron_by_hand():
    """theta 0.3, tau 0.02: a neuron with input x fires at 0.02 ln(x / (x - 0.3)). Events: chunk 1 (.4), 3 (1), 4 (.62)."""
    t = lambda x: .02 * np.log(x / (x - .3))

    def both(g, k=50):
        G = mr.gains("Who, why and when in May 2023?", g, False, b.ONE)
        assert G == {"event": g}                                               # no gate and no date rule
        a, p = mr.fire(HAND, IDS, G, .3, .02, k), mr.rank_plain(HAND, IDS, G, .3, k)
        assert [c for c, _ in a] == [c for c, _ in p]
        return [c for c, _ in a], [x for _, x in a], [x for _, x in p]
    c, x, y = both(0.0)
    assert c == [0, 1] and np.allclose(x, [t(1), t(.5)]) and y == [1, .5]      # chunk 2: .2 is below the threshold
    c, x, y = both(.5)                                                         # events: .2, .5, .31. Chunk 1 keeps .5 and ties with 3: smaller number first
    assert c == [0, 1, 3, 4] and np.allclose(x, [t(1), t(.5), t(.5), t(.31)]) and np.allclose(y, [1, .5, .5, .31])
    c, x, y = both(.75)                                                        # events: .3, .75, .465
    assert c == [0, 3, 1, 4] and np.allclose(x, [t(1), t(.75), t(.5), t(.465)]) and np.allclose(y, [1, .75, .5, .465])
    c, x, y = both(1.0)                                                        # events: .4, 1, .62: chunk 3 fires together with chunk 0
    assert c == [0, 3, 4, 1] and np.allclose(x, [t(1), t(1), t(.62), t(.5)]) and both(1.0, 3)[0] == [0, 3, 4]


# ------------------------------------------------------------------ ceiling by hand
def test_ceiling_by_hand():
    """one memory of 30 chunks in the plane: the mean is 0, chunk i lies at the angle 12 i degrees; 25 chunks have an event at the same
    angle as the chunk. Question 7 at 0 degrees: chunk 1 is 2nd, 28 (event at 336 degrees) 5th ... Question 8 at 180 degrees."""
    angle = lambda d: np.array([np.cos(np.radians(d)), np.sin(np.radians(d))])
    E, ids = np.array([angle(12 * i) for i in range(30)]), np.array([i for i in range(30) if i not in (3, 9, 15, 21, 27)])
    s = SimpleNamespace(name="m", chunk_ids=np.arange(30), q_index=[7, 8])
    w = SimpleNamespace(ds=SimpleNamespace(X=E, Q={7: angle(1), 8: angle(181)}), gold={7: {1, 14, 3}, 8: {28}}, qs=[7, 8])
    st = SimpleNamespace(memories=[s], event={i: "x" if i in ids else None for i in range(30)}, emb={"m": {"event": (ids, E[ids]), "joined": (ids, E[ids[::-1]])}}, w=w)
    st.plain = lambda s, which: b.Step1B.plain(st, s, which)
    miss = [(7, 1, 3), (7, 14, 2), (7, 3, 3), (8, 28, 3)]
    c = b.ceiling_numbers(w, st, miss)
    # question 7, distance in degrees: chunk 0 1, 1 11, 29 13, 2 23, 28 25 ... chunk 14 167: only 16 (169) and 14's far side are behind it
    far = lambda q, i: min((12 * i - q) % 360, (q - 12 * i) % 360)
    rank = lambda q, c: 1 + sum(far(q, i) < far(q, c) for i in ids.tolist())
    assert [r["rank by the event"] for r in c["chunks"]] == [2, rank(1, 14), None, rank(181, 28)] and rank(1, 14) > 20 and rank(181, 28) > 20
    assert c["ceiling"] == pytest.approx(1 / 3 / 2) and c["decision"] == "GO ON" and (c["missing right chunks"], c["of them without an event"], c["in the top 20 by the event"], c["with an event, not in the top 20 by it"]) == (4, 1, 1, 2)
    # with two questions every swap gives each the ranks of the other one: chunk 1 is far from 181 degrees, chunks 14 and 28 are lucky
    assert rank(181, 1) > 20 and rank(181, 14) <= 20 and rank(1, 28) <= 20
    assert c["luck (mean of 200 swaps)"] == pytest.approx({"chunks": 2, "gain": (2 / 3 / 3 + 1) / 2}) and c["luck, 95% of the swaps"]["chunks"] == [2, 2]
    assert c["ceiling if every chunk counted for all three seeds"] == pytest.approx(1 / 6)
    c = b.ceiling_numbers(w, st, [(7, 14, 2), (7, 3, 3)])
    assert c["ceiling"] == 0 and c["decision"] == "NO ROOM"
    w.qs = [7, 8] * 25                                                         # 1 / 3 / 50 = .0067; with 16.67 questions it would be .02
    assert b.ceiling_numbers(w, st, miss)["decision"] == "NO ROOM"
    w.gold[7], w.qs = {1}, list(range(50))                                     # exactly .02
    assert b.ceiling_numbers(w, st, [(7, 1, 3)])["ceiling"] == .02 and b.ceiling_numbers(w, st, [(7, 1, 3)])["decision"] == "GO ON"


# ------------------------------------------------------------------ the real memories, invented events
@pytest.fixture(scope="module")
def w():
    """the real memories and questions; the right chunks are INVENTED"""
    os.environ["PYTHONHASHSEED"] = "1"
    w, rng = h.World(), np.random.default_rng(7)
    s0 = w.S0(b.ST)
    w.gold = {q: set(rng.choice(s0[1, q][:60], rng.integers(1, 4), replace=False).tolist()) for q in w.qs}
    return w


def invented_events(w, seed=5):
    r, emb, X = np.random.default_rng(seed), {}, w.ds.X
    for s in w.ds.settings[b.ST]:
        ids = np.sort(r.choice(s.chunk_ids, int(.7 * len(s.chunk_ids)), replace=False))
        mix = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
        E = mix(X[r.choice(s.chunk_ids, len(ids))] + X[r.choice(s.chunk_ids, len(ids))])
        emb[s.name] = {"event": (ids, E), "joined": (ids, mix(X[ids] + E))}
    return emb


@pytest.fixture(scope="module")
def st(w):
    return b.Step1B.__new__(b.Step1B).setup(w, invented_events(w))


def test_gain_zero_and_no_events_are_today(w, st):
    today = w.snn(b.ST)
    assert st.lists("IDEA", 0.0) == today and len(today) == 1149
    assert st.joined_lists(empty=True) == today != st.joined_lists()
    none = b.Step1B.__new__(b.Step1B).setup(w, {s.name: {k: (np.zeros(0, np.int64), np.zeros((0, 1024), np.float32)) for k in ("event", "joined")} for s in st.memories})
    assert none.lists("IDEA", 1.0) == today == none.joined_lists() and none.lists("PLAIN", 1.0) == st.lists("PLAIN", 0.0)


def test_joined_changes_only_the_neurons_with_an_event(w, st):
    s = w.ds.settings[b.ST][1]
    m, (ids, E) = st.snn(s, 2), st.emb[s.name]["joined"]
    before = m._W["population"].copy()
    j = b.rewire(m, s.chunk_ids, w.ds.X[s.chunk_ids], ids, E)
    assert (m._W["population"] != before).nnz == 0 and m._W["population"] is not j._W["population"]                        # today's SNN is left alone
    changed = np.unique((m._W["population"] != j._W["population"]).nonzero()[1])
    assert changed.tolist() == ids.tolist() and all((m._W[g] != j._W[g]).nnz == 0 for g in ("entity", "concept", "word"))
    assert (j.theta, j.tau, j.gains, j.pop_k) == (m.theta, m.tau, m.gains, m.pop_k) and j._proj is m._proj
    # the old mean, that of the full chunks: worked out once more, one neuron at a time
    mu = w.ds.X[s.chunk_ids].astype(float).mean(0)
    new_mean = np.where(np.isin(s.chunk_ids, ids)[:, None], 0, w.ds.X[s.chunk_ids].astype(float)).sum(0)
    assert np.array_equal(j._mean, mu) and np.abs((new_mean + E.sum(0)) / len(s.chunk_ids) - mu).max() > 1e-4               # another mean would be another one
    for c, e in list(zip(ids, E))[::40]:
        x = e.astype(float) - mu
        a = m._proj @ (x / np.linalg.norm(x))
        top = np.argsort(-a)[:m.pop_k]
        want = np.zeros(m.n_pop)
        want[top] = np.maximum(a[top], 0) / a[top].max() / m.pop_k
        assert np.allclose(j._W["population"][:, c].toarray().ravel(), want, atol=1e-8)


def test_against_slow_code_from_the_rules(w, st):
    """section 4 written once more, one neuron at a time"""
    s, X = w.ds.settings[b.ST][1], w.ds.X.astype(float)
    mu, (ids, E), (_, EJ) = X[s.chunk_ids].mean(0), st.emb[s.name]["event"], st.emb[s.name]["joined"]
    m, unit = st.snn(s, 2), lambda e: (e - mu) / np.linalg.norm(e - mu)

    def code(e):
        a = m._proj @ unit(e)
        k = np.argsort(-a)[:m.pop_k]
        v = np.zeros(m.n_pop)
        v[k] = np.maximum(a[k], 0) / a[k].max()
        return v
    full, event = {int(c): code(X[c]) for c in s.chunk_ids}, {int(c): code(e.astype(float)) for c, e in zip(ids, E)}
    both = {**full, **{int(c): code(e.astype(float)) for c, e in zip(ids, EJ)}}
    first = lambda v: sorted((c for c in v if v[c] > .3), key=lambda c: (-round(v[c], 9), c))[:50]
    share = lambda v: {c: x / max(v.values()) for c, x in v.items()}
    J = st.joined_lists()
    for g in (.5, 1.0):
        I, P = st.lists("IDEA", g), st.lists("PLAIN", g)
        for q in s.q_index[:8]:
            e = w.ds.Q[q].astype(float)
            cq = code(e)
            a, x = (share({c: float(v @ cq) for c, v in F.items()}) for F in (full, event))
            assert I[2, q] == first({c: max(a[c], g * x.get(c, 0)) for c in a})
            a, x = share({int(c): max(0., unit(X[c]) @ unit(e)) for c in s.chunk_ids}), share({int(c): max(0., unit(v.astype(float)) @ unit(e)) for c, v in zip(ids, E)})
            assert P[2, q] == first({c: max(a[c], g * x.get(c, 0)) for c in a}) == P[1, q]
            assert J[2, q] == first(share({c: float(v @ cq) for c, v in both.items()}))


# ------------------------------------------------------------------ extra checks
def test_stages():
    f = b.stage
    assert f("e", 3, True, 4, 20) == f(None, None, False, None, 1) == STAGE["found"]
    assert f(None, None, False, 5, 21) == STAGE["no event"] and f("e", 21, True, 5, None) == STAGE["no match"]
    assert f("e", 20, False, 30, 30) == STAGE["silent"] and f("e", 20, True, 21, 21) == f("e", 1, True, None, None) == STAGE["below 20"] and f("e", 20, True, 20, 21) == STAGE["merge"]
    m = lambda *x: b.middle([STAGE[y] for y in x])
    assert m("found", "merge", "found") == STAGE["found"] and m("silent", "found", "silent") == STAGE["silent"] and m("found", "merge", "silent") == STAGE["merge"]


def test_new_words():
    x = {"speakers": ["Tomas", "Ingrid"], "prev": "Ingrid: Did your brother like the opera?", "text": "Tomas: He preferred it. I'll go too, Friday's fine"}
    n = b.new_words(x, "Tomas's brother prefers opera, Ingrid saw Friday.")
    assert n == {"tomas": b.SOURCES[0], "ingrid": b.SOURCES[1], "brother": b.SOURCES[2], "opera": b.SOURCES[2], "prefers": b.SOURCES[3], "saw": b.SOURCES[4]}
    assert b.new_words(x, "He preferred it.") == {} and b.new_words({**x, "prev": None}, "The opera.") == {"the": b.SOURCES[4], "opera": b.SOURCES[4]}


def test_whole_step_twice(w, folder, X):
    """every command after the pilot, on invented answers, embeddings and right chunks, two times"""
    prepared(folder, X)
    first = {}
    for _ in (1, 2):
        for f in ("pilot", "full"):
            b.check(f)
        b.judge("pilot")
        b.verdict("pilot", str(folder / "a.json"))
        b.embed(None)
        c = b.ceiling(w)
        if c["decision"] == "NO ROOM":
            b.write(str(folder / "ceiling.json"), {**c, "decision": "GO ON", "ceiling": .5})
        r, e = b.run(w), b.extras(w)
        files = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file() and p.name != "seconds.json"}
        assert not [k for k, v in files.items() if b"\r" in v and not k.endswith("f32")]
        first = first or files
    assert files == first and {"ceiling.json", "result.json", "per_question.json", "extras.json", "missing_chunks.json", "missing_chunks.csv"} <= set(files)

    st, miss = b.Step1B(w), b.missing_chunks(w, w.S0(b.ST))
    assert len(miss) == c["missing right chunks"] == len(c["chunks"]) > 50 and c["of them without an event"] == sum(st.event[y] is None for _, y, _ in miss)
    P = {s.name: st.plain(s) for s in st.memories}
    for y in c["chunks"]:                                                      # ranks once more, by sorting
        p = P[st.of[y["q"]].name]
        cos = p.cosines(w.ds.Q[y["q"]])["event"]
        order = [int(p.ids["event"][i]) for i in np.lexsort((p.ids["event"], -cos))]
        assert y["rank by the event"] == (order.index(y["chunk"]) + 1 if y["event"] else None)
    # the 6 settings of IDEA and PLAIN in the frozen order, and JOINED's 2
    six = [[f"gain {g}", o] for g in (.5, .75, 1.0) for o in ("x1", "R2")]
    assert [x[:2] for x in r["IDEA"]["recall@20_all_settings"]] == six == [x[:2] for x in r["PLAIN"]["recall@20_all_settings"]] and [x[:2] for x in r["JOINED"]["recall@20_all_settings"]] == [["no gain", "x1"], ["no gain", "R2"]]
    # recall once more, from the file with every question
    per = json.loads(files["per_question.json"])
    rec = {k: np.array([np.mean([len(set(x["right"]) & set(x[k]["merged top 20"][s])) / len(x["right"]) for s in "123"]) for x in per.values()]) for k in ("S0", *b.SYSTEMS)}
    for k in b.SYSTEMS:
        assert rec[k].mean() == pytest.approx(r[k]["recall@20"][k]) and rec["S0"].mean() == pytest.approx(r[k]["recall@20"]["S0"])
        assert all(x[k]["setting"] == r[k]["chosen"][x["conversation"]] for x in per.values())
        d = e["(e) what changed"][k]["merged top 20 (three seeds together)"]
        assert d["right chunks that came in"] == sum(r[k]["new_finds"]["chunks_per_seed"]) and d["right chunks that went out"] == sum(r[k]["losses"]["chunks_per_seed"])
        assert d["right chunks that came in"] + d["wrong chunks that came in"] == d["right chunks that went out"] + d["wrong chunks that went out"] > 0
    assert r["IDEA_vs_JOINED"]["gain"] == pytest.approx((rec["IDEA"] - rec["JOINED"]).mean()) and r["IDEA_vs_PLAIN"]["gain"] == pytest.approx((rec["IDEA"] - rec["PLAIN"]).mean())
    a = e["(a) questions with one and with two or more right chunks"]["IDEA against S0"]
    assert a["one right chunk"]["questions"] + a["two or more"]["questions"] == 383 and a["all"]["gain"] == pytest.approx(r["IDEA"]["vs_S0"]["gain"])
    assert sum(x["questions"] for x in e["(b) by question type"].values()) == 383
    # every missing chunk is in exactly one stage; "no event" and "found" once more from the files
    s, rows = e["(c) where the missing right chunks are lost, IDEA"], json.loads(files["missing_chunks.json"])
    n = s["first stage that failed"]
    assert sum(n.values()) == s["missing today"] == len(miss) and all(sum(x.values()) == len(miss) for x in s["by seed"])
    found = {(int(q), y) for q, x in per.items() for y in x["right"] if sum(y in x["IDEA"]["merged top 20"][z] for z in "123") >= 2}
    assert n[STAGE["found"]] == sum((q, y) in found for q, y, _ in miss) and n[STAGE["no event"]] == sum(st.event[y] is None and (q, y) not in found for q, y, _ in miss)
    assert {(x["q"], x["chunk"]) for x in rows} >= {(q, y) for q, y, _ in miss} and all((x["change"] == "found") == (x["stage in IDEA"] == STAGE["found"]) for x in rows)
    table = list(csv.DictReader(files["missing_chunks.csv"].decode().splitlines(keepends=True)))
    assert len(table) == len(rows) and [int(x["chunk"]) for x in table] == [x["chunk"] for x in rows] and "own list" in " ".join(table[0])
    assert e["(d) how much of the event is new"]["events"] == sum(v is not None for v in st.event.values())


def test_hit_at_1_only_if_the_rule_asks(w, st, folder, monkeypatch):
    """invented right chunks that IDEA brings in: IDEA passes so far, the pairs without a score are written into this step's folder; and a planted loss: they are not"""
    monkeypatch.setattr(b, "need_room", lambda: None)
    st.sha = {}
    monkeypatch.setattr(b, "Step1B", lambda w: st)
    s0, L = w.S0(b.ST), w.merged(b.ST, st.lists("IDEA", 1.0), ("R", 2))
    gold = {}
    for q in w.qs:
        new = [c for c in L[1, q][:20] if all(c not in s0[s, q][:20] for s in h.SEEDS)]
        gold[q] = {new[0]} if new else {s0[1, q][0]}
    monkeypatch.setattr(w, "gold", gold)
    monkeypatch.setattr(w, "_S0w", {})
    r = b.run(w)
    assert r["hit@1 and recall@5 needed by the rule"] and r["IDEA"]["vs_S0"]["gain"] > .2 and r["IDEA"]["verdict"].startswith("PASSED so far") and set(map(tuple, r["IDEA"]["chosen"].values())) == {("gain 1.0", "R2")}
    f = folder / "missing_pairs_IDEA_per_conversation.csv"
    assert f.exists() and r["IDEA"]["final_ranking"]["missing_pairs"] == len(f.read_text().splitlines()) - 1
    monkeypatch.setattr(w, "gold", {q: {s0[1, q][19]} for q in w.qs})
    monkeypatch.setattr(w, "_S0w", {})
    r = b.run(w)
    assert not r["hit@1 and recall@5 needed by the rule"] and r["IDEA"]["final_ranking"] == "not needed by the rule" and not list(folder.glob("missing_pairs*"))
