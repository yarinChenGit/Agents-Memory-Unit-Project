"""Tests of Step 1 on invented answers and fields; no GPU, no model, about half a minute:
   PYTHONHASHSEED=1 python -m pytest hybrid_memory/ideas/test_step1.py -q"""
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

os.chdir(Path(__file__).resolve().parents[2])
os.environ.setdefault("PYTHONHASHSEED", "1")
sys.dont_write_bytecode = True                                                 # nothing extra in the bundle

from hybrid_memory.hybrid_benchmark import snn_kwargs                         # noqa: E402
from hybrid_memory.ideas import embed_fields, harness as h, multi_rep as mr, step1, step1_fields as sf   # noqa: E402
from hybrid_memory.retrievers import snn_for                                  # noqa: E402

BUNDLE = Path(step1.BUNDLE)
GOOD = {"who": ["Ann"], "event": "Ann moved.", "cause": "", "result": "", "time": "", "relations": [], "evidence": "I moved"}


# ------------------------------------------------------------------ extract.py, with an invented LLM
def load_extract(folder):
    spec = importlib.util.spec_from_file_location("extract_under_test", folder / "extract.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def ex(tmp_path):
    """a copy of the real bundle"""
    shutil.copytree(BUNDLE, tmp_path / "bundle", ignore=shutil.ignore_patterns("__pycache__"))
    return load_extract(tmp_path / "bundle")


class FakeLLM:
    """answer(message, second try) -> text or (text, finish reason)"""
    def __init__(self, answer=lambda m, second: json.dumps(GOOD), stop_at_call=None, gpu="fake"):
        self.answer, self.stop, self.calls, self.gpu, self.loads = answer, stop_at_call, [], gpu, 0

    def load(self, sessions):
        self.loads += 1
        return self.chat, {"gpu": self.gpu}

    def chat(self, ms, sampling):
        if len(self.calls) == self.stop:
            raise KeyboardInterrupt
        self.calls.append((len(ms), dict(sampling)))
        out = []
        for m in ms:
            a = self.answer(m, "seed" in sampling)
            text, finish = a if isinstance(a, tuple) else (a, "stop")
            out.append({"text": text, "finish": finish, "prompt_tokens": 10, "output_tokens": 5})
        return out


def read(out, step):
    L = [json.loads(x) for x in open(out / f"{step}.jsonl", encoding="utf-8")]
    return [x for x in L if "id" in x], L


def test_good_answers(ex, tmp_path):
    f = FakeLLM()
    ex.run("pilot1", tmp_path / "o", load=f.load)
    rows, L = read(tmp_path / "o", "pilot1")
    order = json.load(open(BUNDLE / "order.json"))
    assert [r["id"] for r in rows] == order[:60] and f.calls == [(60, {"temperature": 0.0, "max_tokens": 500})]
    assert all(r["first"]["text"] == json.dumps(GOOD) and r["second"] is None and r["first_problem"] is None for r in rows)
    rep = json.load(open(tmp_path / "o/pilot1_report.json"))
    assert rep["second_try"]["asked"] == 0 and rep["output_tokens"] == 300 and rep["sessions"][0]["gpu"] == "fake"
    ex.run("pilot1", tmp_path / "o", load=f.load)                              # finished: nothing is loaded or changed
    assert f.loads == 1 and read(tmp_path / "o", "pilot1")[1] == L
    ex.run("pilot2", tmp_path / "o", load=f.load)
    assert [r["id"] for r in read(tmp_path / "o", "pilot2")[0]] == order[60:120]


def test_bad_answers_are_asked_once_more(ex, tmp_path):
    order = json.load(open(BUNDLE / "order.json"))
    text = {x["id"]: ex.user_message(x) for x in json.load(open(BUNDLE / "chunks.json", encoding="utf-8"))}
    kind = {text[order[0]]: "around", text[order[1]]: "never", text[order[2]]: "cut", text[order[3]]: "list", text[order[4]]: "spaces"}
    good = json.dumps(GOOD)

    def answer(m, second):
        k = kind.get(m[-1]["content"])
        if k == "around":
            return good if second else f"Here it is:\n```json\n{good}\n```"
        if k == "never":
            return '{"who": ["Ann"'
        if k == "cut":
            return (good, "length")
        if k == "list":
            return good if second else "[]"
        return f"\n {good} \n" if k == "spaces" else good
    f = FakeLLM(answer)
    ex.run("pilot1", tmp_path, load=f.load)
    r = read(tmp_path, "pilot1")[0]
    assert f.calls[1] == (4, {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 1, "max_tokens": 500}) and len(f.calls) == 2
    assert [x["first_problem"] for x in r[:6]] == ["invalid JSON", "invalid JSON", "cut off", "invalid JSON", None, None]
    assert [x["second_problem"] for x in r[:4]] == [None, "invalid JSON", "cut off", None]
    assert r[0]["first"]["text"].startswith("Here it is") and r[0]["second"]["text"] == good   # both raw answers are kept
    rep = json.load(open(tmp_path / "pilot1_report.json"))
    assert rep["first_try"] == {"cut off": 1, "invalid JSON": 3} and rep["second_try"] == {"asked": 4, "cut off": 1, "invalid JSON": 1}


def test_stopped_and_continued(ex, tmp_path):
    say = lambda m, second: json.dumps({**GOOD, "event": m[-1]["content"][-30:]})
    whole = FakeLLM(say)
    ex.run("full", tmp_path / "whole", load=whole.load)
    assert [n for n, _ in whole.calls] == [128] * 11 + [43]
    with pytest.raises(KeyboardInterrupt):
        ex.run("full", tmp_path / "o", load=FakeLLM(say, stop_at_call=1).load)
    assert len(read(tmp_path / "o", "full")[0]) == 128 and not (tmp_path / "o/full_report.json").exists()
    p = tmp_path / "o/full.jsonl"
    p.write_bytes(p.read_bytes() + (tmp_path / "whole/full.jsonl").read_bytes().splitlines(keepends=True)[140] + b'{"id": 5, "fir')   # half a batch
    with pytest.raises(SystemExit, match="REFUSED"):                           # not on another machine
        ex.run("full", tmp_path / "o", load=lambda s: (_ for _ in ()).throw(SystemExit("REFUSED")) if s[0]["gpu"] != "T4" else None)
    rest = FakeLLM(say)
    ex.run("full", tmp_path / "o", load=rest.load)
    assert [n for n, _ in rest.calls] == [128] * 10 + [43]
    a, b = read(tmp_path / "o", "full")[0], read(tmp_path / "whole", "full")[0]
    assert a == b and len(a) == 1451
    assert [s["started_at_batch"] for s in json.load(open(tmp_path / "o/full_report.json"))["sessions"]] == [0, 1]


def test_changed_files_are_refused(ex, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        ex.run("full", tmp_path / "o", load=FakeLLM(stop_at_call=1).load)
    before = (tmp_path / "o/full.jsonl").read_bytes()
    p2 = tmp_path / "prompt2.json"
    p2.write_text(json.dumps({**json.load(open(BUNDLE / "prompt.json", encoding="utf-8")), "system": "other"}))
    f = FakeLLM()
    with pytest.raises(SystemExit, match="another prompt"):
        ex.run("full", tmp_path / "o", str(p2), load=f.load)
    ex.run("pilot2", tmp_path / "o", str(p2), load=f.load)                     # a new step may use a new prompt
    assert json.load(open(tmp_path / "o/pilot2_report.json"))["prompt_sha256"] == ex.sha(p2)
    q = tmp_path / "bundle/order.json"
    q.write_text(q.read_text() + " ")
    with pytest.raises(SystemExit, match="order.json changed"):
        ex.run("full", tmp_path / "o", load=f.load)
    assert f.loads == 1 and (tmp_path / "o/full.jsonl").read_bytes() == before


def test_bundle_is_the_frozen_one():
    text, p = step1.rules(), json.load(open(BUNDLE / "prompt.json", encoding="utf-8"))
    assert f"```\n{p['system']}\n```" in text and all(f"```\n{e['user']}\n\n{e['assistant']}\n```" in text for e in p["examples"])
    e, C = load_extract(BUNDLE), json.load(open(BUNDLE / "chunks.json", encoding="utf-8"))
    x = {"date": "Thursday, 4 March 2021", "speakers": ["Tomas", "Ingrid"], "prev": "Ingrid: You look tired. What happened?",
         "text": p["examples"][0]["user"].split("\nMessage: ")[1]}
    assert e.user_message(x) == p["examples"][0]["user"]
    assert [m["role"] for m in e.messages(x, p)] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    assert C == step1.tuning_chunks() and [c["id"] for c in C] == list(range(1451))
    assert json.load(open(BUNDLE / "order.json")) == np.random.default_rng(1).permutation(1451).tolist()
    assert all(set(c) == {"id", "date", "speakers", "prev", "text"} for c in C)
    qs = [q["question"] for q in json.load(open("work/questions.json", encoding="utf-8"))]
    everything = "".join(open(BUNDLE / f, encoding="utf-8").read() for f in os.listdir(BUNDLE) if f.endswith((".json", ".py")))
    assert not [q for q in qs if json.dumps(q, ensure_ascii=False)[1:-1] in everything]
    sums = dict(reversed(l.split()) for l in re.search(r"<<'SUMS'\n(.*?)\nSUMS", open("lambda_genq/step1_job.sh").read(), re.S)[1].split("\n"))
    man = json.load(open(BUNDLE / "manifest.json"))["files"]
    assert sums == {**man, "manifest.json": step1.sha(BUNDLE / "manifest.json")} and all(step1.sha(BUNDLE / f) == h for f, h in man.items())


def test_no_carriage_returns():
    files = [*BUNDLE.glob("*.*"), Path("lambda_genq/step1_job.sh"), *(Path("hybrid_memory/ideas") / f"{m}.py" for m in ("step1", "step1_fields", "test_step1", "multi_rep", "embed_fields"))]
    assert not [f for f in files if b"\r" in f.read_bytes()]


# ------------------------------------------------------------------ the automatic checks
X = {"id": 0, "date": "Monday, 8 May 2023", "speakers": ["Tomas", "Ingrid"], "prev": "Ingrid: Is Aunt Rosa\u2019s caf\u00e9 open? I may go in June.",
     "text": "Tomas: Yes! My sister's friend went yesterday, it\u2019s self-care for the River Otters fans, we'll see"}


def cleaned(x=X, **answer):
    c = sf.clean({**{f: [] if f in ("who", "relations") else "" for f in (*mr.FIELDS, "relations", "evidence")}, **answer}, x)
    return c["fields"], [(e["field"], e["kind"]) for e in c["emptied"]], [n["kind"] for n in c["notes"]]


def test_evidence():
    ok = lambda ev: cleaned(evidence=ev)[0]["evidence"] == ev
    assert ok("My sister's friend went yesterday") and ok("my sister\u2019s friend went yesterday,") and ok("IT'S SELF CARE") and ok("its self-care")
    assert ok("Is Aunt Rosa's caf\u00e9 open?")                                   # from the previous turn
    assert cleaned(evidence="My friend went, it's self-care")[2] == ["words in order, but not one unbroken quote"]
    for bad in ("friend sister's my", "Aunt Rosa's friend", "My sister's friends went", "riend went yester"):   # wrong order, two sources, other word, half words
        assert cleaned(evidence=bad)[1] == [("evidence", "not in the text")], bad


def test_who():
    f, e, n = cleaned(who=["Tomas", "Tomas's sister", "Ingrid", "Aunt Rosa"])
    assert f["who"] == ["Tomas's sister", "Aunt Rosa"] and not e and n == ["only a speaker, left out"]
    assert cleaned(who=["Tomas and Ingrid", "Ingrid's"])[:2] == ({**cleaned()[0]}, [])
    f, e, _ = cleaned(who=["Tomas's sister", "Tomas's brother"])                # a word of its own, but not in the text
    assert f["who"] == [] and e == [("who", "a person without support")]
    assert cleaned(who=["the plumber"])[1] == [("who", "a person without support")]   # "the" is in the text, the plumber is not
    assert cleaned(who="Aunt Rosa")[1] == cleaned(who=[3])[1] == [("who", "wrong type")]


def test_names_in_sentences():
    ok = lambda s, x=X: cleaned(x, event=s)[0]["event"] == s
    assert ok("Zebulon's word comes first and is not checked.") and ok("Tomas\u2019s sister likes the River Otters.") and ok("Ingrid may ask Rosa on Monday, 8 May.")
    f, e, _ = cleaned(cause="They saw Otters in Quito.", result="He met Otters.")
    assert f["cause"] == "" and f["result"] == "He met Otters." and e == [("cause", "a name that is not in the text")]
    june = {**X, "date": "Thursday, 1 June 2023", "prev": None}
    assert not ok("It was in May.", {**june, "text": "Tomas: It may rain."}) and ok("It was in May.", {**june, "text": "Tomas: In May it rained."})
    assert ok("It was in January.", {**june, "text": "Tomas: in january"}) and not ok("Ann saw LGBTQ art.") and not ok("Then he saw Spider-Man.")


def test_time():
    past, future = {**X, "text": "Tomas: It rained.", "prev": None}, {**X, "text": "Tomas: I'll go", "prev": None}
    kind = lambda t, x=past: (cleaned(x, time=t)[1] or [(0, None)])[0][1]
    assert [kind(t) for t in ("2023-05-08", "2023-05", "2023", "2022-12-31", "2024-02-29")] == [None] * 4 + ["after the session"]
    assert [kind(t) for t in ("2023-05-09", "2023-06", "2024")] == ["after the session"] * 3 and [kind(t, future) for t in ("2023-05-09", "2023-06", "2024")] == [None] * 3
    assert [kind(t, future) for t in ("2023-02-30", "2023-13", "2023-5-8", "May 2023", "2023-05-08T10", "0000", "08-05-2023")] == ["not a date"] * 7
    says = lambda t, prev=None: kind("2023-06", {**X, "text": t, "prev": prev}) is None
    assert all(map(says, ("B: We're going  to go", "B: I can\u2019t wait", "B: my plans", "B: Will you?", "B: looking forward to it", "B: this weekend", "B: Later!")))
    assert not any(map(says, ("B: a planet", "B: I went this week", "B: willing", "B: I cannot", "B: nextdoor")))
    assert says("B: yes", "A: tomorrow?")                                      # the previous turn counts
    assert [sf.in_words(t) for t in ("2023-01-19", "2023-05-08", "2023-01", "2023")] == ["19 January 2023", "8 May 2023", "January 2023", "2023"]


def test_whole_chunk():
    c = sf.clean({"who": ["Aunt Rosa", "Tomas", "Tomas's sister"], "event": " Rosa sang. ", "cause": None, "time": "2023-04", "relations": [{"a": 1}], "evidence": 5}, X)
    assert c["neurons"] == {"who": "Aunt Rosa, Tomas's sister", "event": "Rosa sang.", "time": "April 2023"} and c["fields"]["relations"] == [{"a": 1}]
    assert [(e["field"], e["kind"]) for e in c["emptied"]] == [("cause", "key is missing"), ("result", "key is missing"), ("evidence", "wrong type")]
    assert sf.joined(c["neurons"]) == "Aunt Rosa, Tomas's sister. Rosa sang. April 2023." and sf.clean(None, X)["neurons"] == {} == sf.clean({}, X)["neurons"]
    assert sf.around("Sure:\n{\"a\": 1} ok") and not sf.around("{\"a\": ") and not sf.around("none")


@pytest.fixture
def folder(tmp_path, monkeypatch, ex):
    monkeypatch.setattr(step1, "OUT", str(tmp_path))
    say = {0: "{", 1: json.dumps({**GOOD, "event": "", "who": ["zzz"]}), 2: json.dumps({**GOOD, "who": [], "event": "", "time": "2020"})}
    pos = {ex.user_message(x): k for k, x in enumerate(json.load(open(BUNDLE / "chunks.json", encoding="utf-8")))}
    order = json.load(open(BUNDLE / "order.json"))
    ex.run("pilot1", tmp_path / "out", load=FakeLLM(lambda m, second: say.get(order.index(pos[m[-1]["content"]]), json.dumps({**GOOD, "who": []}))).load)
    step1.check("pilot1")
    return tmp_path


def test_check_judge_verdict(folder, capsys):
    F = step1.load(folder / "fields_pilot1.json")
    n = F["counts"]
    assert n["answers"]["asked twice"] == n["answers"]["no usable answer: all fields empty"] == 1 and n["emptied"]["who"] == {"a person without support": 1}
    assert n["chunks with NO extra field"]["chunks"] == 2 and n["chunks with only a who or time field"]["chunks"] == 1 and n["chunks with the field filled"]["event"] == 57
    assert F["frozen_prompt"] and F["chunks"][0]["raw"] == {"first": "{", "second": "{"}
    step1.judge("pilot1")
    md, J = open(folder / "judge_pilot1.md", encoding="utf-8").read(), step1.load(folder / "judge_pilot1.json")
    assert md.count("\n## ") == 40 == len(J["messages"]) and "raw" not in J["messages"][0] and [m["id"] for m in J["messages"]] == json.load(open(BUNDLE / "order.json"))[:40]
    qs = [q["question"] for q in json.load(open("work/questions.json", encoding="utf-8")) if len(q["question"]) > 25]
    assert not [q for q in qs if q in md]

    def says(wrong_fields, wrong_messages):
        A = step1.load(folder / "answers_pilot1_empty.json")
        k = 0
        for i, a in enumerate(A):
            a["message"] = i >= wrong_messages
            for f in a["fields"]:
                a["fields"][f] = k >= wrong_fields
                k += 1
        assert k == 38
        step1.write(str(folder / "a.json"), A)
        step1.verdict("pilot1", str(folder / "a.json"))
        return step1.load(folder / "verdict_pilot1.json")["passed"]
    assert says(3, 8) and not says(4, 8) and not says(3, 9)                    # 35/38 = 92.1%, 34/38 = 89.5%; 32 and 31 messages
    with pytest.raises(SystemExit):
        step1.need_quality(F["prompt_sha256"])
    assert says(0, 0)
    step1.need_quality(F["prompt_sha256"])
    with pytest.raises(SystemExit):
        step1.need_quality("another prompt")


def test_embedding_continues(tmp_path):
    T = [f"text {i}" for i in range(300)]
    step1.write(str(tmp_path / "texts.json"), {"texts": T})
    calls = []

    def load(stop=None):
        def encode(texts):
            if len(calls) == stop:
                raise KeyboardInterrupt
            calls.append(len(texts))
            return np.array([[float(t.split()[1])] * 1024 for t in texts])
        return encode, {"device": "none"}
    with pytest.raises(KeyboardInterrupt):
        embed_fields.main(str(tmp_path), lambda: load(1))
    with open(tmp_path / "emb.f32", "ab") as f:
        f.write(b"half a block")
    embed_fields.main(str(tmp_path), load)
    embed_fields.main(str(tmp_path), None)                                     # finished: no model is loaded
    E = np.fromfile(tmp_path / "emb.f32", np.float32).reshape(300, 1024)
    assert (E == np.arange(300)[:, None]).all() and calls == [128, 128, 44]
    step1.write(str(tmp_path / "texts.json"), {"texts": T[:-1]})
    with pytest.raises(SystemExit, match="REFUSED"):
        embed_fields.main(str(tmp_path), load)


# ------------------------------------------------------------------ IDEA and PLAIN
def test_gate_and_dates():
    g = lambda q, gate=True: mr.gains(q, .5, gate)
    low = {"who": .5, "event": .5, "cause": .5, "result": .5}
    assert g("What did Ann buy?") == low and g("Why, who and when in May 2023?", False) == {**low, "time": .5}
    assert g("Why did she go?") == {**low, "cause": 1, "result": 1} and g("WHOSE dog?") == {**low, "who": 1} == g("Who's there?") == g("With whom?")
    assert g("When did Ann move?") == low and g("How  long was it in June?") == {**low, "time": 1} == g("When, in 1999?")      # time only with a date
    assert g("How is the whole whenever?") == low
    assert all(map(mr.has_date, ("In May?", "2023?", "Since 1987", "May's end"))) and not any(map(mr.has_date, ("may I?", "march on", "1823?", "12023", "Mayor", "Monday")))


IDS = {"event": np.array([1, 3]), "cause": np.array([0, 1, 4])}
SMALL = {"full": np.array([1, .5, .2, 0, .1]), "event": np.array([.4, 1]), "cause": np.array([1, .7, .62])}


def test_worked_out_by_hand():
    """theta 0.3, tau 0.02: a neuron with input x fires at 0.02 ln(x / (x - 0.3))"""
    t = lambda x: .02 * np.log(x / (x - .3))
    both = lambda G, k=50: (mr.fire(SMALL, IDS, G, .3, .02, k), [c for c, _ in mr.rank_plain(SMALL, IDS, G, .3, k)])
    a, p = both({"event": 0, "cause": 0})
    assert [c for c, _ in a] == p == [0, 1]                                    # chunk 2: 0.2 is below the threshold
    a, p = both({"event": .5})                                                 # event: chunk 1 gets 0.2 (its full text has 0.5), chunk 3 gets 0.5
    assert [c for c, _ in a] == p == [0, 1, 3] and np.allclose([x for _, x in a], [t(1), t(.5), t(.5)])   # 1 and 3 tie: smaller number first
    a, p = both({"event": .75, "cause": .5})                                   # chunk 3: 0.75; chunk 1: best of 0.5, 0.3, 0.35; chunk 4: 0.31
    assert [c for c, _ in a] == p == [0, 3, 1, 4] and np.allclose([x for _, x in a], [t(1), t(.75), t(.5), t(.31)])
    a, p = both({"event": .75, "cause": 1.}, 3)                                # chunk 1 now 0.7, chunk 4 0.62; only three chunks are read
    assert [c for c, _ in a] == p == [0, 3, 1]


def test_readout_counts_chunks():
    n = 60
    ids, x = {f: np.arange(n) for f in ("who", "event")}, np.linspace(1, .8, n)
    r = mr.fire({"full": x, "who": x, "event": x[::-1]}, ids, {"who": 1., "event": 1.}, .3, .02)
    assert len(r) == 50 == len({c for c, _ in r}) and r[:2] == [(0, r[0][1]), (59, r[0][1])]


@pytest.fixture(scope="module")
def world():
    os.environ["PYTHONHASHSEED"] = "1"
    return h.World()


def invented_fields(w, s, seed=5):
    """field embeddings = mixtures of two chunks of the memory"""
    r, out, X = np.random.default_rng(seed), {}, w.ds.X
    for f, share in zip(mr.FIELDS, (.2, .7, .3, .2, .3)):
        ids = np.sort(r.choice(s.chunk_ids, int(share * len(s.chunk_ids)), replace=False))
        E = X[r.choice(s.chunk_ids, len(ids))] + X[r.choice(s.chunk_ids, len(ids))]
        out[f] = (ids, E / np.linalg.norm(E, axis=1, keepdims=True))
    return out


def snn(w, s, seed):
    return snn_for(w.ds, s, seed=seed, **snn_kwargs(h.tuned()["per_conversation"]))


def test_gain_zero_is_today(world):
    w, today, n = world, world.snn("per_conversation"), 0
    for s in w.ds.settings["per_conversation"]:
        F = invented_fields(w, s)
        for seed in h.SEEDS:
            m = snn(w, s, seed)
            big = mr.MultiRepSNN(m, F)
            for q in s.q_index:
                a = big.retrieve(w.text(q), w.ds.Q[q], mr.gains(w.text(q), 0.0))
                assert a == m.retrieve(w.text(q), w.ds.Q[q], top_k=50) and [c for c, _ in a] == today[seed, q]
                n += 1
    assert n == 383 * 3


def test_against_slow_code_from_the_rules(world):
    """sections 4 and 5 written once more, one neuron at a time"""
    w = world
    s = w.ds.settings["per_conversation"][1]
    m, F, X = snn(w, s, 2), invented_fields(w, s), w.ds.X.astype(float)
    big, mu = mr.MultiRepSNN(m, F), X[s.chunk_ids].mean(0)
    plain = mr.MultiRepPlain(s.chunk_ids, w.ds.X[s.chunk_ids], F)
    neurons = [("full", int(c), X[c]) for c in s.chunk_ids] + [(f, int(c), e.astype(float)) for f, (ids, E) in F.items() for c, e in zip(ids, E)]
    unit = lambda e: (e - mu) / np.linalg.norm(e - mu)

    def code(e):
        a = m._proj @ unit(e)
        k = np.argsort(-a)[:m.pop_k]
        return dict(zip(k.tolist(), (np.maximum(a[k], 0) / a[k].max()).tolist()))
    codes = [code(e) for *_, e in neurons]
    dated = [q for q in s.q_index if mr.has_date(w.text(q))][:4]
    for q in s.q_index[:6] + dated:
        e, G = w.ds.Q[q].astype(float), {"full": 1.0, **mr.gains(w.text(q), .75, True)}
        assert ("time" in G) == (q in dated or mr.has_date(w.text(q)))
        cq = code(e)
        for how, slow in (("IDEA", [sum(v * cq.get(k, 0) for k, v in c.items()) for c in codes]), ("PLAIN", [max(0., float(unit(x) @ unit(e))) for *_, x in neurons])):
            top = {f: max(v for (g, *_), v in zip(neurons, slow) if g == f) for f in ("full", *F)}
            best = {}
            for (f, c, _), v in zip(neurons, slow):
                if f in G:
                    best[c] = max(best.get(c, 0), G[f] * v / (top[f] or 1))
            want = sorted((c for c in best if best[c] > .3), key=lambda c: (-round(best[c], 9), c))[:50]
            got = big.retrieve(w.text(q), e, G) if how == "IDEA" else mr.rank_plain(plain.currents(w.text(q), e), plain.ids, {f: g for f, g in G.items() if f != "full"}, .3)
            assert [c for c, _ in got] == want, (how, q)


def test_ranks():
    ids, x = np.array([2, 5, 7, 9]), np.array([.5, .9, .5, -.1])
    assert [step1.ranks(ids, x, c) for c in (2, 5, 7, 9, 3)] == [2, 1, 3, 4, None]


def test_order_of_settings():
    assert list(step1.SETTINGS_12.values()) == [(.5, False), (.5, True), (.75, False), (.75, True), (1.0, False), (1.0, True)] and h.frozen_R() == 2
