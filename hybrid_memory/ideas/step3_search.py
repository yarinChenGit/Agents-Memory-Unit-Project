"""
Step 3 of the SNN ideas, the search part: rewritten questions, before any learning. Second try.
Frozen rules: docs/ideas/PRE_3.md, results/ideas/step3/CLARIFICATIONS.md and docs/ideas/PRE_3_TRY2.md (the newest counts).
The LLM's answers are expected in results/ideas/step3/try2/out/rewrites.jsonl, results go to results/ideas/step3/try2/.

    PYTHONHASHSEED=1 python -m hybrid_memory.ideas.step3_search COMMAND

    check      the automatic check of the rewrites, counts per kind -> check.json
    judge      the items for the reviewer -> judge/leak_items.json, meaning_items.json, key.json (one time only)
    answers    how many rewrites hold a word of the LoCoMo answer; counts only -> answer_words.json
    decide     the reviewer's judge/leak_verdict.json against the limits -> decision.json (one time only)
               The commands below need it, and use only the kinds it allows.
    embed      the kept rewrites, embedded as questions (continues if stopped) -> emb/
    ceiling    PRE_3 section 3, with and without the marked questions -> ceiling.json, marked.json
    query      REWRITE-AT-QUERY, no learning, with and without the marked questions -> rewrite_at_query.json, marked.json
    export     the question-chunk pairs for the teacher job -> pairs.npz

How unclear points of the rules were read is written at the code, marked READ AS.
"""
from __future__ import annotations

import copy
import difflib
import functools
import hashlib
import json
import os
import re
import sys
from collections import Counter

import numpy as np
from scipy import sparse

from ..assoc_layer import FeatureAssociation
from ..bm25 import light_stem
from ..context_text import SRC
from ..fusion import rrf
from ..hybrid_benchmark import snn_kwargs
from ..retrievers import bm25_for, dense_for, snn_for
from ..snn_memory import content_words
from . import embed_fields
from . import harness as h
from . import step1_fields as sf
from .harness import CONVS, DEPTH, N_EACH, SEEDS, World, save_json
from .multi_rep import MONTHS

KINDS = ("everyday", "statement", "statement2", "broader", "keywords")
LEARN_KINDS = KINDS[:4]                                            # rewrite 5 is only asked in the second test
WORDINGS = ("original",) + KINDS
ST, OUT, FROZEN = "per_conversation", "results/ideas/step3/try2", "results/ideas/FROZEN_3_TRY2.json"
PROMPT, FIRST_CHECK = "results/ideas/step3/try2/prompt.json", "results/ideas/step3/judge/key.json"
USE = {"PASS": KINDS, "FALLBACK": KINDS[:3]}                       # decision -> the kinds in use
GONE = "NOT PASSED: the gain disappears without the questions where a rewrite has words of the answer"
PREFIX = "Represent this sentence for searching relevant passages: "    # as in Embed_modeles/embed_model.py
NEEDED, FOLDS, SNN_JUDGED, JUDGED, LEAKS = 0.02, 5, 10, 80, 4


def stop(why):
    raise SystemExit(f"STOP: {why}")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def rules():
    for f, x in load(FROZEN).items():
        if "/" in f and sha(f) != x:
            stop(f"{f} is not the frozen file")


# ------------------------------------------------------------------ the automatic check
CALENDAR = {m.lower() for m in MONTHS} | {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
NUMBER = {x: n for line in ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty",
                            "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth")
          for n, x in enumerate(line.split(), 1)}
NUMBER.update(thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90, hundred=100, thousand=1000, million=10 ** 6, billion=10 ** 9)
SENTENCE = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n+")


def new_name(question, rewrite, speakers):
    """READ AS: the word after an opening "Name:" also begins a sentence."""
    known, never_free = {sf.base(x) for x in sf.words(question)}, {s.lower() for s in speakers} | CALENDAR
    for part in SENTENCE.split(re.sub(r"^\s*(\w+):", r"\1. ", sf.plain(rewrite))):
        for i, x in enumerate(sf.words(part)):
            if x != x.lower() and not re.match(r"I(?:'|$)", x) and sf.base(x) not in known and (i or sf.base(x) in never_free):
                return True
    return False


def numbers(text):
    """(from digits, from words)"""
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", sf.plain(text)).lower()
    return {int(x) for x in re.findall(r"\d+", t)}, {NUMBER[x] for x in re.findall(r"[a-z]+", t) if x in NUMBER}


def new_number(question, rewrite):
    """READ AS: numbers are compared by value ("4 years" = "four years"); second, third ... are number words too."""
    digits, words = numbers(rewrite)
    return bool((digits | words - {1}) - set.union(*numbers(question)))


def flat(text):
    return " ".join(sf.words(text)).lower().replace("'", "")


def nearly_same(question, rewrite):
    """READ AS: the same words in any order; the similarity is counted in letters."""
    a, b = flat(question), flat(rewrite)
    return set(a.split()) == set(b.split()) or difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= .9


def check(question, rewrite, speakers):
    """None, or the first reason why the rewrite is dropped"""
    if not flat(rewrite):
        return "empty"
    if new_name(question, rewrite, speakers):
        return "new name"
    if new_number(question, rewrite):
        return "new number"
    return "nearly the same" if nearly_same(question, rewrite) else None


def speakers(w):
    """the speakers of the three conversations, small letters"""
    return {x["text"].split(":", 1)[0].lower() for x in w.ds.chunks if x["conv"] in CONVS}


def in_use():
    """the kinds of rewrites that decision.json allows"""
    f = f"{OUT}/decision.json"
    d = load(f) if os.path.exists(f) else stop(f"{f} is missing: run `decide`")
    if d["decision"] not in USE or d["rewrites_sha256"] != sha(f"{OUT}/out/rewrites.jsonl"):
        stop(f"decision.json says {d['decision']}, or it belongs to other rewrites")
    return USE[d["decision"]]


def load_rewrites(w, kinds=None):
    """({q: {kind: text}} with every question, only kept rewrites, in the order of KINDS; report)
    kinds: None = those in use, or all as long as nothing is decided"""
    kinds = kinds or (in_use() if os.path.exists(f"{OUT}/decision.json") else KINDS)
    with open(f"{OUT}/out/rewrites.jsonl", encoding="utf-8") as f:
        head, *rows = [json.loads(x) for x in f]
    rows = {r["id"]: r for r in rows if "id" in r}
    if head["head"]["prompt_sha256"] != load(FROZEN)[PROMPT] or sorted(rows) != w.qs:
        stop("rewrites.jsonl was made with another prompt, or does not hold exactly the tuning questions")
    names, out, tries, dropped = speakers(w), {}, Counter(), {k: Counter() for k in KINDS}
    for q in w.qs:
        r = rows[q]
        used = next((t for t in ("first", "second") if r[t] and not r[f"{t}_problem"]), None)
        tries[used] += 1
        answer, out[q] = json.loads(r[used]["text"]) if used else {}, {}
        for k in answer and KINDS:
            why = check(w.text(q), answer[k], names)
            dropped[k][why] += 1
            if not why and k in kinds:
                out[q][k] = answer[k].strip()
    return out, {"questions": len(w.qs), "first try used": tries["first"], "second try used": tries["second"], "invalid answers, no rewrites": tries[None],
                 "kept": {k: dropped[k].pop(None, 0) for k in KINDS}, "dropped": {k: dict(sorted(dropped[k].items())) for k in KINDS}}


def wordings(rw):
    return [(q, k, rw[q][k]) for q in sorted(rw) for k in KINDS if k in rw[q]]


def check_all(w):
    report = load_rewrites(w, KINDS)[1]
    save_json(f"{OUT}/check.json", report)
    print(json.dumps(report, indent=1))


# ------------------------------------------------------------------ for the reviewer, and the count by code
def judge(w):
    D, (rw, _), rng = f"{OUT}/judge", load_rewrites(w, KINDS), np.random.default_rng(4)
    files = [f"{D}/{f}.json" for f in ("leak_items", "meaning_items", "key")]
    if any(map(os.path.exists, files)):
        stop(f"{D} has items already")
    seen, every = set(load(FIRST_CHECK)["leak"].values()), wordings(rw)
    some = [q for q in w.qs if rw[q] and q not in seen]
    leak = [some[i] for i in rng.choice(len(some), JUDGED, replace=False)]
    meaning = [every[i] for i in rng.choice(len(every), 100, replace=False)]
    os.makedirs(D, exist_ok=True)
    for f, x in zip(files, ([{"n": n, "question": w.text(q), "rewrites": rw[q]} for n, q in enumerate(leak, 1)],
                            [{"n": n, "question": w.text(q), "kind": k, "rewrite": t} for n, (q, k, t) in enumerate(meaning, 1)],
                            {"leak": {n: q for n, q in enumerate(leak, 1)}, "meaning": {n: [q, k] for n, (q, k, _) in enumerate(meaning, 1)}})):
        save_json(f, x)
    print("wrote", *files)


def stems(text):
    return {light_stem(sf.base(x).strip("'")) for x in content_words(sf.plain(str(text)).replace("-", " "))}


def with_answer_words(w, rw):
    """[(q, kind)] of the rewrites with a word of the LoCoMo answer that is not in the question. The original file is
    read as in Embed_modeles/V2/prepare_locomo.py. No text is printed or saved."""
    asked = [(c, x) for c, s in enumerate(load(SRC)[:len(CONVS)]) for x in s["qa"]
             if x["category"] != 5 and re.search(r"D\d+:\d+", " ".join(x.get("evidence", [])))]
    if [(c, x["question"]) for c, x in asked] != [(x["conv"], x["question"]) for x in w.ds.qs if x["conv"] in CONVS]:
        stop(f"{SRC} does not match the project's questions")
    return [(q, k) for q, k, t in wordings(rw) if stems(t) & stems(asked[q][1]["answer"]) - stems(w.text(q))]


def answer_words(w):
    rw = load_rewrites(w, KINDS)[0]
    hit, per_kind = with_answer_words(w, rw), lambda x: {k: sum(y[1] == k for y in x) for k in KINDS}
    out = {"kept rewrites": per_kind(wordings(rw)), "with a word of the answer that is not in the question": per_kind(hit), "questions with such a rewrite": len({q for q, _ in hit}), "of questions": len(w.qs)}
    save_json(f"{OUT}/answer_words.json", out)
    print(json.dumps(out, indent=1))


def marked(w):
    """the questions where a kept rewrite of the kinds in use has a word of the answer"""
    in_use()
    out = {q for q, _ in with_answer_words(w, load_rewrites(w)[0])}
    save_json(f"{OUT}/marked.json", {"marked questions": len(out), "of questions": len(w.qs), "questions": sorted(out)})
    return out


def decide(w=None):
    """PRE_3_TRY2 section 2. A "yes" without kinds counts as a leak in every kind."""
    f, path = f"{OUT}/judge/leak_verdict.json", f"{OUT}/decision.json"
    if os.path.exists(path):
        stop(f"{path} exists already")
    V = load(f)["items"]
    for x in V:
        if x["leak"] not in ("yes", "no") or not set(x["kinds"]) <= set(KINDS) or (x["leak"] == "no" and x["kinds"]):
            stop(f"{f}: item {x['n']} is not a clear answer")
    if sorted(x["n"] for x in V) != list(range(1, JUDGED + 1)):
        stop(f"{f} does not hold exactly the items 1 to {JUDGED}")
    leaks = [set(x["kinds"] or KINDS) for x in V if x["leak"] == "yes"]
    three = sum(bool(x & set(USE["FALLBACK"])) for x in leaks)
    out = {"decision": "PASS" if len(leaks) <= LEAKS else "FALLBACK" if three <= LEAKS else "NOT TESTABLE", "questions with a leak": len(leaks), "of questions": JUDGED, "allowed": LEAKS,
           "by kind": {k: sum(k in x for x in leaks) for k in KINDS}, "with a leak in everyday, statement or statement2": three,
           "rewrites_sha256": sha(f"{OUT}/out/rewrites.jsonl"), "leak_verdict_sha256": sha(f)}
    save_json(path, out)
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ embeddings
def encode(folder, texts, load_model):
    os.makedirs(folder, exist_ok=True)
    save_json(f"{folder}/texts.json", {"texts": [PREFIX + t for t in texts]})
    embed_fields.main(folder, load_model)
    return np.fromfile(f"{folder}/emb.f32", np.float32).reshape(len(texts), -1)


def embed(w=None, load_model=embed_fields.load):
    """first 50 stored questions, then the kept rewrites"""
    in_use()
    os.environ["HF_HUB_OFFLINE"] = "1"                             # the model is on this computer
    w, load_model = w or World(), functools.lru_cache(None)(load_model)
    rw = load_rewrites(w)[0]
    probe = sorted(np.random.default_rng(1).choice(w.qs, 50, replace=False).tolist())
    d = float(np.abs(encode(f"{OUT}/emb/check", [w.text(q) for q in probe], load_model) - w.ds.Q[probe]).max())
    print("largest difference in 50 stored questions:", d)
    if not d <= 1e-3:
        stop("these are not the same embeddings as the stored ones")
    encode(f"{OUT}/emb", [t for *_, t in wordings(rw)], load_model)


def embeddings(rw):
    """{(q, kind): vector}"""
    D, every = f"{OUT}/emb", wordings(rw)
    note = load(f"{D}/emb.json") if os.path.exists(f"{D}/emb.json") else {}
    if note.get("done") != len(every) or note["texts_sha256"] != sha(f"{D}/texts.json") or load(f"{D}/texts.json")["texts"] != [PREFIX + t for *_, t in every]:
        stop("the embeddings are missing, not finished, or belong to other rewrites: run `embed`")
    return {(q, k): x for (q, k, _), x in zip(every, np.fromfile(f"{D}/emb.f32", np.float32).reshape(len(every), -1))}


@functools.lru_cache(None)
def _embeddings(w):
    return embeddings(load_rewrites(w)[0])


def embedding(w, q, kind):
    """the vector of one kept rewrite (used by step3_learn.py)"""
    return _embeddings(w)[q, kind]


# ------------------------------------------------------------------ search
def search(w, ask):
    """ask: {(q, kind): (text, vector)} -> {(seed, q, kind): {"bm25", "dense", "snn": 50 chunks each, "merged": the whole x1 order}}"""
    t, out, ids = h.tuned()[ST], {}, lambda found: [c for c, _ in found]
    for s in w.ds.settings[ST]:
        mine = [(q, k, *x) for (q, k), x in ask.items() if q in s.gold]
        p = {"memory": s.name, "n_each": N_EACH, "tuned": t, "asked": h._sha(*(y for q, k, text, v in mine for y in (json.dumps([q, k, text]), v.tobytes())))}

        def plain():
            bm, de = bm25_for(w.ds, s, t["bm25_k1"], t["bm25_b"]), dense_for(w.ds, s)
            return [[ids(bm.search(text, N_EACH)), ids(de.search(v, N_EACH))] for _, _, text, v in mine]
        base = w.cached(f"step3_{s.name}_base", p, plain)
        for seed in SEEDS:
            def own():
                m = snn_for(w.ds, s, seed=seed, **snn_kwargs(t))
                return [ids(m.retrieve(text, v, top_k=N_EACH)) for _, _, text, v in mine]
            for (q, k, *_), (b, d), n in zip(mine, base, w.cached(f"step3_{s.name}_s{seed}", {**p, "seed": seed}, own)):
                out[seed, q, k] = {"bm25": b, "dense": d, "snn": n, "merged": h.merge((b, d, n), ST)}
    return out


def same_as_today(w, L):
    base, snn, s0 = w.base(ST), w.snn(ST), w.S0(ST)
    for s in SEEDS:
        for q in w.qs:
            x = L[s, q, "original"]
            assert (x["bm25"], x["dense"], x["snn"], x["merged"]) == (*base[q], snn[s, q], s0[s, q]), f"seed {s}, question {q}: not today's lists"


def lists(w):
    """{(seed, q, kind): its four lists} for "original" and every kept rewrite of the kinds in use"""
    in_use()
    rw = load_rewrites(w)[0]
    E, ask = embeddings(rw), {(q, "original"): (w.text(q), w.ds.Q[q]) for q in w.qs}
    L = search(w, {**ask, **{(q, k): (t, E[q, k]) for q, k, t in wordings(rw)}})
    same_as_today(w, L)
    return L


def groups(w):
    """{q: 0..4}; questions with the same text are dealt together"""
    rng, out = np.random.default_rng(0), {}
    for c in CONVS:
        same = {}
        for q in (q for q, x in zip(w.qs, w.conv) if x == c):
            same.setdefault(w.text(q), []).append(q)
        same = list(same.values())
        out.update({q: i % FOLDS for i, j in enumerate(rng.permutation(len(same))) for q in same[j]})
    return out


def merged(L, s, q, kinds, n):
    """the merged top n of every wording that was kept"""
    return [L[s, q, k]["merged"][:n] for k in kinds if (s, q, k) in L]


def collected(w, L):
    """{(seed, q): the top 20 of the original and of rewrites 1-4, in the order of first appearance}"""
    return {(s, q): list(dict.fromkeys(c for l in merged(L, s, q, ("original",) + LEARN_KINDS, DEPTH) for c in l)) for s in SEEDS for q in w.qs}


# ------------------------------------------------------------------ ceiling
def matrix(rows):
    at = {}
    x = [(i, at.setdefault(f, len(at)), v) for i, r in enumerate(rows) for f, v in r.items()]
    i, j, v = zip(*x)
    return sparse.csr_matrix((v, (i, j)), shape=(len(rows), len(at)))


def kernels(w, s, seed):
    """(x_q . x_p for the questions, y_a . y_c for the chunks) of one memory, features of assoc_layer.py"""
    snn = snn_for(w.ds, s, seed=seed, **snn_kwargs(h.tuned()[ST]))
    chunks = s.chunk_ids.tolist()
    a = FeatureAssociation(snn, {c: w.ds.chunks[c]["text"] for c in chunks})
    X = matrix([a.pre(w.text(q), snn.encode_query(w.text(q), w.ds.Q[q])) for q in s.q_index])
    Y = matrix([a.post(c) for c in chunks])
    return (X @ X.T).toarray(), (Y @ Y.T).toarray()


def by_associations(w, s, K, G, have):
    """{(q, one of its 20 strongest chunks)}. READ AS: a chunk with strength 0 is not among them; equal strength: smaller number first."""
    (XX, YY), chunks, out = K, s.chunk_ids.tolist(), set()
    at, group = {c: i for i, c in enumerate(chunks)}, np.array([G[q] for q in s.q_index])
    B = np.zeros((len(s.q_index), len(chunks)))                    # mean of the right chunks p collected, times every chunk
    for i, p in enumerate(s.q_index):
        right = [at[c] for c in have[p] if c in w.gold[p]]
        if right:
            B[i] = YY[right].mean(0)
    for i, q in enumerate(s.q_index):
        other = group != group[i]
        x = XX[i, other] @ B[other]
        out |= {(q, chunks[j]) for j in np.lexsort((s.chunk_ids, -x))[:DEPTH] if x[j] > 0}
    return out


def by_words(w, G, have, miss, words):
    return {(q, c) for q, c in miss if any(G[p] != G[q] and c in w.gold[p] and c in have[p] and words[p] & words[q] for p in w.qs)}


def found(w, L, G, seed):
    """{what: the missing right chunks (q, chunk) it brings}, for one seed"""
    top = lambda q, k, n=DEPTH: {c for l in merged(L, seed, q, (k,), n) for c in l}
    have = {q: x for (s, q), x in collected(w, L).items() if s == seed}
    today = {q: top(q, "original") for q in w.qs}
    miss = {(q, c) for q in w.qs for c in w.gold[q] - today[q]}
    kind = {k: {(q, c) for q, c in miss if c in top(q, k)} for k in LEARN_KINDS}
    one = set.union(*kind.values())
    words, names = {q: set(content_words(w.text(q))) for q in w.qs}, speakers(w)
    strict = {q: {x for x in words[q] if sf.base(x) not in names} for q in w.qs}
    K = {s.name: kernels(w, s, seed) for s in w.ds.settings[ST]}
    links = lambda x: miss & set().union(*(by_associations(w, s, K[s.name], G, x) for s in w.ds.settings[ST]))
    W, N, A = by_words(w, G, have, miss, words), by_words(w, G, have, miss, strict), links(have)
    old = by_words(w, G, today, miss, words) | links(today)
    return {"missing": miss, "1 brought in by a rewrite": one,
            "2 of (1), also a right chunk of another question": {(q, c) for q, c in one if any(p != q and c in w.gold[p] for p in w.qs)},
            "3 usable for new questions": W | A, "3 through words": W, "3 through words, speakers' names not counted": N,
            "3 through associations": A, "3 usable, speakers' names not counted": N | A,
            "3 with the top 20 of the original questions only": old, "3 only a rewrite makes it possible": (W | A) - old,
            **{f"1 by {k}": x for k, x in kind.items()},
            "S0's own next places, as many chunks as collected": {(q, c) for q, c in miss if c in top(q, "original", len(have[q]))}}


def count(w, sets):
    """sets: one per seed, only the questions of w count. gain = recall@20 if all were found and nothing was lost"""
    sets = [sorted(x for x in y if x[0] in w.qs) for y in sets]
    n, g = [len(x) for x in sets], [sum(1 / len(w.gold[q]) for q, _ in x) / len(w.qs) for x in sets]
    return {"chunks": float(np.mean(n)), "gain": float(np.mean(g)), "chunks per seed": n, "gain per seed": g}


def without(w, gone):
    """the same world with fewer questions to test"""
    x, stay = copy.copy(w), np.array([q not in gone for q in w.qs])
    x.qs, x.conv = [q for q in w.qs if q not in gone], w.conv[stay]
    return x


def ceiling(w):
    """READ AS: marked questions are not tested, but another question may still be helped by their chunks, as in (a) of the learning tests."""
    L, G, M, kinds = lists(w), groups(w), marked(w), in_use()
    F, rest = [found(w, L, G, s) for s in SEEDS], without(w, M)
    out, less = ({k: count(x, [y[k] for y in F]) for k in F[0]} for x in (w, rest))
    short = lambda k: round(out[k]["gain"], 12) < NEEDED
    end = "" if "keywords" in kinds else ": Step 3 ends here, because the fallback has no second test"
    out = {"decision": "NO ROOM" if short("1 brought in by a rewrite") else f"NO ROOM for new questions{end}" if short("3 usable for new questions") else "GO ON", "needed": NEEDED,
           "kinds in use": list(kinds), "questions": len(w.qs), **out, "without the marked questions": {"questions": len(rest.qs), **less}}
    save_json(f"{OUT}/ceiling.json", out)
    print(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ REWRITE-AT-QUERY
def query_tops(w, L):
    """{option: {(seed, q): merged order}}. The one list of rewrites 1-4 is cut to 50 like the other lists (CLARIFICATIONS.md)."""
    ids, R, weight = lambda x: [c for c, _ in x], h.frozen_R(), h.tuned()[ST]["rrf_weights"]
    out = {"x1": {}, f"R{R}": {}, "equal": {}}
    for s in SEEDS:
        for q in w.qs:
            o, new = L[s, q, "original"], ids(rrf(merged(L, s, q, LEARN_KINDS, N_EACH)))[:N_EACH]
            out["x1"][s, q] = ids(rrf([o["bm25"], o["dense"], o["snn"], new], weights=[weight["bm25"], weight["dense"], weight["snn"], 1.0]))
            out[f"R{R}"][s, q] = h.reserve(o["merged"], new, R)
            out["equal"][s, q] = ids(rrf(merged(L, s, q, ("original",) + LEARN_KINDS, N_EACH)))
    return out


def both(w, rest, tops, name, s0w):
    """compare() on all questions and without the marked ones, and whether the gain disappears there"""
    out, less = h.compare(w, tops, ST, name=name, s0w=s0w), h.compare(rest, tops, ST, name=f"{name} without marked", s0w=s0w)
    gone = round(out["vs_S0"]["gain"], 12) >= .01 > round(less["vs_S0"]["gain"], 12)
    return {**out, "verdict": GONE if gone else out["verdict"], "gain disappears without the marked questions": gone, "without the marked questions": less}


def rewrite_at_query(w):
    T, rest = query_tops(w, lists(w)), without(w, marked(w))
    equal, s0w = T.pop("equal"), h.choose(w, {"S0": w.snn(ST)}, ST)[0]
    pick = h.leave_one_out({o: w.recall(t).mean(0) for o, t in T.items()}, w.conv)
    tops = {(s, q): T[pick[int(c)]][s, q] for s in SEEDS for q, c in zip(w.qs, w.conv)}
    every = lambda x: {o: float(x.recall(t).mean()) for o, t in T.items()}
    out = {"REWRITE-AT-QUERY": {**both(w, rest, tops, "REWRITE-AT-QUERY", s0w), "chosen": pick, "recall@20_all_settings": every(w), "recall@20_all_settings without the marked questions": every(rest)},
           "all wordings with equal weight, reported only": both(w, rest, equal, "REWRITE-EQUAL", s0w)}
    save_json(f"{OUT}/rewrite_at_query.json", out)
    print(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ pairs for the teacher job
def judged(w, L):
    """{(seed, q): the chunks the teacher scores}: collected, then the SNN's top 10 for the original"""
    return {(s, q): list(dict.fromkeys(x + L[s, q, "original"]["snn"][:SNN_JUDGED])) for (s, q), x in collected(w, L).items()}


def export_pairs(w):
    """q, c, kind (place in WORDINGS), fmt (0 = A0, 1 = A3)"""
    L, five, P = lists(w), WORDINGS.index("keywords"), set()
    T = query_tops(w, L)
    for (s, q), J in judged(w, L).items():
        P |= {(q, c, WORDINGS.index(k), 0) for k in ("original",) + LEARN_KINDS if (s, q, k) in L for c in J}
        wide = {*J, *L[s, q, "original"]["merged"][:N_EACH], *(c for o in T if o != "equal" for c in T[o][s, q][:DEPTH])}
        P |= {(q, c, 0, f) for c in wide for f in (0, 1)}
        P |= {(q, c, five, f) for l in merged(L, s, q, ("keywords",), N_EACH) for c in l for f in (0, 1)}
    P = np.array(sorted(p for p in P if p[2] or p[:2] not in w.scores[("A0", "A3")[p[3]]]), np.int64).reshape(-1, 4)
    np.savez_compressed(f"{OUT}/pairs.npz", **dict(zip(("q", "c", "kind", "fmt"), P.T)))
    print(len(P), "pairs:", {f"{k}, {f}": int(((P[:, 2] == i) & (P[:, 3] == j)).sum()) for i, k in enumerate(WORDINGS) for j, f in enumerate(("A0", "A3"))})


COMMANDS = {"check": check_all, "judge": judge, "answers": answer_words, "decide": decide, "embed": embed, "ceiling": ceiling, "query": rewrite_at_query, "export": export_pairs}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(__doc__)
    rules()
    COMMANDS[sys.argv[1]](World())
