"""
Step 1B of the SNN ideas: the original chunk plus its event. Frozen rules: docs/ideas/PRE_1B.md.
Results in results/ideas/step1b/. STEP is pilot or full. The LLM's answers are expected in results/ideas/step1b/out/.

    PYTHONHASHSEED=1 python -m hybrid_memory.ideas.step1b COMMAND

    check STEP            Step 1's automatic checks for event, who and evidence -> fields_STEP.json
    judge pilot           the first 40 chunks for the reviewer -> judge_pilot.md + .json, answers_pilot_empty.json
    verdict pilot FILE    the reviewer's answers against the two limits -> verdict_pilot.json (one try)
    embed                 texts, embedding (continues if stopped), check against 50 stored chunks -> embed/
    ceiling               section 3, with the luck reference -> ceiling.json; below 0.02 nothing may run
    run                   IDEA, PLAIN (6 settings each) and JOINED (2) -> result.json, per_question.json
    extras                section 5 (a) to (f) -> extras.json, missing_chunks.json/.csv,
                          seconds.json (the only file that changes from run to run)

How unclear points of the rules were read is written at the code, marked READ AS.
"""
from __future__ import annotations

import copy
import csv
import functools
import importlib.util
import json
import os
import sys
import time
from collections import Counter

import numpy as np

from ..snn_memory import STOP
from . import harness as h
from . import step1 as s1
from . import step1_fields as sf
from .harness import DEPTH, N_EACH, SEEDS, World, paired, require_hashseed
from .multi_rep import GS, MultiRepPlain, MultiRepSNN, fire, gains, rank_plain
from .step0 import CATEGORY
from .step1 import load, missing_chunks, ranks, sha, tally, write
from .step4 import split

OUT = os.environ.get("STEP1B_DIR", "results/ideas/step1b")         # another folder only for a trial with invented events
TRIAL = "STEP1B_DIR" in os.environ                                 # a trial has invented right chunks too, and prints no numbers
ST, ONE = "per_conversation", ("event",)                           # ONE: the only field that gets a neuron
PRE, PROMPT, FROZEN, BUNDLE = "docs/ideas/PRE_1B.md", "results/ideas/step1b/prompt.json", "results/ideas/FROZEN_1B.json", "results/ideas/step1b/bundle"
NEEDED, SWAPS = 0.02, 200
SETTINGS = {f"gain {g}": g for g in GS}                            # x merge x1, R = 2: the 6 settings, in the order for ties
SYSTEMS = ("IDEA", "PLAIN", "JOINED")


def stop(why):
    raise SystemExit(f"STOP: {why}")


def say(x):
    print("trial with invented data: numbers are not shown" if TRIAL else json.dumps(x, indent=1, ensure_ascii=False), flush=True)


def rules():
    """(hash of the rules, hash of the prompt), if rules, prompt and bundle are still the frozen ones"""
    F, man = load(FROZEN), load(f"{BUNDLE}/manifest.json")
    for f in (PRE, PROMPT):
        if sha(f) != F[f]:
            stop(f"{f} is not the frozen file")
    if man["rules"] != {PRE: F[PRE]} or man["files"]["prompt.json"] != F[PROMPT] or any(sha(f"{BUNDLE}/{f}") != v for f, v in man["files"].items()):
        stop("a file of the bundle changed, or the bundle belongs to other rules")
    return F[PRE], F[PROMPT]


# ------------------------------------------------------------------ automatic checks
@functools.lru_cache(None)
def extractor():
    """the bundle's own extract.py, for its test of valid answers"""
    spec = importlib.util.spec_from_file_location("step1b_extract", f"{BUNDLE}/extract.py")
    m, keep = importlib.util.module_from_spec(spec), sys.dont_write_bytecode
    sys.dont_write_bytecode = True                                 # nothing extra in the bundle
    spec.loader.exec_module(m)
    sys.dont_write_bytecode = keep
    return m


def bundle_chunks():
    return {x["id"]: x for x in load(f"{BUNDLE}/chunks.json")}


def step_ids(step):
    order = load(f"{BUNDLE}/order.json")
    return {"pilot": order[120:180], "full": order}[step]


def raw_answers(step):
    """(first line of the file, its rows): complete, unchanged since its report, from this bundle and prompt"""
    path, rep = f"{OUT}/out/{step}.jsonl", f"{OUT}/out/{step}_report.json"
    if not os.path.exists(path) or not os.path.exists(rep):
        stop(f"{path} or {rep} is missing")
    try:
        L = [json.loads(x) for x in open(path, encoding="utf-8")]
    except ValueError:
        stop(f"{path} has a broken line")
    head, rows = L[0].get("head", {}), [x for x in L if "id" in x]
    if head.get("step") != step or head["manifest_sha256"] != sha(f"{BUNDLE}/manifest.json") or [r["id"] for r in rows] != step_ids(step) or "batch" not in L[-1]:
        stop(f"{path} is not a complete answer file of this bundle")
    if load(rep)["answers_sha256"] != sha(path):
        stop(f"{path} is not the file its report was written for")
    if head["prompt_sha256"] != sha(PROMPT):
        stop(f"{path} was made with another prompt")
    return head, rows


UNASKED = ("cause", "result", "time")


def clean(answer, x):
    """Step 1's checks for event, who and evidence. The prompt does not ask for cause, result and time: a missing key is no
    error, and an answer that has one anyway is noted and the value is dropped. `relations` are stored, not used."""
    extra = [f for f in UNASKED if answer and f in answer]
    c = sf.clean(answer and {**answer, "cause": "", "result": "", "time": ""}, x)
    return {"fields": {f: c["fields"][f] for f in ("event", "who", "evidence", "relations")}, "texts": {f: c["neurons"][f] for f in ("event", "who") if f in c["neurons"]},
            "emptied": c["emptied"], "notes": c["notes"] + [{"field": f, "kind": "not asked for, ignored", "value": answer[f]} for f in extra]}


def check(step):
    r_sha, p_sha = rules()
    if step == "full":
        need_quality()
    rows, chunks, problem, out, n = raw_answers(step)[1], bundle_chunks(), extractor().problem, [], Counter()
    for r in rows:
        assert r["first_problem"] == problem(r["first"]) and bool(r["second"]) == bool(r["first_problem"])
        assert r["second"] is None or r["second_problem"] == problem(r["second"])
        used = "first" if not r["first_problem"] else "second" if not r["second_problem"] else None
        n["first try cut off"] += r["first_problem"] == "cut off"
        n["first try invalid JSON"] += r["first_problem"] == "invalid JSON"
        n["asked twice"] += r["second"] is not None
        n["unusable answer: all fields empty"] += used is None
        n["unusable answer, but an object with text around it"] += used is None and any(sf.around(r[t]["text"]) for t in ("first", "second"))
        out.append({"id": r["id"], "used": used, **clean(json.loads(r[used]["text"]) if used else None, chunks[r["id"]]), "raw": {t: r[t] and r[t]["text"] for t in ("first", "second")}})
    number = lambda test: sum(map(test, out))
    share = lambda k: {"chunks": k, "share": k / len(out)}
    counts = {"chunks": len(out), "answers": dict(n), "emptied": tally(e for c in out for e in c["emptied"]), "noted, not an error": tally(e for c in out for e in c["notes"]),
              "chunks with the field filled": {f: number(lambda c: bool(c["fields"][f])) for f in ("event", "who", "evidence", "relations")},
              "filled fields (event and who)": number(lambda c: "event" in c["texts"]) + number(lambda c: "who" in c["texts"]),
              "chunks WITHOUT an event": share(number(lambda c: "event" not in c["texts"])), "chunks without any field (event, who)": share(number(lambda c: not c["texts"]))}
    write(f"{OUT}/fields_{step}.json", {"step": step, "rules_sha256": r_sha, "answers_sha256": sha(f"{OUT}/out/{step}.jsonl"), "prompt_sha256": p_sha, "counts": counts, "chunks": out})
    print(json.dumps(counts, indent=1))


def fields(step):
    """fields_STEP.json, if it belongs to the frozen rules and prompt and to these answers"""
    r_sha, p_sha = rules()
    f = f"{OUT}/fields_{step}.json"
    F = load(f) if os.path.exists(f) else stop(f"{f} is missing: run `check {step}`")
    if (F["step"], F["rules_sha256"], F["prompt_sha256"], F["answers_sha256"]) != (step, r_sha, p_sha, sha(f"{OUT}/out/{step}.jsonl")) or [c["id"] for c in F["chunks"]] != step_ids(step):
        stop(f"{f} does not belong to these rules, this prompt and these answers")
    return F


# ------------------------------------------------------------------ quality check
def judge_text():
    """Step 1's text for the reviewer without the lines and words about cause, result, time and relations"""
    t = s1.JUDGE
    for old, new in (("(who, event, cause, result, time)", "(event, who)"), ("- `cause`: why. `result`: what came of it, or what the person decided because of it. Both only if the message says so.\n", ""),
                     ("- `time`: when the event happened or will happen (year, month or day).\n", ""), ("For **each relation**: supported, yes or no. This is only reported.\n\n", "")):
        assert t.count(old) == 1
        t = t.replace(old, new)
    return t


def judge(step):
    if step != "pilot":
        stop("only the pilot is judged")
    chunks, F = bundle_chunks(), fields("pilot")
    items = [{**chunks[c["id"]], "fields": {f: c["fields"][f] for f in ("event", "who", "evidence")}} for c in F["chunks"][:40]]
    blank = [{"id": x["id"], "fields": {f: None for f in ("event", "who") if x["fields"][f]}, "message": None, "note": ""} for x in items]
    show = lambda v: "(empty)" if not v else (v if isinstance(v, str) else "; ".join(v)).replace("|", "/")
    md = [judge_text().format(step=step, n=len(items), answers="answers_pilot_empty.json")]
    for i, x in enumerate(items, 1):
        md.append(f"\n## {i}. Message {x['id']}\n\n- Date: {x['date']}\n- People: {' and '.join(x['speakers'])}\n- Previous message: {x['prev'] or '(none)'}\n"
                  f"- **Message: {' '.join(x['text'].split())}**\n\n| field | |\n|---|---|\n" + "\n".join(f"| {f} | {show(v)} |" for f, v in x["fields"].items()))
    write(f"{OUT}/judge_pilot.json", {"step": step, "fields_sha256": sha(f"{OUT}/fields_pilot.json"), "messages": items})
    write(f"{OUT}/judge_pilot.md", "\n".join(md) + "\n")
    write(f"{OUT}/answers_pilot_empty.json", blank)
    print("wrote", *(f"{OUT}/{f}" for f in ("judge_pilot.md", "judge_pilot.json", "answers_pilot_empty.json")))


def verdict(step, file):
    """at least 90% of the filled fields (event and who) supported, and at least 32 of 40 messages. One try: a second, other answer file is refused"""
    if step != "pilot":
        stop("only the pilot is judged")
    (r_sha, p_sha), _ = rules(), fields("pilot")
    J, A, F = load(f"{OUT}/judge_pilot.json"), load(file), sha(f"{OUT}/fields_pilot.json")
    if J["fields_sha256"] != F or [a["id"] for a in A] != [x["id"] for x in J["messages"]] or len(A) != 40:
        stop("the fields changed after the reviewer's file was made, or these are not its 40 messages")
    by = {f: [0, 0] for f in ("event", "who")}
    for a, x in zip(A, J["messages"]):
        if set(a["fields"]) != {f for f in by if x["fields"][f]} or not all(type(v) is bool for v in (*a["fields"].values(), a["message"])):
            stop(f"message {a['id']}: an answer is missing, or it has other fields")
        for f, v in a["fields"].items():
            by[f][0] += v
            by[f][1] += 1
    yes, filled, good = sum(v[0] for v in by.values()), sum(v[1] for v in by.values()), sum(a["message"] for a in A)
    ok, path = filled > 0 and yes * 10 >= filled * 9 and good >= 32, f"{OUT}/verdict_pilot.json"
    if os.path.exists(path) and load(path)["answers_sha256"] != sha(file):
        stop(f"{path} exists already, from another answer file: the rules allow one try")
    write(path, {"step": step, "passed": ok, "fields supported": yes, "fields filled": filled, "share": yes / filled if filled else None, "needed": "90% of the filled fields and 32 of 40 messages", "messages right": good,
                 "by field (supported, filled)": by, "rules_sha256": r_sha, "prompt_sha256": p_sha, "fields_sha256": F, "answers_sha256": sha(file), "wrong": [a for a in A if not (a["message"] and all(a["fields"].values()))]})
    print(f"{yes} of {filled} filled fields supported ({yes / max(filled, 1):.1%}), {good} of 40 messages right: {'PASSED' if ok else 'FAILED'}")


def need_quality():
    """the pilot of these rules and this prompt has passed its quality check"""
    f = f"{OUT}/verdict_pilot.json"
    V = load(f) if os.path.exists(f) else {}
    if V.get("passed") is not True or (V["rules_sha256"], V["prompt_sha256"]) != rules():
        stop("the pilot has not passed the quality check with this prompt")


# ------------------------------------------------------------------ embeddings
def full_fields():
    need_quality()
    return fields("full")


def joined(text, event):
    return f"{text}\n{event}"


def texts():
    F, chunks = full_fields(), bundle_chunks()
    probe = sorted(np.random.default_rng(1).choice(len(chunks), 50, replace=False).tolist())      # the same 50 chunks as in Step 1
    E = [(c["id"], c["texts"]["event"]) for c in F["chunks"] if "event" in c["texts"]]
    T = [chunks[i]["text"] for i in probe] + list(dict.fromkeys([e for _, e in E] + [joined(chunks[i]["text"], e) for i, e in E]))
    write(f"{OUT}/embed/texts.json", {"stored_chunks_for_the_check": probe, "texts": T})
    print(f"{OUT}/embed/texts.json: 50 stored chunks and {len(T) - 50} different texts (events and chunk + event) of {len(E)} chunks with an event")
    return probe, T


def embed(load_model=None):
    os.environ["HF_HUB_OFFLINE"] = "1"                             # the model is on this computer
    from . import embed_fields
    (probe, T), D, answers = texts(), f"{OUT}/embed", sha(f"{OUT}/out/full.jsonl")
    embed_fields.main(D, load_model or embed_fields.load)
    E, stored = np.fromfile(f"{D}/emb.f32", np.float32).reshape(len(T), -1), np.fromfile("work/emb.f32", np.float32).reshape(-1, 1024)[probe]
    a, b = E[:50].astype(float), stored.astype(float)
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    ok = bool(cos.min() >= .9999)
    write(f"{D}/check.json", {"ok": ok, "lowest cosine of 50 stored chunks": float(cos.min()), "largest difference of a number": float(np.abs(a - b).max()), "embeddings_sha256": sha(f"{D}/emb.f32"), "texts_sha256": sha(f"{D}/texts.json"),
                              "answers_sha256": answers})
    print("lowest cosine with the stored embeddings:", cos.min(), "ok" if ok else "")
    if not ok:
        stop("these are not the same embeddings as the stored ones")


def embedded(F):
    """check.json, if the embeddings of these answers have passed their check and are unchanged"""
    D = f"{OUT}/embed"
    ck = load(f"{D}/check.json") if os.path.exists(f"{D}/check.json") else {}
    if not ck.get("ok") or (ck["answers_sha256"], ck["embeddings_sha256"], ck["texts_sha256"]) != (F["answers_sha256"], sha(f"{D}/emb.f32"), sha(f"{D}/texts.json")):
        stop("the embeddings of these answers have not passed their check: run `embed`")
    return ck


# ------------------------------------------------------------------ the three memories
def rewire(m, chunk_ids, X, ids, E):
    """JOINED: a copy of today's SNN m in which the neurons of the chunks `ids` are wired from the embeddings E instead of
    their chunk's. Same projection, number of active units and mean (m keeps the mean of the full chunks). m is not changed."""
    new, at = np.array(X, float), {int(c): i for i, c in enumerate(chunk_ids)}
    if len(ids):
        new[[at[int(c)] for c in ids]] = E
    idx, val = m.population_code(new)                                       # from here on as in FeatureSNNMemory.add
    keep, j = val.ravel() > 0, copy.copy(m)
    j._syn = {**m._syn, "population": [(idx.ravel()[keep].astype(np.int32), np.repeat(np.asarray(chunk_ids, np.int64), m.pop_k)[keep], (val.ravel()[keep] / m.pop_k).astype(np.float32))]}
    j._W = {}
    j._compile()
    return j


class Step1B:
    """events, embeddings and SNNs of the three memories"""

    def __init__(self, w):
        F, D = full_fields(), f"{OUT}/embed"
        ck = embedded(F)
        T, chunks = load(f"{D}/texts.json")["texts"], bundle_chunks()
        row, E = {t: i for i, t in reversed(list(enumerate(T)))}, np.fromfile(f"{D}/emb.f32", np.float32).reshape(len(T), -1)
        self.F, self.event = F, {c["id"]: c["texts"].get("event") for c in F["chunks"]}
        self.sha = {"rules_sha256": F["rules_sha256"], "answers_sha256": F["answers_sha256"], "embeddings_sha256": ck["embeddings_sha256"]}
        emb = {}
        for s in w.ds.settings[ST]:
            ids = np.array([c for c in sorted(s.chunk_ids.tolist()) if self.event[c]], np.int64)
            emb[s.name] = {"event": (ids, E[[row[self.event[c]] for c in ids.tolist()]]), "joined": (ids, E[[row[joined(chunks[c]["text"], self.event[c])] for c in ids.tolist()]])}
        self.setup(w, emb)

    def setup(self, w, emb):
        """emb: {memory: {"event" / "joined": (chunk numbers, embeddings)}}"""
        self.w, self.memories, self.emb, self.of = w, w.ds.settings[ST], emb, {q: s for s in w.ds.settings[ST] for q in s.q_index}
        return self

    def events(self, s):
        return {"event": self.emb[s.name]["event"]}

    def snn(self, s, seed):
        """today's SNN"""
        from ..hybrid_benchmark import snn_kwargs
        from ..retrievers import snn_for
        return snn_for(self.w.ds, s, seed=seed, **snn_kwargs(h.tuned()[ST]))

    def plain(self, s, which=ONE):
        return MultiRepPlain(s.chunk_ids, self.w.ds.X[s.chunk_ids], {f: self.emb[s.name][f] for f in which})

    @functools.cached_property
    def currents(self):
        """{"IDEA" / "PLAIN": {(seed, q): {"full", "event": values, each divided by its largest}}}"""
        w, out = self.w, {"IDEA": {}, "PLAIN": {}}
        for s in self.memories:
            p = self.plain(s)
            for q in s.q_index:
                x = p.currents(w.text(q), w.ds.Q[q])
                out["PLAIN"].update({(seed, q): x for seed in SEEDS})
            for seed in SEEDS:
                m = MultiRepSNN(self.snn(s, seed), self.events(s))
                out["IDEA"].update({(seed, q): m.currents(w.text(q), w.ds.Q[q]) for q in s.q_index})
                self.theta, self.tau = m.m.theta, m.m.tau
        return out

    def lists(self, kind, g):
        """{(seed, q): own list} of IDEA or PLAIN with one gain"""
        w, X, out = self.w, self.currents[kind], {}
        for q in w.qs:
            ids, G = {"event": self.emb[self.of[q].name]["event"][0]}, gains(w.text(q), g, False, ONE)
            for seed in SEEDS:
                r = fire(X[seed, q], ids, G, self.theta, self.tau) if kind == "IDEA" else rank_plain(X[seed, q], ids, G, self.theta)
                out[seed, q] = [c for c, _ in r]
        return out

    def joined_lists(self, empty=False):
        """JOINED's own lists. empty: as if no chunk had an event"""
        w, out = self.w, {}
        for s in self.memories:
            ids, E = self.emb[s.name]["joined"]
            for seed in SEEDS:
                j = rewire(self.snn(s, seed), s.chunk_ids, w.ds.X[s.chunk_ids], ids[:0] if empty else ids, E[:0] if empty else E)
                out.update({(seed, q): [c for c, _ in j.retrieve(w.text(q), w.ds.Q[q], top_k=N_EACH)] for q in s.q_index})
        return out

    @functools.cached_property
    def systems(self):
        """{system: {setting: own lists}}, in the frozen order; `choose` adds merge x1 and R = 2 to each"""
        return {**{k: {label: self.lists(k, g) for label, g in SETTINGS.items()} for k in ("IDEA", "PLAIN")}, "JOINED": {"no gain": self.joined_lists()}}


def world():
    w = World()
    if TRIAL:                                                      # invented right chunks: some found today, some missing
        rng, s0 = np.random.default_rng(99), w.S0(ST)
        w.gold = {q: set(rng.choice(s0[1, q][:60], len(w.gold[q]), replace=False).tolist()) for q in w.qs}
    return w


# ------------------------------------------------------------------ ceiling
def ceiling_numbers(w, st, miss):
    """section 3. miss: [(question, right chunk, seeds in which it is missing)]"""
    top = lambda r: r is not None and r <= DEPTH
    value = {(q, c): k / len(SEEDS) / len(w.gold[q]) / len(w.qs) for q, c, k in miss}              # as in Step 1: recall@20 is a mean over the seeds
    rng, rows, lucky = np.random.default_rng(1), [], {"chunks": np.zeros(SWAPS), "gain": np.zeros(SWAPS)}
    for s in st.memories:
        qs, p = list(s.q_index), st.plain(s, ("event", "joined"))
        at, C = {q: i for i, q in enumerate(qs)}, [p.cosines(w.ds.Q[q]) for q in qs]
        mine = [(q, c, k) for q, c, k in miss if q in at]
        # READ AS: "the same rank by the JOINED text" = also among the chunks with an event only
        R = {f: [[ranks(p.ids[f], x[f], c) for _, c, _ in mine] for x in C] for f in ("event", "joined")}
        rows += [{"q": q, "chunk": c, "seeds missing": k, "event": st.event[c], "rank by the event": R["event"][at[q]][j], "rank by the JOINED text": R["joined"][at[q]][j],
                  "of": len(p.ids["event"]), "found": top(R["event"][at[q]][j]), "value": value[q, c]} for j, (q, c, k) in enumerate(mine)]
        hit = np.array([[top(r) for r in line] for line in R["event"]], bool).reshape(len(qs), len(mine))
        val, own = np.array([value[q, c] for q, c, _ in mine]), np.array([at[q] for q, _, _ in mine], int)
        for t in range(SWAPS):                                     # every question gets the event ranks of another question of its conversation
            o, other = rng.permutation(len(qs)), np.empty(len(qs), int)
            other[o] = np.roll(o, 1)
            H = hit[other[own], np.arange(len(mine))]
            lucky["chunks"][t] += H.sum()
            lucky["gain"][t] += val @ H
    got, by_joined = [r for r in rows if r["found"]], [r for r in rows if top(r["rank by the JOINED text"])]
    gain, simple = sum(r["value"] for r in got), sum(1 / len(w.gold[r["q"]]) for r in got) / len(w.qs)
    return {"decision": "GO ON" if round(gain, 12) >= NEEDED else "NO ROOM", "ceiling": gain, "needed": NEEDED, "ceiling if every chunk counted for all three seeds": simple, "missing right chunks": len(rows),
            "of them without an event": sum(not r["event"] for r in rows), "with an event, not in the top 20 by it": sum(bool(r["event"]) and not r["found"] for r in rows), "in the top 20 by the event": len(got),
            "in the top 20 by the JOINED text": {"chunks": len(by_joined), "gain": sum(r["value"] for r in by_joined), "also by the event": sum(r["found"] for r in by_joined)},
            "luck (mean of 200 swaps)": {k: float(v.mean()) for k, v in lucky.items()}, "luck, 95% of the swaps": {k: np.quantile(v, [.025, .975]).tolist() for k, v in lucky.items()},
            "chunks with an event, by conversation": [len(st.emb[s.name]["event"][0]) for s in st.memories], "chunks, by conversation": [len(s.chunk_ids) for s in st.memories], "chunks": rows}


def ceiling(w=None):
    embedded(full_fields())                                        # refuse before anything is loaded
    real, w = w is None and not TRIAL, w or world()
    st, miss = Step1B(w), missing_chunks(w, w.S0(ST))
    if real and len(miss) != 130:
        stop(f"{len(miss)} missing right chunks, not 130")
    out = {**st.sha, **ceiling_numbers(w, st, miss)}
    write(f"{OUT}/ceiling.json", out)
    say({k: v for k, v in out.items() if k != "chunks"})
    if (out["ceiling"] >= NEEDED) != (out["ceiling if every chunk counted for all three seeds"] >= NEEDED):
        print("NOTE: the two ways to count the ceiling fall on different sides of 0.02; the first one decides, as in Step 1")
    return out


def need_room():
    """a ceiling check of these rules, answers and embeddings says GO ON"""
    F, f = full_fields(), f"{OUT}/ceiling.json"
    ck, C = embedded(F), load(f) if os.path.exists(f) else stop("no ceiling check")
    if (C["rules_sha256"], C["answers_sha256"], C["embeddings_sha256"]) != (F["rules_sha256"], F["answers_sha256"], ck["embeddings_sha256"]):
        stop("the ceiling check belongs to other rules, answers or embeddings")
    if C["decision"] != "GO ON" or not round(C["ceiling"], 12) >= NEEDED:
        stop("NO ROOM")


# ------------------------------------------------------------------ IDEA, PLAIN and JOINED
def own_files(name, pairs):
    """the harness writes lists of pairs without a score; in this step they stay in this step's folder"""
    f = f"{OUT}/missing_pairs_{name}.csv".replace(" ", "_")
    if pairs:
        write(f, "".join(f"{a},{b},{c}\n" for a, b, c in [("q", "c", "format"), *pairs]))
        return f
    if os.path.exists(f):
        os.remove(f)
    return None


def beats(w, a, b, words):
    """the test of the master file: IDEA against another system"""
    d = paired(w.recall(a).mean(0), w.recall(b).mean(0))
    return {**d, words: bool(round(d["gain"], 12) >= .01 and d["ci"][0] > 0 and d["p"] < .05)}


def run(w=None):
    need_room()
    w = w or world()
    st, today, s0 = Step1B(w), w.snn(ST), w.S0(ST)
    differ = {k: sum(L[x] != today[x] for x in today) for k, L in (("IDEA with gain 0", st.lists("IDEA", 0.0)), ("JOINED with all events empty", st.joined_lists(empty=True)))}
    if any(differ.values()):
        stop(f"lists that are not today's: {differ}")
    h.write_missing = own_files
    s0w = h.choose(w, {"S0": today}, ST)[0]
    out = {**st.sha, "lists that differ from today's": differ, "of": len(today), "S0w": h.compare(w, s0w, ST, None, "S0w")}
    T, O, P = {"S0": s0, "S0w": s0w}, {"S0": today}, {}
    for k in SYSTEMS:
        out[k] = h.evaluate(w, k, st.systems[k], ST)
        T[k], O[k], P[k], _ = h.choose(w, st.systems[k], ST)
    # hit@1 and recall@5 only if IDEA is PASSED so far or PROMISING. Decided by recall@20 alone: Step 1 and Step 4 looked at the
    # verdict that already holds hit@1, so a hit@1 that is too low would have removed itself from the results.
    r = out["IDEA"]["recall@20"]
    first = h.verdict(out["IDEA"]["vs_S0"], r["IDEA"] > r["S0w"] + 1e-12)
    out["hit@1 and recall@5 needed by the rule"] = first == "PROMISING" or first.startswith("PASSED")
    if not out["hit@1 and recall@5 needed by the rule"]:
        for k in ("S0w", *SYSTEMS):
            out[k]["final_ranking"] = "not needed by the rule"
            own_files(f"{k}_{ST}", [])
    out["IDEA_vs_PLAIN"] = beats(w, T["IDEA"], T["PLAIN"], "the neurons help")
    out["IDEA_vs_JOINED"] = beats(w, T["IDEA"], T["JOINED"], "a separate neuron helps")
    write(f"{OUT}/result.json", out)

    place, base, per = lambda l, c: l.index(c) + 1 if c in l else None, w.base(ST), {}
    for q, conv in zip(w.qs, w.conv.tolist()):
        right = sorted(w.gold[q])
        x = per[q] = {"question": w.text(q), "conversation": conv, "right": right, "rank in BM25 and dense": {c: [place(l, c) for l in base[q]] for c in right}}
        for k in ("S0", *SYSTEMS):
            x[k] = {"setting": None if k == "S0" else [P[k][conv][0], h.option_name(P[k][conv][1])], "own list": {s: O[k][s, q] for s in SEEDS}, "merged top 20": {s: T[k][s, q][:DEPTH] for s in SEEDS},
                    "rank of the right chunks (own list, merged)": {c: {s: [place(O[k][s, q], c), place(T[k][s, q], c)] for s in SEEDS} for c in right}}
    write(f"{OUT}/per_question.json", per, None)
    say(out)
    print("wrote", f"{OUT}/result.json", f"{OUT}/per_question.json")
    return out


# ------------------------------------------------------------------ extra checks
STAGES = ("1 representation: no event", "2 activation: the event does not match (not in the top 20 by its text alone)", "2 activation: it matches, but its neuron does not fire",
          "3 ranking: its neuron fires, but the chunk is below 20 in the SNN's own list", "4 merge: in the SNN's own top 20, lost in the merge", "found")


def stage(event, rank, fires, own, merged):
    """The first stage that failed, for one seed. READ AS: an event matches if it is in the top 20 by its text alone, the measure of the
    ceiling check, so the chunks behind the first two stages are exactly those the ceiling did not count. A chunk in the merged top 20
    is found, whatever its event did."""
    if merged is not None and merged <= DEPTH:
        return STAGES[5]
    if not event:
        return STAGES[0]
    if rank is None or rank > DEPTH:
        return STAGES[1]
    return STAGES[2] if not fires else STAGES[3] if own is None or own > DEPTH else STAGES[4]


def middle(stages):
    """one stage for the three seeds: the one of at least two seeds; three different ones: the middle one"""
    return sorted(stages, key=STAGES.index)[1]


SOURCES = ("the writer's name (it stands in front of the message in the stored chunk)", "the other speaker's name", "the previous turn", "another form of a word of the message (same first 4 letters)", "none of these")


def new_words(x, event):
    """{word of the event that is not in the message: where it comes from}. READ AS: "not in the chunk" = not in the message after
    "Speaker: ", because every stored chunk starts with its writer's name; that name is counted on its own line. Different words,
    without 's and similar endings. The previous turn as the LLM saw it (first 60 words)."""
    split_ = lambda t: {sf.base(v) for v in sf.words(t)}
    writer, message = x["text"].split(": ", 1)
    other, said, prev = [p for p in x["speakers"] if p != writer], split_(message), split_(x["prev"] or "")
    out = {}
    for v in sorted(split_(event) - said):
        out[v] = SOURCES[0 if v in split_(writer) else 1 if any(v in split_(p) for p in other) else 2 if v in prev else 3 if len(v) > 3 and any(v[:4] == y[:4] for y in said) else 4]
    return out


def newness(st):
    """(d)"""
    chunks, rows = bundle_chunks(), []
    for c, e in sorted(st.event.items()):
        if e:
            rows.append(({sf.base(v) for v in sf.words(e)}, new_words(chunks[c], e)))
    out = {"events": len(rows)}
    for name, keep in (("all words", lambda v: True), ("without common words (the SNN's stop list)", lambda v: v not in STOP and len(v) > 1)):
        words, new = [sum(map(keep, a)) for a, _ in rows], [Counter(src for v, src in n.items() if keep(v)) for _, n in rows]
        total = sum(new, Counter())
        out[name] = {"different words per event": float(np.mean(words)) if rows else None, "not in the message": float(np.mean([sum(n.values()) for n in new])) if rows else None, "share that is new": sum(total.values()) / max(sum(words), 1),
                     "where the new words come from": {src: total[src] for src in SOURCES}, "events without any new word": sum(not n for n in new), "events whose only new words are names of the two speakers": sum(bool(n) and not set(n) - set(SOURCES[:2]) for n in new),
                     "events with a word from the previous turn": sum(n[SOURCES[2]] > 0 for n in new)}
    return out


def came_and_went(w, st, new, old):
    """(e): chunks that entered and left the first 20 places, in all three seeds together"""
    n = Counter({f"{a} chunks that {b}": 0 for b in ("came in", "went out") for a in ("right", "wrong")})
    n["came in, with an event"] = 0
    for (s, q), l in new.items():
        a, b = set(l[:DEPTH]), set(old[s, q][:DEPTH])
        for c in a ^ b:
            n[f"{'right' if c in w.gold[q] else 'wrong'} chunks that {'came in' if c in a else 'went out'}"] += 1
        n["came in, with an event"] += sum(bool(st.event[c]) for c in a - b)
    return dict(n)


def seconds(st, gain=1.0):
    """(f) seconds per question of the third list alone (without embedding the question), SNN seed 1"""
    w, t = st.w, {"today": [], **{k: [] for k in SYSTEMS}}
    for s in st.memories:
        m, p, ids = st.snn(s, 1), st.plain(s), {"event": st.emb[s.name]["event"][0]}
        big, j = MultiRepSNN(m, st.events(s)), rewire(m, s.chunk_ids, w.ds.X[s.chunk_ids], *st.emb[s.name]["joined"])
        for q in s.q_index:
            text, e, G = w.text(q), w.ds.Q[q], {"event": gain}
            for k, f in (("today", lambda: m.retrieve(text, e, top_k=N_EACH)), ("IDEA", lambda: big.retrieve(text, e, G)), ("PLAIN", lambda: rank_plain(p.currents(text, e), ids, G, m.theta)), ("JOINED", lambda: j.retrieve(text, e, top_k=N_EACH))):
                t0 = time.perf_counter()
                f()
                t[k].append(time.perf_counter() - t0)
    return {k: {"mean": float(np.mean(v)), "most": float(np.max(v))} for k, v in t.items()}


def material(st, T, O, P):
    """every right chunk that S0 or IDEA misses in at least 2 of 3 seeds, for (c) and for the ten examples"""
    w, chunks, raw = st.w, bundle_chunks(), {c["id"]: c for c in st.F["chunks"]}
    a, b = ({(q, c) for q, c, _ in missing_chunks(w, T[k])} for k in ("S0", "IDEA"))
    place, base, rows = lambda l, c: l.index(c) + 1 if c in l else None, w.base(ST), []
    plain = {s.name: st.plain(s, ("event", "joined")) for s in st.memories}
    for q, c in sorted(a | b):
        s, x, conv = st.of[q], chunks[c], w.ds.qs[q]["conv"]
        p, C = plain[s.name], plain[s.name].cosines(w.ds.Q[q])
        rank, rank_j, g = ranks(p.ids["event"], C["event"], c), ranks(p.ids["joined"], C["joined"], c), SETTINGS[P["IDEA"][conv][0]]
        i = np.flatnonzero(p.ids["event"] == c)
        cur = [float(st.currents["IDEA"][seed, q]["event"][i[0]]) if len(i) else None for seed in SEEDS]
        full = [float(st.currents["IDEA"][seed, q]["full"][c]) for seed in SEEDS]
        fires = [v is not None and g * v > st.theta for v in cur]
        at = {k: {"own list": [place(O[k][seed, q], c) for seed in SEEDS], "merged": [place(T[k][seed, q], c) for seed in SEEDS]} for k in ("S0", *SYSTEMS)}
        by_seed = [stage(st.event[c], rank, f, o, m) for f, o, m in zip(fires, at["IDEA"]["own list"], at["IDEA"]["merged"])]
        rows.append({"q": q, "question": w.text(q), "type": CATEGORY[w.ds.qs[q]["category"]], "conversation": conv, "chunk": c, "change": "found" if (q, c) not in b else "lost" if (q, c) not in a else "still missing",
                     "stage in IDEA": middle(by_seed), "stage by seed": by_seed, "date": x["date"], "previous": x["prev"], "text": x["text"], "event": st.event[c], "who": raw[c]["fields"]["who"], "evidence": raw[c]["fields"]["evidence"],
                     "emptied": raw[c]["emptied"], "raw answer": raw[c]["raw"][raw[c]["used"]] if raw[c]["used"] else None, "rank by the event alone": rank, "rank by the JOINED text": rank_j, "of": len(p.ids["event"]),
                     "event's current / best event": cur, "gain": g, "event's neuron fires": fires, "full chunk's current / best chunk": full, "BM25": place(base[q][0], c), "dense": place(base[q][1], c), "rank": at,
                     "settings": {k: [P[k][conv][0], h.option_name(P[k][conv][1])] for k in SYSTEMS}})
    return rows


def table(rows):
    """missing_chunks.csv: one line per chunk, the three seeds as 1/2/3, - = not in the list"""
    head = ["q", "question", "type", "chunk", "change", "stage in IDEA", "date", "text", "event", "rank by the event alone", "rank by the JOINED text", "of", "BM25", "dense"]
    three = [(k, l) for k in ("S0", *SYSTEMS) for l in ("own list", "merged")]
    with open(f"{OUT}/missing_chunks.csv.tmp", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow([*head, *(f"{k} {l}" for k, l in three)])
        for r in rows:
            wr.writerow([*("" if r[k] is None else r[k] for k in head), *("/".join(str(v or "-") for v in r["rank"][k][l]) for k, l in three)])
    os.replace(f"{OUT}/missing_chunks.csv.tmp", f"{OUT}/missing_chunks.csv")


def extras(w=None):
    need_room()
    f = f"{OUT}/result.json"
    res = load(f) if os.path.exists(f) else stop("no results: run `run` first")
    h.write_missing = lambda name, pairs: None
    w = w or world()
    st, T, O, P = Step1B(w), {"S0": w.S0(ST), "S0w": h.choose(w, {"S0": w.snn(ST)}, ST)[0]}, {"S0": w.snn(ST)}, {}
    if any(res[k] != v for k, v in st.sha.items()):
        stop("result.json belongs to other rules, answers or embeddings: run `run` again")
    for k in SYSTEMS:                                               # the same systems as in `run`
        T[k], O[k], P[k], _ = h.choose(w, st.systems[k], ST)
        if {str(c): [l, h.option_name(o)] for c, (l, o) in P[k].items()} != res[k]["chosen"] or float(w.recall(T[k]).mean(0).mean()) != res[k]["recall@20"][k]:
            stop(f"{k} is not the system of result.json")
    pairs = [*((k, "S0") for k in ("S0w", *SYSTEMS)), ("IDEA", "PLAIN"), ("IDEA", "JOINED")]
    out = {**st.sha, "(a) questions with one and with two or more right chunks": {f"{a} against {b}": split(w, T[a], T[b]) for a, b in pairs}}
    cat, R = np.array([w.ds.qs[q]["category"] for q in w.qs]), {k: w.recall(l).mean(0) for k, l in T.items()}
    out["(b) by question type"] = {CATEGORY[c]: {"questions": int((cat == c).sum()), "S0": float(R["S0"][cat == c].mean()), **{k: {"recall@20": float(R[k][cat == c].mean()), **paired(R[k][cat == c], R["S0"][cat == c])} for k in SYSTEMS}}
                                   for c in sorted(set(cat.tolist()))}
    rows = material(st, T, O, P)
    today = [r for r in rows if r["change"] != "lost"]
    count = lambda L, key: {y: sum(key(r) == y for r in L) for y in STAGES}
    no_match = [r for r in today if r["stage in IDEA"] == STAGES[1]]
    out["(c) where the missing right chunks are lost, IDEA"] = {
        "missing today": len(today), "first stage that failed": count(today, lambda r: r["stage in IDEA"]), "by seed": [count(today, lambda r, i=i: r["stage by seed"][i]) for i in range(len(SEEDS))],
        "of those whose event does not match": {"its neuron fires all the same, in at least 2 seeds": sum(sum(r["event's neuron fires"]) >= 2 for r in no_match),
                                                "in the SNN's own top 20 all the same, in at least 2 seeds": sum(sum(v is not None and v <= DEPTH for v in r["rank"]["IDEA"]["own list"]) >= 2 for r in no_match)},
        "right chunks that only IDEA misses": {"chunks": len(rows) - len(today), "stages": count([r for r in rows if r["change"] == "lost"], lambda r: r["stage in IDEA"])}}
    out["(d) how much of the event is new"] = newness(st)
    out["(e) what changed"] = {k: {"questions whose own list changed (any seed)": res[k]["questions_own_list_changed"], "questions whose merged top 20 changed (any seed)": res[k]["questions_top20_changed"],
                                   "own list, first 20 (three seeds together)": came_and_went(w, st, O[k], O["S0"]), "merged top 20 (three seeds together)": came_and_went(w, st, T[k], T["S0"])} for k in SYSTEMS}
    write(f"{OUT}/missing_chunks.json", rows)
    table(rows)
    write(f"{OUT}/extras.json", out)
    t = seconds(st)                                                 # (f): in a file of its own, because it is never the same twice
    write(f"{OUT}/seconds.json", {"seconds per question for the third list": t})
    say({**out, "(f) seconds per question for the third list": t})
    print("wrote", *(f"{OUT}/{x}" for x in ("extras.json", "missing_chunks.json", "missing_chunks.csv", "seconds.json")))
    return out


COMMANDS = {"check": (check, 1), "judge": (judge, 1), "verdict": (verdict, 2), "embed": (embed, 0), "ceiling": (ceiling, 0), "run": (run, 0), "extras": (extras, 0)}

if __name__ == "__main__":
    require_hashseed()
    name, *args = sys.argv[1:] or [""]
    if name not in COMMANDS or len(args) != COMMANDS[name][1] or args and args[0] not in ("pilot", "full"):
        raise SystemExit(__doc__)
    COMMANDS[name][0](*args)
