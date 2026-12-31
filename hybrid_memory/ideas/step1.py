"""
Step 1 of the SNN ideas: several representations per memory. Frozen rules: docs/ideas/PRE_1.md.
Results in results/ideas/step1/. STEP is pilot1, pilot2 or full.

    PYTHONHASHSEED=1 python -m hybrid_memory.ideas.step1 COMMAND

    bundle              the files for the LLM job (its answers go to results/ideas/step1/out/)
    check STEP          automatic checks of the raw answers -> fields_STEP.json
    judge STEP          the first 40 pilot chunks for the reviewer -> judge_STEP.md + .json + an empty answer file
    verdict STEP FILE   the reviewer's answers against the two limits -> verdict_STEP.json
    texts               the texts to embed -> embed/texts.json (for Colab: python embed_fields.py embed)
    embed               texts, embedding (continues if stopped), check against 50 stored chunks
    ceiling             section 3, with the luck reference -> ceiling.json; below 0.02 nothing may run
    run                 IDEA and PLAIN, 12 settings each -> result.json, per_question.json
    extras              section 6 (a)-(d), (f), seconds, and the material for (e) -> extras.json, missing_chunks.json/.csv
"""
from __future__ import annotations

import csv
import functools
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime

import numpy as np

from . import harness as h
from . import step1_fields as sf
from .harness import CONVS, DEPTH, SEEDS, World, paired, require_hashseed
from .multi_rep import FIELDS, GS, MultiRepPlain, MultiRepSNN, fire, gains, has_date, rank_plain

OUT = os.environ.get("STEP1_DIR", "results/ideas/step1")           # another folder only for a trial with invented data
TRIAL = "STEP1_DIR" in os.environ                                  # a trial prints no recall
ST = "per_conversation"
PRE, FROZEN, BUNDLE = "docs/ideas/PRE_1.md", "results/ideas/FROZEN_1.json", "results/ideas/step1/bundle"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def rules():
    """the frozen file, if it is still the frozen one"""
    if sha(PRE) != json.load(open(FROZEN))[PRE]:
        raise SystemExit(f"{PRE} is not the frozen file")
    return open(PRE, encoding="utf-8").read()


def write(path, obj, indent=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        f.write(obj if isinstance(obj, str) else json.dumps(obj, indent=indent, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ the bundle for the LLM job
def frozen_prompt(text):
    """{"system", "examples"} from the code blocks after '### Prompt'"""
    blocks = re.findall(r"^```\n(.*?)\n```$", text.split("\n### Prompt\n", 1)[1], re.S | re.M)
    system, template, *examples = blocks
    assert len(examples) == 3 and template.startswith("Date: <weekday>")
    return {"system": system, "examples": [dict(zip(("user", "assistant"), e.split("\n\n"))) for e in examples]}


def date_line(stamp):
    """'1:56 pm on 8 May, 2023' -> 'Monday, 8 May 2023'"""
    d = datetime.strptime(stamp.split(" on ", 1)[1], "%d %B, %Y")
    return f"{d:%A}, {d.day} {d:%B} {d.year}"


def tuning_chunks():
    """the chunks of LoCoMo conversations 0-2 as the LLM sees them; reads no question"""
    from ..context_text import PREV_WORDS, SRC, ContextText, cut
    chunks = json.load(open("work/chunks.json", encoding="utf-8"))
    ctx, conv = ContextText(chunks), [s["conversation"] for s in json.load(open(SRC, encoding="utf-8"))]
    out = []
    for i, c in enumerate(chunks):
        if c["conv"] in CONVS:
            prev = ctx.prev[i]
            out.append({"id": i, "date": date_line(ctx.date[i]), "speakers": [conv[c["conv"]]["speaker_a"], conv[c["conv"]]["speaker_b"]],
                        "prev": None if prev is None else cut(ctx.text[prev], PREV_WORDS), "text": c["text"]})
    assert len(out) == 1451 and all(x["text"].split(": ", 1)[0] in x["speakers"] for x in out)
    return out


def bundle():
    text = rules()
    prompt = frozen_prompt(text)
    assert all(s in text for s in (prompt["system"], *(f"{e['user']}\n\n{e['assistant']}" for e in prompt["examples"])))
    chunks = tuning_chunks()
    write(f"{BUNDLE}/chunks.json", chunks)
    write(f"{BUNDLE}/order.json", np.random.default_rng(1).permutation([x["id"] for x in chunks]).tolist(), None)
    write(f"{BUNDLE}/prompt.json", prompt)
    files = ("chunks.json", "extract.py", "order.json", "prompt.json")
    write(f"{BUNDLE}/manifest.json", {"rules": {PRE: sha(PRE)}, "files": {f: sha(f"{BUNDLE}/{f}") for f in files}})
    with zipfile.ZipFile(BUNDLE + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
        for f in (*files, "manifest.json"):
            data = open(f"{BUNDLE}/{f}", "rb").read()
            assert b"\r" not in data
            z.writestr(zipfile.ZipInfo(f"bundle/{f}", (2026, 12, 24, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    os.replace(BUNDLE + ".tmp", "results/ideas/step1/step1_bundle.zip")
    for f in (*files, "manifest.json"):
        print(sha(f"{BUNDLE}/{f}"), "", f)
    print(sha("results/ideas/step1/step1_bundle.zip"), "", "step1_bundle.zip", os.path.getsize("results/ideas/step1/step1_bundle.zip"), "bytes")


# ------------------------------------------------------------------ automatic checks
@functools.lru_cache(None)
def extractor():
    """the bundle's own extract.py, for its test of valid answers"""
    spec = importlib.util.spec_from_file_location("step1_extract", f"{BUNDLE}/extract.py")
    m, keep = importlib.util.module_from_spec(spec), sys.dont_write_bytecode
    sys.dont_write_bytecode = True                                 # nothing extra in the bundle
    spec.loader.exec_module(m)
    sys.dont_write_bytecode = keep
    return m


def bundle_chunks():
    man = load(f"{BUNDLE}/manifest.json")["files"]
    if any(sha(f"{BUNDLE}/{f}") != v for f, v in man.items()):
        raise SystemExit("a bundle file changed")
    return {x["id"]: x for x in load(f"{BUNDLE}/chunks.json")}, load(f"{BUNDLE}/order.json")


def load(path):
    return json.load(open(path, encoding="utf-8"))


def raw_answers(step):
    """(first line of the file, its rows), complete and from this bundle"""
    path = f"{OUT}/out/{step}.jsonl"
    L = [json.loads(x) for x in open(path, encoding="utf-8")]
    head, rows, order = L[0]["head"], [x for x in L if "id" in x], bundle_chunks()[1]
    ids = {"pilot1": order[:60], "pilot2": order[60:120], "full": order}[step]
    if head["step"] != step or head["manifest_sha256"] != sha(f"{BUNDLE}/manifest.json") or [r["id"] for r in rows] != ids or "batch" not in L[-1]:
        raise SystemExit(f"{path} is not a complete answer file of this bundle")
    return head, rows


def check(step):
    rules()
    head, rows = raw_answers(step)
    chunks, problem, out, n = bundle_chunks()[0], extractor().problem, [], Counter()
    for r in rows:
        assert r["first_problem"] == problem(r["first"]) and bool(r["second"]) == bool(r["first_problem"])
        assert r["second"] is None or r["second_problem"] == problem(r["second"])
        used = "first" if not r["first_problem"] else "second" if not r["second_problem"] else None
        c = sf.clean(json.loads(r[used]["text"]) if used else None, chunks[r["id"]])
        n["first try cut off"] += r["first_problem"] == "cut off"
        n["first try invalid JSON"] += r["first_problem"] == "invalid JSON"
        n["asked twice"] += r["second"] is not None
        n["no usable answer: all fields empty"] += used is None
        n["no usable answer, but an object with text around it"] += used is None and any(sf.around(r[t]["text"]) for t in ("first", "second"))
        out.append({"id": r["id"], "used": used, **c, "raw": {t: r[t] and r[t]["text"] for t in ("first", "second")}})
    filled = [set(c["neurons"]) for c in out]
    share = lambda k: {"chunks": k, "share": k / len(out)}
    counts = {"chunks": len(out), "answers": dict(n), "emptied": tally(e for c in out for e in c["emptied"]), "noted, not an error": tally(e for c in out for e in c["notes"]),
              "chunks with the field filled": {f: sum(f in x for x in filled) for f in FIELDS}, "filled fields": sum(map(len, filled)),
              "chunks with relations": sum(bool(c["fields"]["relations"]) for c in out), "chunks with evidence": sum(bool(c["fields"]["evidence"]) for c in out),
              "chunks with NO extra field": share(sum(not x for x in filled)), "chunks with only a who or time field": share(sum(bool(x) and x <= {"who", "time"} for x in filled)),
              "chunks by number of extra fields": {k: sum(len(x) == k for x in filled) for k in range(6)}}
    write(f"{OUT}/fields_{step}.json", {"step": step, "rules_sha256": sha(PRE), "answers_sha256": sha(f"{OUT}/out/{step}.jsonl"), "prompt_sha256": head["prompt_sha256"],
                                        "frozen_prompt": head["prompt_sha256"] == sha(f"{BUNDLE}/prompt.json"), "counts": counts, "chunks": out})
    print(json.dumps(counts, indent=1))


def tally(entries):
    out = {}
    for e in entries:
        k = out.setdefault(e["field"], Counter())
        k[e["kind"]] += 1
    return {f: dict(k) for f, k in sorted(out.items())}


# ------------------------------------------------------------------ quality check
JUDGE = """# Quality check of short facts ({step}, {n} messages)

An LLM read one message of a chat between two people and filled in short fields. You judge them by the text alone.

For **each filled field** (who, event, cause, result, time): is it supported by the message? **yes or no.** The message counts, with its date, its writer and the previous message to understand it.
- `who`: people the message tells something about, **other than the two people of the chat**. Those two are left out on purpose, so a missing name of theirs is not a fault.
- `event`: the main thing the message tells: something that happened, a fact, a plan or a preference.
- `cause`: why. `result`: what came of it, or what the person decided because of it. Both only if the message says so.
- `time`: when the event happened or will happen (year, month or day).

For **each message**: does `event` hold its main event, or are the fields correctly left empty (only a greeting, thanks, praise, encouragement, agreement or a question that tells nothing new about anybody)? **yes or no.**

For **each relation**: supported, yes or no. This is only reported.

Write your answers into a copy of `{answers}`: put true or false in place of every null, and a short note for every false.
"""


def judge(step):
    if step not in ("pilot1", "pilot2"):
        raise SystemExit("only a pilot is judged")
    chunks, F = bundle_chunks()[0], load(f"{OUT}/fields_{step}.json")
    items = [{**chunks[c["id"]], "fields": {f: c["fields"][f] for f in (*FIELDS, "relations", "evidence")}} for c in F["chunks"][:40]]
    blank = [{"id": x["id"], "fields": {f: None for f in FIELDS if x["fields"][f]}, "message": None, "relations": [None] * len(x["fields"]["relations"]), "note": ""} for x in items]
    md = [JUDGE.format(step=step, n=len(items), answers=f"answers_{step}_empty.json")]
    show = lambda v: "(empty)" if not v else v if isinstance(v, str) else "; ".join(e if isinstance(e, str) else json.dumps(e, ensure_ascii=False) for e in v)
    for i, x in enumerate(items, 1):
        md.append(f"\n## {i}. Message {x['id']}\n\n- Date: {x['date']}\n- People: {' and '.join(x['speakers'])}\n- Previous message: {x['prev'] or '(none)'}\n"
                  f"- **Message: {' '.join(x['text'].split())}**\n\n| field | |\n|---|---|\n" + "\n".join(f"| {f} | {show(v).replace('|', '/')} |" for f, v in x["fields"].items()))
    write(f"{OUT}/judge_{step}.json", {"step": step, "fields_sha256": sha(f"{OUT}/fields_{step}.json"), "messages": items})
    write(f"{OUT}/judge_{step}.md", "\n".join(md) + "\n")
    write(f"{OUT}/answers_{step}_empty.json", blank)
    print("wrote", *(f"{OUT}/{f}" for f in (f"judge_{step}.md", f"judge_{step}.json", f"answers_{step}_empty.json")))


def verdict(step, file):
    """at least 90% of the filled fields supported, and at least 32 of 40 messages"""
    J, A = load(f"{OUT}/judge_{step}.json"), load(file)
    assert J["fields_sha256"] == sha(f"{OUT}/fields_{step}.json"), "the fields changed after the reviewer's file was made"
    assert [a["id"] for a in A] == [x["id"] for x in J["messages"]] and len(A) == 40, "not the 40 messages"
    by = {f: [0, 0] for f in FIELDS}
    for a, x in zip(A, J["messages"]):
        assert set(a["fields"]) == {f for f in FIELDS if x["fields"][f]} and len(a["relations"]) == len(x["fields"]["relations"]), f"message {a['id']}: other fields"
        assert all(type(v) is bool for v in (*a["fields"].values(), a["message"], *a["relations"])), f"message {a['id']}: an answer is missing"
        for f, v in a["fields"].items():
            by[f][0] += v
            by[f][1] += 1
    yes, filled, good = sum(v[0] for v in by.values()), sum(v[1] for v in by.values()), sum(a["message"] for a in A)
    rel = [v for a in A for v in a["relations"]]
    ok = filled > 0 and yes * 10 >= filled * 9 and good >= 32
    write(f"{OUT}/verdict_{step}.json", {
        "step": step, "passed": ok, "fields supported": yes, "fields filled": filled, "share": yes / filled if filled else None, "needed": "90% of the fields and 32 of 40 messages",
        "messages right": good, "by field (supported, filled)": by, "relations (supported, all), reported only": [sum(rel), len(rel)],
        "prompt_sha256": load(f"{OUT}/fields_{step}.json")["prompt_sha256"], "answers_sha256": sha(file), "wrong": [a for a in A if not (a["message"] and all(a["fields"].values()))]})
    print(f"{yes} of {filled} filled fields supported ({yes / max(filled, 1):.1%}), {good} of 40 messages right: {'PASSED' if ok else 'FAILED'}")


def need_quality(prompt):
    """a pilot with the same prompt has passed its quality check"""
    V = [load(f) for f in (f"{OUT}/verdict_{p}.json" for p in ("pilot1", "pilot2")) if os.path.exists(f)]
    if not any(v["passed"] and v["prompt_sha256"] == prompt for v in V):
        raise SystemExit("STOP: no pilot with this prompt has passed the quality check")


# ------------------------------------------------------------------ embeddings
def full_fields():
    F = load(f"{OUT}/fields_full.json")
    assert F["answers_sha256"] == sha(f"{OUT}/out/full.jsonl") and F["rules_sha256"] == sha(PRE)
    need_quality(F["prompt_sha256"])
    return F


def texts():
    F, chunks = full_fields(), bundle_chunks()[0]
    probe = sorted(np.random.default_rng(1).choice(len(chunks), 50, replace=False).tolist())
    T = [c["neurons"][f] for c in F["chunks"] for f in FIELDS if f in c["neurons"]] + [sf.joined(c["neurons"]) for c in F["chunks"] if c["neurons"]]
    T = [chunks[i]["text"] for i in probe] + list(dict.fromkeys(T))
    write(f"{OUT}/embed/texts.json", {"stored_chunks_for_the_check": probe, "texts": T})
    print(f"{OUT}/embed/texts.json: 50 stored chunks and {len(T) - 50} different field texts, sha256 {sha(f'{OUT}/embed/texts.json')}")
    return probe, T


def embed():
    os.environ["HF_HUB_OFFLINE"] = "1"                             # the model is on this computer
    from . import embed_fields
    probe, T = texts()
    embed_fields.main(f"{OUT}/embed")
    E, stored = np.fromfile(f"{OUT}/embed/emb.f32", np.float32).reshape(len(T), -1), np.fromfile("work/emb.f32", np.float32).reshape(-1, 1024)[probe]
    cos = (E[:50].astype(float) * stored).sum(1) / np.linalg.norm(E[:50].astype(float), axis=1) / np.linalg.norm(stored.astype(float), axis=1)
    ok = bool(cos.min() >= .9999)
    write(f"{OUT}/embed/check.json", {"ok": ok, "lowest cosine of 50 stored chunks": float(cos.min()), "largest difference of a number": float(np.abs(E[:50] - stored).max()),
                                      "embeddings_sha256": sha(f"{OUT}/embed/emb.f32"), "texts_sha256": sha(f"{OUT}/embed/texts.json")})
    print("lowest cosine with the stored embeddings:", cos.min(), "ok" if ok else "STOP: not the same embeddings")
    if not ok:
        raise SystemExit(1)


class Step1:
    """fields, embeddings and today's SNNs of the three memories"""

    def __init__(self, w):
        self.w, self.F, ck = w, full_fields(), load(f"{OUT}/embed/check.json")
        D = f"{OUT}/embed"
        if not ck["ok"] or ck["embeddings_sha256"] != sha(f"{D}/emb.f32") or ck["texts_sha256"] != sha(f"{D}/texts.json"):
            raise SystemExit("the embeddings have not passed their check: run `embed`")
        T = load(f"{D}/texts.json")["texts"]
        row, E = {t: i for i, t in reversed(list(enumerate(T)))}, np.fromfile(f"{D}/emb.f32", np.float32).reshape(len(T), -1)
        self.neurons = {c["id"]: c["neurons"] for c in self.F["chunks"]}
        self.memories, self.key = w.ds.settings[ST], h._sha(ck["embeddings_sha256"], ck["texts_sha256"], self.F["answers_sha256"], w._data, *(
            open(f"hybrid_memory/ideas/{m}.py", "rb").read() for m in ("multi_rep", "step1_fields")))
        self.fields, self.joined = {}, {}
        for s in self.memories:
            pack = lambda text: (lambda I: (np.array([i for i, _ in I], np.int64), E[[row[t] for _, t in I]]))([(int(c), t) for c in sorted(s.chunk_ids) for t in [text(self.neurons[c])] if t])
            self.fields[s.name] = {f: pack(lambda n, f=f: n.get(f)) for f in FIELDS}
            self.joined[s.name] = {"joined": pack(lambda n: n and sf.joined(n))}
        self.of = {q: s for s in self.memories for q in s.q_index}

    def snn(self, s, seed):
        from ..hybrid_benchmark import snn_kwargs
        from ..retrievers import snn_for
        return snn_for(self.w.ds, s, seed=seed, **snn_kwargs(h.tuned()[ST]))

    @functools.cached_property
    def currents(self):
        """{"IDEA" / "PLAIN": {(seed, q): {field: values}}}; the SNN's are kept on disk"""
        w, out = self.w, {"IDEA": {}, "PLAIN": {}}
        for s in self.memories:
            fields, qs = {**self.fields[s.name], **self.joined[s.name]}, s.q_index
            p = MultiRepPlain(s.chunk_ids, w.ds.X[s.chunk_ids], fields)
            for q in qs:
                x = p.currents(w.text(q), w.ds.Q[q])
                out["PLAIN"].update({(seed, q): x for seed in SEEDS})
            for seed in SEEDS:
                f = f"{OUT}/cache/currents_{s.name}_s{seed}_{self.key[:16]}.npz"
                if not os.path.exists(f):
                    m = MultiRepSNN(self.snn(s, seed), fields)
                    X = [m.currents(w.text(q), w.ds.Q[q]) for q in qs]
                    os.makedirs(os.path.dirname(f), exist_ok=True)
                    np.savez(f + ".tmp.npz", lif=[m.m.theta, m.m.tau], **{k: np.array([x[k] for x in X]) for k in X[0]})
                    os.replace(f + ".tmp.npz", f)
                with np.load(f) as z:
                    Z = {k: z[k] for k in z.files}
                self.theta, self.tau = Z.pop("lif").tolist()
                out["IDEA"].update({(seed, q): {k: v[i] for k, v in Z.items()} for i, q in enumerate(qs)})
        return out

    def lists(self, kind, g, gate=False, fields=FIELDS):
        """{(seed, q): own list} of one setting"""
        w, out, X = self.w, {}, self.currents[kind]
        for q in w.qs:
            name = self.of[q].name
            ids = {f: i for f, (i, _) in {**self.fields[name], **self.joined[name]}.items()}
            G = gains(w.text(q), g, gate, fields)
            for seed in SEEDS:
                if kind == "PLAIN" and seed != SEEDS[0]:
                    out[seed, q] = out[SEEDS[0], q]
                else:
                    r = fire(X[seed, q], ids, G, self.theta, self.tau) if kind == "IDEA" else rank_plain(X[seed, q], ids, G, self.theta)
                    out[seed, q] = [c for c, _ in r]
        return out


SETTINGS_12 = {f"g {g}, gate {'on' if gate else 'off'}": (g, gate) for g in GS for gate in (False, True)}   # x merge x1, R = 12, in PRE_1's order


# ------------------------------------------------------------------ ceiling
def missing_chunks(w, tops):
    """[(q, chunk, seeds in which it is not in the top 20)] for right chunks missing in at least 2 of 3 seeds"""
    n = {(q, c): sum(c not in tops[s, q][:DEPTH] for s in SEEDS) for q in w.qs for c in sorted(w.gold[q])}
    return [(q, c, k) for (q, c), k in n.items() if k >= 2]


def ranks(ids, x, chunk):
    """place of a chunk among the chunks with this field; None if it has none. Equal: smaller number first"""
    i = np.flatnonzero(ids == chunk)
    return None if not len(i) else int(1 + (x > x[i[0]]).sum() + ((x == x[i[0]]) & (ids < chunk)).sum())


def ceiling_ranks(st, p, qs, chunks):
    """[question of qs][chunk] -> {field: rank, "best new field": rank}"""
    out = []
    for q in qs:
        C = p.cosines(st.w.ds.Q[q])
        use = [f for f in FIELDS if (f != "time" or has_date(st.w.text(q))) and len(p.ids[f])]
        best = np.full(p.n, -np.inf)
        for f in use:
            best[p.ids[f]] = np.maximum(best[p.ids[f]], C[f])
        some = np.flatnonzero(np.isfinite(best))
        out.append([{**{f: ranks(p.ids[f], C[f], c) for f in use}, "best new field": ranks(some, best[some], c)} for c in chunks])
    return out


def ceiling():
    w = World()
    st = Step1(w)
    miss = missing_chunks(w, w.S0(ST))
    assert len(miss) == 130, len(miss)
    rng, swaps, rows, lucky = np.random.default_rng(1), 200, [], {k: np.zeros(200) for k in ("chunks", "gain", *FIELDS)}
    value = {(q, c): k / len(SEEDS) / len(w.gold[q]) / len(w.qs) for q, c, k in miss}             # recall@20 is a mean over seeds
    top = lambda r, f: r.get(f) is not None and r[f] <= DEPTH
    for s in st.memories:
        p, qs, mine = MultiRepPlain(s.chunk_ids, w.ds.X[s.chunk_ids], st.fields[s.name]), s.q_index, [(q, c, k) for q, c, k in miss if q in s.gold]
        R, at = ceiling_ranks(st, p, qs, [c for _, c, _ in mine]), {q: i for i, q in enumerate(qs)}
        for j, (q, c, k) in enumerate(mine):
            r = R[at[q]][j]
            rows.append({"q": q, "chunk": c, "seeds missing": k, "fields": st.neurons[c], "rank": r, "found": any(top(r, f) for f in FIELDS), "value": value[q, c]})
        hit = np.array([[[top(r, f) for f in FIELDS] for r in line] for line in R]).reshape(len(qs), len(mine), len(FIELDS))
        val, own = np.array([value[q, c] for q, c, _ in mine]), np.array([at[q] for q, _, _ in mine], int)
        for t in range(swaps):                                     # every question gets the fields' ranks of another question
            o = rng.permutation(len(qs))
            other = np.empty(len(qs), int)
            other[o] = np.roll(o, 1)
            H = hit[other[own], np.arange(len(mine))]
            lucky["chunks"][t] += H.any(1).sum()
            lucky["gain"][t] += val @ H.any(1)
            for i, f in enumerate(FIELDS):
                lucky[f][t] += H[:, i].sum()
    got = [r for r in rows if r["found"]]
    gain, simple = sum(r["value"] for r in got), sum(1 / len(w.gold[r["q"]]) for r in got) / len(w.qs)
    out = {"missing right chunks": len(rows), "found by at least one new field": len(got), "ceiling": gain, "ceiling if every chunk counted for all three seeds": simple, "needed": .02,
           "decision": "GO ON" if gain >= .02 else "NO ROOM", "by field (in the top 20)": {f: sum(top(r["rank"], f) for r in rows) for f in FIELDS},
           "in the top 20 by its best new field": sum(top(r["rank"], "best new field") for r in rows), "missing chunks without any new field": sum(not r["fields"] for r in rows),
           "missing chunks that have the field": {f: sum(f in r["fields"] for r in rows) for f in FIELDS}, "chunks with the field, by conversation": {f: [len(st.fields[s.name][f][0]) for s in st.memories] for f in FIELDS},
           "luck (mean of 200 swaps)": {k: float(v.mean()) for k, v in lucky.items()}, "luck, 95% of swaps": {k: np.quantile(v, [.025, .975]).tolist() for k, v in lucky.items()},
           "answers_sha256": st.F["answers_sha256"], "chunks": rows}
    write(f"{OUT}/ceiling.json", out)
    say({k: v for k, v in out.items() if k != "chunks"})
    if (gain >= .02) != (simple >= .02):
        print("NOTE: the two ways to count the ceiling fall on different sides of 0.02")


def say(x):
    print("trial with invented data: numbers are not shown" if TRIAL else json.dumps(x, indent=1), flush=True)


# ------------------------------------------------------------------ IDEA and PLAIN
def own_files(name, pairs):
    """the harness writes lists of pairs without a score; in this step they stay in this step's folder"""
    f = f"{OUT}/missing_pairs_{name}.csv".replace(" ", "_")
    if pairs:
        write(f, "".join(f"{a},{b},{c}\n" for a, b, c in [("q", "c", "format"), *pairs]))
        return f
    if os.path.exists(f):
        os.remove(f)
    return None


def settings(st, kind, fields=FIELDS):
    return {label: st.lists(kind, g, gate, fields) for label, (g, gate) in SETTINGS_12.items()}


def run():
    w, t0 = World(), time.time()
    st = Step1(w)
    C = load(f"{OUT}/ceiling.json")
    if C["decision"] != "GO ON" or C["answers_sha256"] != st.F["answers_sha256"]:
        raise SystemExit("STOP: NO ROOM, or no ceiling check for these fields")
    keys, today, zero = [(s, q) for s in SEEDS for q in w.qs], w.snn(ST), st.lists("IDEA", 0.0)
    differ = sum(zero[k] != today[k] for k in keys)
    if differ:
        raise SystemExit(f"STOP: with g = 0, {differ} of {len(keys)} lists are not today's")
    h.write_missing = own_files
    out, T, O, P = {"rules_sha256": sha(PRE), "answers_sha256": st.F["answers_sha256"], "lists that differ from today's with g = 0": differ, "of": len(keys)}, {}, {}, {}
    for kind in ("IDEA", "PLAIN"):
        S = settings(st, kind)
        out[kind] = h.evaluate(w, kind, S, ST)
        T[kind], O[kind], P[kind], _ = h.choose(w, S, ST)
    wanted = out["IDEA"]["verdict"] == "PROMISING" or out["IDEA"]["verdict"].startswith("PASSED")
    for kind in ("IDEA", "PLAIN"):
        if not wanted:                                             # hit@1 and recall@5 only if IDEA is PASSED so far or PROMISING
            out[kind]["final_ranking"] = "not needed by the rule"
            own_files(f"{kind}_{ST}", [])
    d = paired(w.recall(T["IDEA"]).mean(0), w.recall(T["PLAIN"]).mean(0))
    out["IDEA_vs_PLAIN"] = {**d, "the neurons help": bool(round(d["gain"], 12) >= .01 and d["ci"][0] > 0 and d["p"] < .05)}
    out["seconds for this run"] = round(time.time() - t0, 1)
    write(f"{OUT}/result.json", out)
    s0, base = w.S0(ST), w.base(ST)
    place = lambda l, c: l.index(c) + 1 if c in l else None
    per = {}
    for i, q in enumerate(w.qs):
        sys_ = {"S0": (today, s0), **{k: (O[k], T[k]) for k in ("IDEA", "PLAIN")}}
        per[q] = {"question": w.text(q), "conversation": int(w.conv[i]), "right": sorted(w.gold[q]),
                  **{k: {"setting": None if k == "S0" else [P[k][int(w.conv[i])][0], h.option_name(P[k][int(w.conv[i])][1])], "own list": {s: a[s, q] for s in SEEDS},
                         "merged top 20": {s: b[s, q][:DEPTH] for s in SEEDS}, "rank of the right chunks (own list, merged)": {c: {s: [place(a[s, q], c), place(b[s, q], c)] for s in SEEDS} for c in sorted(w.gold[q])}}
                     for k, (a, b) in sys_.items()}, "rank in BM25 and dense": {c: [place(l, c) for l in base[q]] for c in sorted(w.gold[q])}}
    write(f"{OUT}/per_question.json", per, None)
    say({k: v for k, v in out.items()})
    print("wrote", f"{OUT}/result.json", f"{OUT}/per_question.json")


# ------------------------------------------------------------------ extra checks
def seconds(st):
    """seconds per question of the SNN part alone (without embedding the question), seed 1, today and changed"""
    w, t = st.w, {"today": [], "changed": []}
    for s in st.memories:
        m = st.snn(s, 1)
        big = MultiRepSNN(m, st.fields[s.name])
        for q in s.q_index:
            text, e = w.text(q), w.ds.Q[q]
            for k, f in (("today", lambda: m.retrieve(text, e, top_k=50)), ("changed", lambda: big.retrieve(text, e, gains(text, 1.0, True)))):
                t0 = time.perf_counter()
                f()
                t[k].append(time.perf_counter() - t0)
    return {k: {"mean": float(np.mean(v)), "most": float(np.max(v))} for k, v in t.items()}


def extras():
    from .step0 import CATEGORY
    w = World()
    st, res = Step1(w), load(f"{OUT}/result.json")
    assert res["answers_sha256"] == st.F["answers_sha256"], "run `run` first"
    h.write_missing = lambda name, pairs: None
    keys, s0, r0 = [(s, q) for s in SEEDS for q in w.qs], w.S0(ST), w.recall(w.S0(ST)).mean(0)
    top, own, pick, _ = h.choose(w, settings(st, "IDEA"), ST)
    r = w.recall(top).mean(0)
    s0w = h.choose(w, {"S0": w.snn(ST)}, ST)[0]
    short = lambda x: {k: x[k] for k in ("recall@20", "vs_S0", "new_finds", "losses", "questions_top20_changed", "verdict", "chosen", "recall@20_all_settings") if k in x}

    out = {"(a) one field removed": {}}
    of = {q: pick[int(c)] for q, c in zip(w.qs, w.conv)}
    for f in FIELDS:
        rest = tuple(x for x in FIELDS if x != f)
        L = {label: st.lists("IDEA", *SETTINGS_12[label], rest) for label in {p[0] for p in pick.values()}}
        O = {k: L[of[k[1]][0]][k] for k in keys}
        M = {(s, q): h.merge((*w.base(ST)[q], O[s, q]), ST, of[q][1]) for s, q in keys}
        out["(a) one field removed"][f] = {**short(h.compare(w, M, ST, O, f"without {f}", s0w)), "vs_IDEA": paired(w.recall(M).mean(0), r)}

    J = {f"g {g}": st.lists("IDEA", g, False, ("joined",)) for g in GS}
    out["(b) one neuron with all field texts"] = {**short(h.evaluate(w, "JOINED", J, ST)), "vs_IDEA": paired(w.recall(h.choose(w, J, ST)[0]).mean(0), r)}

    n = {c: len(x) for c, x in st.neurons.items()}
    new = [(q, c) for s, q in keys for c in set(top[s, q][:DEPTH]) - set(s0[s, q][:DEPTH])]
    mean = lambda L: {"mean number of extra fields": float(np.mean([n[c] for c in L])) if L else None, "n (three seeds)": len(L)}
    out["(c) extra fields per chunk"] = {"new finds": mean([c for q, c in new if c in w.gold[q]]), "wrong chunks that came in": mean([c for q, c in new if c not in w.gold[q]]),
                                         "all chunks": {"mean number of extra fields": float(np.mean(list(n.values()))), "n": len(n)}}
    cat = np.array([w.ds.qs[q]["category"] for q in w.qs])
    out["(d) by question type"] = {CATEGORY[c]: {"questions": int((cat == c).sum()), "S0": float(r0[cat == c].mean()), "IDEA": float(r[cat == c].mean()), **paired(r[cat == c], r0[cat == c])}
                                   for c in sorted(set(cat.tolist()))}
    out["(f) questions that changed"] = {k: {"own list": res[k]["questions_own_list_changed"], "merged top 20": res[k]["questions_top20_changed"]} for k in ("IDEA", "PLAIN")}
    out["seconds per question, SNN part"] = seconds(st)
    out["missing chunks"] = material(st, top, own, pick, s0, CATEGORY)
    write(f"{OUT}/extras.json", out)
    say(out)
    print("wrote", f"{OUT}/extras.json", f"{OUT}/missing_chunks.json", f"{OUT}/missing_chunks.csv")


def material(st, top, own, pick, s0, names):
    """for (e) and the examples: every right chunk that S0 or IDEA misses in at least 2 of 3 seeds"""
    w, chunks, raw = st.w, bundle_chunks()[0], {c["id"]: c for c in st.F["chunks"]}
    a, b = ({(q, c) for q, c, _ in missing_chunks(w, t)} for t in (s0, top))
    today, base, X = w.snn(ST), w.base(ST), st.currents["IDEA"]
    place = lambda l, c: l.index(c) + 1 if c in l else None
    plain = {s.name: MultiRepPlain(s.chunk_ids, w.ds.X[s.chunk_ids], st.fields[s.name]) for s in st.memories}
    rows = []
    for q, c in sorted(a | b):
        s, x = st.of[q], chunks[c]
        label, option = pick[w.ds.qs[q]["conv"]]
        G = gains(w.text(q), *SETTINGS_12[label])
        R = ceiling_ranks(st, plain[s.name], [q], [c])[0][0]
        F = {}
        for f in st.neurons[c]:
            i = int(np.flatnonzero(st.fields[s.name][f][0] == c)[0])
            cur = [float(X[seed, q][f][i]) for seed in SEEDS]
            F[f] = {"text": st.neurons[c][f], "rank by this field": R.get(f), "of": len(st.fields[s.name][f][0]), "gain": G.get(f, 0.0), "current / best of the field": cur,
                    "fires in seeds": sum(G.get(f, 0.0) * v > st.theta for v in cur)}
        O, M = [place(own[s_, q], c) for s_ in SEEDS], [place(top[s_, q], c) for s_ in SEEDS]
        two = lambda L, d: sum(v is not None and v <= d for v in L) >= 2
        where = ("in the top 20" if two(M, DEPTH) else "in the changed SNN's top 20, lost in the merge" if two(O, DEPTH) else "no extra field" if not F else
                 "no new neuron of the chunk fires" if not any(v["fires in seeds"] >= 2 for v in F.values()) else "a new neuron fires, but the chunk is below 20 in the SNN's list")
        rows.append({"q": q, "question": w.text(q), "type": names[w.ds.qs[q]["category"]], "chunk": c, "change": "found" if (q, c) not in b else "lost" if (q, c) not in a else "still missing",
                     "where in IDEA": where, "date": x["date"], "previous": x["prev"], "text": x["text"], "fields": F, "emptied": raw[c]["emptied"], "raw answer": raw[c]["raw"][raw[c]["used"]] if raw[c]["used"] else None,
                     "setting": [label, h.option_name(option)], "rank": {"BM25": place(base[q][0], c), "dense": place(base[q][1], c), "SNN today": [place(today[s_, q], c) for s_ in SEEDS],
                                                                       "merged today": [place(s0[s_, q], c) for s_ in SEEDS], "SNN changed": O, "merged changed": M}})
    write(f"{OUT}/missing_chunks.json", rows)
    with open(f"{OUT}/missing_chunks.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["q", "question", "type", "chunk", "change", "where in IDEA", "date", "text", *FIELDS, *(f"rank by {f_}" for f_ in FIELDS), *rows[0]["rank"]] if rows else ["q"])
        for r in rows:
            wr.writerow([*(r[k] for k in ("q", "question", "type", "chunk", "change", "where in IDEA", "date", "text")), *(r["fields"].get(f_, {}).get("text", "") for f_ in FIELDS),
                         *(r["fields"].get(f_, {}).get("rank by this field") or "" for f_ in FIELDS), *("/".join(str(k or "-") for k in v) if isinstance(v, list) else v or "-" for v in r["rank"].values())])
    return {"change": dict(Counter(r["change"] for r in rows)), "where the still missing and lost ones are": dict(Counter(r["where in IDEA"] for r in rows if r["change"] != "found"))}


COMMANDS = {f.__name__: f for f in (bundle, check, judge, verdict, texts, embed, ceiling, run, extras)}

if __name__ == "__main__":
    require_hashseed()
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(__doc__)
    COMMANDS[sys.argv[1]](*sys.argv[2:])
