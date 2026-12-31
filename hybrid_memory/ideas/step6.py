"""
Step 6 of the SNN ideas, first part: how many questions ask about order, and how much could links in time gain?
Frozen rules: docs/ideas/PRE_6.md. Results in results/ideas/step6/. LoCoMo conversations 0-2, one memory per
conversation. No model is loaded, nothing is scored, and no changed system is built.

    PYTHONHASHSEED=1 python -m hybrid_memory.ideas.step6 COMMAND

    count       section 1 -> questions.json, review40.md, review40.json (empty answers)
    ceiling     sections 3 to 5 -> ceiling.json, rows.json, starts.md, starts.json (empty answers)
    answers     after the reviewer has filled in starts.json: the ceiling through starting chunks that are about the
                event (section 4, point 2) -> starts_ceiling.json
The reviewer fills in review40.json and starts.json in place; a file with answers is never overwritten.

How the rules were read where they leave room (written before any result; word rule and links: see order.py):
 - Everything is counted for each SNN seed with that seed's first 3 chunks and that seed's topics, then averaged.
 - The ceiling is a sum of 1 / (right chunks of the question), as in Step 4. "Within" = divided by the questions of
   the kind or group instead of 383.
 - Perfect starting chunks: all other right chunks of the question, also when there are more than 3.
 - Direction: each right chunk counts once per seed, on the side where more of the first 3 chunks put it; equal =
   "both alike", left out of the test. The seeds are tested one by one, because they are the same questions.
   Counted by pairs (right chunk, starting chunk) too, but those are not independent, so their p is too small.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.stats import binomtest

from ..hybrid_benchmark import snn_kwargs
from ..retrievers import snn_for
from . import harness as h
from .harness import DEPTH, SEEDS, World, require_hashseed
from .order import BETWEEN, EXPECTED, KINDS, WITHIN, Links, begins_with_when, kind_of, names_of, topics_of
from .step4 import LUCKY, group, load, lucky_chunks, missing_chunks, sha, write

OUT, ST = "results/ideas/step6", "per_conversation"
PRE, FROZEN = "docs/ideas/PRE_6.md", "results/ideas/FROZEN_6.json"
FEWEST, NEEDED, NEEDED_WITHIN, STARTS = 30, 0.02, 0.05, 3
ORDER, TYPES = "all order questions", {"any link": (WITHIN, BETWEEN), WITHIN: (WITHIN,), BETWEEN: (BETWEEN,)}
ANSWERS = ("is the kind right", "does it really ask about order or a reason", "is one of them about the event the question starts from", "which ones (1, 2, 3)")


def rules():
    if sha(PRE) != load(FROZEN)[PRE]:
        raise SystemExit(f"{PRE} is not the frozen file")
    return sha(PRE)


def write_text(path, lines):
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(path + ".tmp", path)
    print("wrote", path, flush=True)


def write_empty(path, rows):
    """an answer file; one that is already filled in stays"""
    if os.path.exists(path) and any(r.get(a) is not None for r in load(path) for a in ANSWERS):
        print("kept", path, "(it holds answers)", flush=True)
    else:
        write(path, rows)


# ------------------------------------------------------------------ count
def count(w=None):
    r_sha, w = rules(), w or World()
    rows = []
    for q, conv in zip(w.qs, w.conv.tolist()):
        kind, cue, found = kind_of(w.text(q))
        rows.append({"q": q, "conversation": conv, "question": w.text(q), "kind": kind, "cue that decided": cue, "all cues": [list(x) for x in found], "begins with When": begins_with_when(w.text(q))})
    of = {k: [r for r in rows if r["kind"] == k] for k in KINDS}
    order = [r for r in rows if r["kind"] != "None"]
    when = [r for r in rows if r["begins with When"]]
    held = [r for r in when if r["all cues"]]
    per = lambda some: {"all": len(some), **{f"conversation {c}": sum(r["conversation"] == c for r in some) for c in h.CONVS}}
    cue_words = sorted({r["cue that decided"] for r in order})
    rng = np.random.default_rng(1)                                                                # one generator for all kinds, in the order of KINDS
    pick = lambda g, some, n: [some[i] for i in sorted(g.choice(len(some), min(n, len(some)), replace=False).tolist())]
    show = lambda r: {"q": r["q"], "question": r["question"], "cue": r["cue that decided"]}
    out = {"rules_sha256": r_sha, "questions": len(rows), "order questions (Why + Before + After)": per(order), "at least 30": len(order) >= FEWEST,
           "kinds": {k: per(v) for k, v in of.items()}, "cue that decided": {k: {c: sum(r["cue that decided"] == c for r in v) for c in cue_words if any(r["cue that decided"] == c for r in v)} for k, v in of.items() if k != "None"},
           "order questions with two or more cues": sum(len(r["all cues"]) > 1 for r in order), "begins with When": per(when),
           "begins with When and holds a cue": {**per(held), "questions": [{"q": r["q"], "question": r["question"], "cues": r["all cues"]} for r in held]},
           "5 examples of each kind": {k: [show(r) for r in pick(rng, v, 5)] for k, v in of.items()}, "every question": rows}
    write(f"{OUT}/questions.json", out)
    rng = np.random.default_rng(1)
    some = pick(rng, order, FEWEST)
    some = sorted(some + pick(rng, of["None"], 40 - len(some)), key=lambda r: r["q"])
    write_empty(f"{OUT}/review40.json", [{**show(r), "kind": r["kind"], ANSWERS[0]: None, ANSWERS[1]: None, "note": ""} for r in some])
    write_text(f"{OUT}/review40.md", ["# 40 questions for the reviewer (Step 6, word rule)", "",
                                      "Word rule: `docs/ideas/PRE_6.md`, section 1. Fill in `review40.json` in place, with true or false:",
                                      f'1. "{ANSWERS[0]}": did the word rule choose the right kind (Why, Before, After, None)?', f'2. "{ANSWERS[1]}": is the order of events, or a reason, needed to answer it?', "",
                                      "| no. | q | question | kind | cue |", "|---|---|---|---|---|",
                                      *(f'| {i} | {r["q"]} | {" ".join(r["question"].split()).replace("|", "/")} | {r["kind"]} | {r["cue that decided"] or "-"} |' for i, r in enumerate(some, 1))])
    return out


# ------------------------------------------------------------------ the check, on any data
class Check:
    """w: qs, gold, S0(setting), memory(setting, q). kind: {q: kind}. links(seed, q) -> Links of the question's
    conversation. at(chunk) -> the chunk's place in its conversation, from 0."""

    def __init__(self, w, kind, links, at):
        self.w, self.kind, self.links, self.at, self.s0 = w, kind, links, at, w.S0(ST)
        self.miss = [x for x in missing_chunks(w) if kind[x[0]] != "None"]

    def starts(self, seed, q):
        return self.s0[seed, q][:STARTS]

    def hops(self, seed, q, starts, c):
        """every link, in either direction, from a starting chunk to chunk c"""
        L, b = self.links(seed, q), self.at(c)
        return [{"from": a, "side": side, "type": L.to(self.at(a), side)[b], "turns": b - self.at(a)} for a in starts for side in ("later", "earlier") if b in L.to(self.at(a), side)]

    def reached(self, seed, q, starts, c, types=TYPES["any link"]):
        """does a link in the expected direction lead from one of the starting chunks to c?"""
        return any(x["side"] == EXPECTED[self.kind[q]] and x["type"] in types for x in self.hops(seed, q, starts, c))

    def tally(self, qs, hit, seeds=SEEDS):
        """qs: the questions of this split; hit(seed, q, c) -> reached?"""
        M = [(q, c, [s for s in sd if s in seeds]) for q, c, sd in self.miss if q in qs]
        got = [(s, q, c) for q, c, sd in M for s in sd if hit(s, q, c)]
        times = {}
        for s, q, c in got:
            times[q, c] = times.get((q, c), 0) + 1
        gain = sum(1 / len(self.w.gold[q]) for _, q, _ in got) / len(seeds)
        return {"reached, per seed": [sum(s == x for x, *_ in got) for s in seeds], "reached, mean of the seeds": len(got) / len(seeds), "chunks reached in at least 1 seed": len(times),
                "in at least 2 seeds": sum(v > 1 for v in times.values()), "ceiling over all questions": gain / len(self.w.qs), "ceiling within these questions": gain / max(len(qs), 1)}

    def ceilings(self, qs):
        """section 4 for one split; qs: its order questions"""
        right = lambda s, q: [a for a in self.starts(s, q) if a in self.w.gold[q]]
        several = {q for q in qs if len(self.w.gold[q]) > 1}
        M = [(q, c, sd) for q, c, sd in self.miss if q in qs]
        return {"questions": len(qs), "right chunks": sum(len(self.w.gold[q]) for q in qs), "missing right chunks": len(M), "missing, per seed": [sum(s in sd for *_, sd in M) for s in SEEDS],
                "questions with a missing right chunk": len({q for q, *_ in M}),
                **{name: self.tally(qs, lambda s, q, c: self.reached(s, q, self.starts(s, q), c, types)) for name, types in TYPES.items()},
                "only through starting chunks that are right chunks": self.tally(qs, lambda s, q, c: self.reached(s, q, right(s, q), c)),
                "perfect starting chunks (the other right chunks)": {"questions with two or more right chunks": len(several), "missing right chunks": sum(q in several for q, *_ in M),
                                                                     **{name: self.tally(several, lambda s, q, c: self.reached(s, q, sorted(self.w.gold[q] - {c}), c, types)) for name, types in TYPES.items()}}}

    def right_starts(self, qs):
        """how often one of the first 3 chunks is a right chunk"""
        lack = {q for q, *_ in self.miss if q in qs}
        share = lambda some: {"questions": len(some), "per seed": [sum(bool(set(self.starts(s, q)) & self.w.gold[q]) for q in some) for s in SEEDS],
                              "share, mean of the seeds": sum(bool(set(self.starts(s, q)) & self.w.gold[q]) for q in some for s in SEEDS) / len(SEEDS) / len(some) if some else None}
        return {"all": share(qs), "with a missing right chunk": share(lack)}

    def luck(self, qs, wrong):
        """wrong: {(q, right chunk): 20 random wrong chunks}"""
        M = [(q, c, s) for q, c, sd in self.miss if q in qs for s in sd]
        out = {}
        for name, types in TYPES.items():
            go = lambda s, q, c: self.reached(s, q, self.starts(s, q), c, types)
            a, b = [go(s, q, c) for q, c, s in M], [go(s, q, x) for q, c, s in M for x in wrong[q, c]]
            out[name] = {n: {"pairs (chunk, seed)": len(v), "reached": sum(v), "part": sum(v) / len(v) if v else None} for n, v in (("missing right chunks", a), ("random wrong chunks", b))}
        return out

    def votes(self, seed, q, c, expected):
        """{measure: (starting chunks that have c on the expected side, on the other side)}"""
        hops, starts = self.hops(seed, q, self.starts(seed, q), c), self.starts(seed, q)
        later = [self.at(c) > self.at(a) for a in starts]
        out = {"within 5 turns": [x["side"] for x in hops if x["type"] == WITHIN], "through links between sessions": [x["side"] for x in hops if x["type"] == BETWEEN],
               "whole conversation": ["later" if x else "earlier" for x in later]}
        return {k: (sum(x == expected for x in v), sum(x != expected for x in v)) for k, v in out.items()}

    def direction(self, qs):
        """section 5 for one split of the questions"""
        out = {}
        V = {s: [self.votes(s, q, c, EXPECTED.get(self.kind[q], "later")) for q in sorted(qs) for c in sorted(self.w.gold[q]) if c not in self.starts(s, q)] for s in SEEDS}
        for m in ("within 5 turns", "through links between sessions", "whole conversation"):
            out[m] = {}
            for s in SEEDS:
                side = [side_of(*v[m]) for v in V[s]]
                e, o = side.count("expected"), side.count("opposite")
                pe, po = (sum(v[m][i] for v in V[s]) for i in (0, 1))
                out[m][f"seed {s}"] = {"right chunks": len(side), "expected": e, "opposite": o, "both alike": side.count("both alike"), "no link": side.count(None), "p": p_half(e, o),
                                       "pairs": {"expected": pe, "opposite": po, "p, too small": p_half(pe, po)}}
        return out


def side_of(expected, opposite):
    return None if expected + opposite == 0 else "both alike" if expected == opposite else "expected" if expected > opposite else "opposite"


def p_half(a, b):
    """two-sided binomial test against half and half"""
    return float(binomtest(a, a + b, 0.5).pvalue) if a + b else None


def decide(n_order, over_all, within):
    if n_order < FEWEST:
        return "NOT TESTABLE (fewer than 30 order questions)"
    if over_all >= NEEDED:
        return "GO ON"
    return "NOT TESTABLE (ceiling below 0.02 over all questions, at least 0.05 within the order questions)" if within >= NEEDED_WITHIN else "NO ROOM"


# ------------------------------------------------------------------ the check, on LoCoMo
def real(w):
    of, at, links, counts = {}, {}, {}, {}
    kw = snn_kwargs(h.tuned()[ST])
    for s in w.ds.settings[ST]:
        ids = s.chunk_ids.tolist()
        texts, sessions = [w.ds.chunks[c]["text"] for c in ids], [int(w.ds.chunks[c]["dia_id"].split(":")[0][1:]) for c in ids]
        names = names_of(texts)
        assert all(x.split(":", 1)[0].lower() in n for x, n in zip(texts, names)), "a speaker's name was dropped"
        at.update({c: i for i, c in enumerate(ids)})
        of.update({q: s.name for q in s.q_index})
        counts[s.name] = {"chunks": len(ids), "sessions": len(set(sessions)), "between sessions": []}
        for seed in SEEDS:
            topics = topics_of(snn_for(w.ds, s, seed=seed, **kw), ids)
            assert all(len(t) == 3 for t in topics)
            L = links[seed, s.name] = Links(sessions, names, topics)
            counts[s.name][WITHIN] = sum(t == WITHIN for x in L.forward for t in x.values())
            counts[s.name][BETWEEN].append(sum(t == BETWEEN for x in L.forward for t in x.values()))
    return Check(w, {q: kind_of(w.text(q))[0] for q in w.qs}, lambda seed, q: links[seed, of[q]], at.get), counts


def splits(k):
    """{group: {order questions or one kind: its questions}}"""
    G = {g: {q for q, x in zip(k.w.qs, inside.tolist()) if x} for g, inside in group(k.w).items()}
    return {g: {ORDER: {q for q in some if k.kind[q] != "None"}, **{x: {q for q in some if k.kind[q] == x} for x in KINDS}} for g, some in G.items()}


def ceiling(w=None):
    r_sha, w = rules(), w or World()
    k, n_links = real(w)
    S, wrong = splits(k), lucky_chunks(w, k.miss)
    kinds = (ORDER, *EXPECTED)
    C = {g: {x: k.ceilings(some[x]) for x in kinds} for g, some in S.items()}
    top = C["all"][ORDER]
    over_all, within = (top["any link"][x] for x in ("ceiling over all questions", "ceiling within these questions"))
    out = {"rules_sha256": r_sha, "decision": decide(top["questions"], over_all, within), "order questions": top["questions"], "missing right chunks among them": top["missing right chunks"],
           "ceiling over all 383 questions": over_all, "ceiling within the order questions": within, "limits": {"order questions": FEWEST, "over all": NEEDED, "within": NEEDED_WITHIN},
           "links (between sessions: for each seed)": n_links, "ceilings": C,
           "one of the first 3 chunks is a right chunk": {g: {x: k.right_starts(some[x]) for x in kinds} for g, some in S.items()},
           f"luck ({LUCKY} random wrong chunks for each missing right chunk)": {g: {x: k.luck(some[x], wrong) for x in kinds} for g, some in S.items()},
           "direction": {g: {x: k.direction(some[x]) for x in (ORDER, *KINDS)} for g, some in S.items()}}
    write(f"{OUT}/ceiling.json", out)

    text, rows, miss = (lambda c: w.ds.chunks[c]["text"]), [], {(q, c): sd for q, c, sd in k.miss}
    asked = [q for q in w.qs if k.kind[q] != "None"]
    for q in asked:
        kind, cue, _ = kind_of(w.text(q))
        for c in sorted(w.gold[q]):
            place = {s: k.s0[s, q].index(c) + 1 if c in k.s0[s, q] else None for s in SEEDS}
            first = {s: c in k.starts(s, q) for s in SEEDS}
            rows.append({"q": q, "conversation": w.ds.qs[q]["conv"], "question": w.text(q), "kind": kind, "cue": cue, "expected side": EXPECTED[kind], "right chunks of the question": len(w.gold[q]),
                         "right chunk": c, "turn": w.ds.chunks[c]["dia_id"], "text": text(c), "place in S0": place, "missing (at least 2 of 3 seeds)": (q, c) in miss, "counted for seeds": miss.get((q, c), []),
                         "reached in the expected direction": {s: k.reached(s, q, k.starts(s, q), c) for s in miss.get((q, c), [])},
                         "first 3 chunks": {s: [{"chunk": a, "turn": w.ds.chunks[a]["dia_id"], "is a right chunk": a in w.gold[q], "the right chunk lies": k.at(c) - k.at(a), "text": text(a)} for a in k.starts(s, q)] for s in SEEDS},
                         "links that reach it": {s: k.hops(s, q, k.starts(s, q), c) for s in SEEDS},
                         "side": {s: "is one of the first 3" if first[s] else {m: side_of(*v) for m, v in k.votes(s, q, c, EXPECTED[kind]).items()} for s in SEEDS}})
    write(f"{OUT}/rows.json", rows)

    write_empty(f"{OUT}/starts.json", [{"q": q, "question": w.text(q), "first 3 chunks": [{"no.": i, "chunk": a, "text": text(a)} for i, a in enumerate(k.starts(1, q), 1)], ANSWERS[2]: None, ANSWERS[3]: None, "note": ""} for q in asked])
    lines = ["# The first 3 chunks of every order question (Step 6, SNN seed 1)", "", "For each question: is one of the 3 chunks about the event that the question starts from?",
             'Example: "What did Ann do after the race?" starts from the race. For a "why" question it is the thing that needs a reason.',
             f'Fill in `starts.json` in place: "{ANSWERS[2]}": true or false, and "{ANSWERS[3]}": for example [1, 3], or [] for none.']
    for n, q in enumerate(asked, 1):
        lines += ["", f"## {n}. (q {q}) {' '.join(w.text(q).split())}", "", *(f"{i}. {' '.join(text(a).split())}" for i, a in enumerate(k.starts(1, q), 1))]
    write_text(f"{OUT}/starts.md", lines)
    return out


def answers(w=None):
    """section 4, point 2: the ceiling through the starting chunks that the reviewer found to be about the event"""
    r_sha, A = rules(), load(f"{OUT}/starts.json")
    if any(r[a] is None for r in A for a in ANSWERS[2:]):
        raise SystemExit("STOP: starts.json is not filled in completely")
    if any(bool(r[ANSWERS[3]]) != r[ANSWERS[2]] or not set(r[ANSWERS[3]]) <= {1, 2, 3} for r in A):
        raise SystemExit("STOP: starts.json: yes needs at least one of 1, 2, 3, and no needs none")
    w = w or World()
    k = real(w)[0]
    S = splits(k)
    out = {"rules_sha256": r_sha, "seed": 1, **through(k, S, {r["q"]: [r["first 3 chunks"][i - 1]["chunk"] for i in r[ANSWERS[3]]] for r in A})}
    write(f"{OUT}/starts_ceiling.json", out)
    return out


def through(k, S, about):
    """about: {q: the starting chunks of seed 1 that are about the event}"""
    lack = {q for q, _, sd in k.miss if 1 in sd}
    share = lambda some: {"questions": len(some), "one of the first 3 is about the event": sum(bool(about[q]) for q in some)}
    return {g: {x: {"all": share(some[x]), "with a missing right chunk": share(some[x] & lack), "ceiling through them": k.tally(some[x], lambda s, q, c: k.reached(s, q, about[q], c), (1,)),
                    "ceiling through all first 3, same seed": k.tally(some[x], lambda s, q, c: k.reached(s, q, k.starts(s, q), c), (1,))} for x in (ORDER, *EXPECTED)} for g, some in S.items()}


if __name__ == "__main__":
    require_hashseed()
    todo = {"count": count, "ceiling": ceiling, "answers": answers}
    if len(sys.argv) != 2 or sys.argv[1] not in todo:
        raise SystemExit(__doc__)
    os.makedirs(OUT, exist_ok=True)
    todo[sys.argv[1]]()
