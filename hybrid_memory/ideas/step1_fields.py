"""
The automatic checks of Step 1 (docs/ideas/PRE_1.md, section 1), made from the raw answers.
A field that fails becomes empty, and every kind is counted. How unclear points were read is written at each check.
"""
from __future__ import annotations

import json
import re
import unicodedata
from datetime import date, datetime

from .multi_rep import FIELDS, MONTHS

TEXTS = ("event", "cause", "result")
SMALL = {"a", "an", "the", "and", "or", "of", "with", "his", "her", "their"}
FUTURE = re.compile(r"\bwill\b|'ll\b|\bgoing\s+to\b|\bgonna\b|\bplan(?:s|ned|ning)?\b|\bnext\b|\btomorrow\b|\bsoon\b|\bupcoming\b|\blater\b"
                    r"|\bthis\s+weekend\b|\btonight\b|\bcan't\s+wait\b|\blooking\s+forward\b", re.I)
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
ENDING = re.compile(r"'(?:s|re|ll|ve|d|m|t)$")


def plain(t):
    """curly quotes and special spaces made simple"""
    return re.sub("[\u2018\u2019\u02bc\u00b4`]", "'", unicodedata.normalize("NFKC", t))


def words(t):
    return WORD.findall(plain(t))


def base(w):
    """lower case, without 's and similar endings"""
    return ENDING.sub("", w.lower())


# ------------------------------------------------------------------ one check for each field
def evidence_problem(ev, *sources):
    """None, "gaps" (all words there and in order, but not one unbroken quote) or "not in the text".
    Each source alone: a quote may not be put together from the chunk and the previous turn."""
    flat = lambda t: [w.lower().replace("'", "") for w in words(t)]
    e, best = flat(ev), "not in the text"
    for t in map(flat, sources):
        starts, joined = {}, ""
        for w in t:
            starts[len(joined)] = True
            joined += w
        starts[len(joined)] = True
        quote, i = "".join(e), -1
        while e and (i := joined.find(quote, i + 1)) >= 0:                  # spaces are ignored: "self care" = "self-care"
            if i in starts and i + len(quote) in starts:
                return None
        it = iter(t)
        if e and all(w in it for w in e):
            best = "gaps"
    return best


def who_entries(entries, speakers, *sources):
    """(kept, only speakers, without support). Small words (and, the, of ...) count neither for nor against an entry."""
    names, there = {base(w) for s in speakers for w in words(s)}, {base(w) for t in sources for w in words(t)}
    kept, only, bad = [], [], []
    for e in entries:
        rest = [b for b in map(base, words(e)) if b not in names and b not in SMALL]
        (only if not rest else kept if there & set(rest) else bad).append(e)
    return kept, only, bad


def unknown_names(sentence, *sources):
    """words with a capital letter, except the first word, that are in no source.
    "May" and "March" need the capital letter there too: the verbs do not count."""
    raw = [w for t in sources for w in words(t)]
    there = {base(w) for w in raw} - {"may", "march"} | {base(w) for w in raw if w[0].isupper()}
    return [w for part in plain(sentence).split()[1:] for w in words(part) if any(c.isupper() for c in w) and base(w) not in there]


def time_problem(t, session, *sources):
    """None, "not a date" or "after the session". A month or year counts as later only if all of it is later."""
    m = re.fullmatch(r"(\d{4})(?:-(\d\d)(?:-(\d\d))?)?", t, re.A)
    try:
        date(*(int(x or 1) for x in m.groups()))
    except (AttributeError, ValueError):
        return "not a date"
    part = tuple(int(x) for x in m.groups() if x)
    if part > (session.year, session.month, session.day)[:len(part)] and not any(FUTURE.search(plain(s)) for s in sources):
        return "after the session"
    return None


def in_words(t):
    """'2023-01-19' -> '19 January 2023'"""
    y, *rest = t.split("-")
    return " ".join([*(str(int(d)) for d in rest[1:]), *(MONTHS[int(m) - 1] for m in rest[:1]), y])


def day_of(date_line):
    return datetime.strptime(date_line, "%A, %d %B %Y").date()


# ------------------------------------------------------------------ one chunk
def clean(answer, x):
    """answer: the parsed JSON object, or None. x: the chunk of the bundle (what the LLM saw).
    -> fields after the checks, the text of each neuron, and what was emptied or noted"""
    out = {"who": [], "event": "", "cause": "", "result": "", "time": "", "relations": [], "evidence": ""}
    emptied, notes, src = [], [], (x["text"], x["prev"] or "")
    fail = lambda f, kind, v, why="": emptied.append({"field": f, "kind": kind, "value": v, "detail": why})
    answer = answer or {}
    for f, empty in out.items() if answer else ():
        v = answer.get(f)
        if v is None:
            fail(f, "key is missing", None)
            continue
        if not isinstance(v, type(empty)) or f == "who" and not all(isinstance(e, str) for e in v):
            fail(f, "wrong type", v)
            continue
        v = v.strip() if isinstance(v, str) else [e.strip() for e in v if e.strip()] if f == "who" else v
        if not v:
            continue
        if f == "who":
            v, only, bad = who_entries(v, x["speakers"], *src)
            if only:
                notes.append({"field": f, "kind": "only a speaker, left out", "value": only})
            if bad:                                                        # one bad entry: the whole field fails
                fail(f, "a person without support", answer[f], bad)
                v = []
        elif f in TEXTS:
            bad = unknown_names(v, *src, *x["speakers"], x["date"])
            if bad:
                fail(f, "a name that is not in the text", v, bad)
                v = ""
        elif f == "time":
            why = time_problem(v, day_of(x["date"]), *src)
            if why:
                fail(f, why, v)
                v = ""
        elif f == "evidence":
            why = evidence_problem(v, *src)
            if why == "gaps":
                notes.append({"field": f, "kind": "words in order, but not one unbroken quote", "value": v})
            elif why:
                fail(f, why, v)
                v = ""
        out[f] = v
    neurons = {"who": ", ".join(out["who"]), **{f: out[f] for f in TEXTS}, "time": out["time"] and in_words(out["time"])}
    return {"fields": out, "neurons": {f: neurons[f] for f in FIELDS if neurons[f]}, "emptied": emptied, "notes": notes}


def joined(neurons):
    """one text of all fields, for extra check (b)"""
    return " ".join(t if t[-1] in ".!?" else t + "." for t in (neurons[f] for f in FIELDS if f in neurons))


def around(text):
    """does an answer that is not valid JSON hold an object with other text around it? (counted only)"""
    a, b = text.find("{"), text.rfind("}")
    try:
        return isinstance(json.loads(text[a:b + 1]), dict)
    except (ValueError, RecursionError):
        return False
