"""
Order of events: which questions ask about order (a word rule), and the links between chunks in time.
Rules: docs/ideas/PRE_6.md, sections 1 and 3. No right chunk is used here.

    kind_of("Why did Jon quit after June?")     ("Why", "why", [("why", "Why"), ("after", "After")])
    L = Links(sessions, names, topics)          the links of one memory; chunks are counted from 0 in the order of the talk
    L.to(a, "later")                            {chunk: "within a session" or "between sessions"} that a's links reach

How the rules were read where they leave room (written before any count):
 - "Simple endings" are the ones in brackets in the table, no others: "motivating" and "ending up" are no cues.
 - A word is a word of the project's TOKEN, so a word with a hyphen ("after-school") is one word and no cue.
   The words of a cue of several words must follow each other directly.
 - "Begins with When" = the first word is "when" (not "whenever", not "since when").
 - Between sessions each chunk has at most one link: to the very first chunk of all later sessions that shares a
   name and a topic with it, not one link for every later session. The step file says "the next chunk".
 - A name and a topic may be any that the two chunks share. Numbers and years are names, as in `entities`.
"""
from __future__ import annotations

from ..snn_memory import TOKEN, entities
from .two_step import is_dropped, small_words, speakers

CUES = {"Why": ("why", "because", "reason", "reasons", "what made", "what led to", "motivate", "motivates", "motivated", "inspire", "inspires", "inspired"),
        "Before": ("before", "prior to", "until", "earlier", "used to"),
        "After": ("after", "then", "next", "since", "following", "later", "result", "results", "resulted", "end up", "ends up", "ended up")}
KINDS = (*CUES, "None")
EXPECTED = {"Why": "earlier", "Before": "earlier", "After": "later"}
WITHIN, BETWEEN, REACH = "within a session", "between sessions", 5


# ------------------------------------------------------------------ word rule
def words(text):
    """small letters; a closing quote or dash is no part of the word; other signs stay, so they separate words"""
    return [t.lower().rstrip("'-&") if t[0].isalnum() else t for t in TOKEN.findall(text)]


def cues(question):
    """[(cue, kind)] in the order of the question"""
    w = words(question)
    phrases = [(p.split(), p, k) for k, ps in CUES.items() for p in ps]
    return [(p, k) for i in range(len(w)) for parts, p, k in phrases if w[i:i + len(parts)] == parts]


def kind_of(question):
    """(kind, the cue that decided or None, all cues)"""
    found = cues(question)
    if begins_with_when(question) or not found:
        return "None", None, found
    cue, kind = next((x for x in found if x[1] == "Why"), found[0])
    return kind, cue, found


def begins_with_when(question):
    return next((x for x in words(question) if x[0].isalnum()), None) == "when"


# ------------------------------------------------------------------ links
def names_of(texts):
    """the cleaned names of every chunk of one conversation, speakers included"""
    small, people = small_words(texts), speakers(texts)
    return [{n for n in entities(x) if not is_dropped(n, small, people)} for x in texts]


def topics_of(m, chunk_ids):
    """the topics that the SNN stores for every chunk"""
    W = m._W["concept"].tocsc()
    return [set(W.indices[W.indptr[c]:W.indptr[c + 1]].tolist()) for c in chunk_ids]


class Links:
    """forward[a] = {b: type}, always a < b. backward = the same links read the other way."""

    def __init__(self, sessions, names, topics):
        n = len(sessions)
        assert n == len(names) == len(topics) and all(a <= b for a, b in zip(sessions, sessions[1:]))
        self.forward, self.backward = [{} for _ in range(n)], [{} for _ in range(n)]
        for a in range(n):
            for b in range(a + 1, min(a + 1 + REACH, n)):
                if sessions[b] == sessions[a]:
                    self.forward[a][b] = WITHIN
            later = (b for b in range(a + 1, n) if sessions[b] > sessions[a] and names[a] & names[b] and topics[a] & topics[b])
            for b in list(later)[:1]:
                self.forward[a][b] = BETWEEN
        for a, to in enumerate(self.forward):
            for b, kind in to.items():
                self.backward[b][a] = kind

    def to(self, a, side):
        return {"later": self.forward, "earlier": self.backward}[side][a]
