"""
Context formats for LoCoMo chunks, built on the fly. The pointer table and
work/chunks.json keep the original turn text.

  A0  <speaker>: <turn>                                        (the stored text)
  A1  [<session date/time>] <speaker>: <turn>
  A2  [Before] <prev speaker>: <prev turn, first 60 words> | <speaker>: <turn>
  A3  [<session date/time>] [Before] <prev ...> | <speaker>: <turn>

The previous turn is the one before it in the SAME session; the first turn of
a session has none, so that part is left out. Photo captions are part of the
stored turn text and stay; if the 60-word cut falls inside a bracket, the
unfinished "[shares ..." part of the previous turn is dropped. The turn itself is never shortened; a caller that
runs out of room passes a smaller prev_words.
Dates come from data/locomo/locomo10.json (github.com/snap-research/locomo),
which must match work/chunks.json turn by turn.
"""
from __future__ import annotations

import json

SRC = "data/locomo/locomo10.json"
FORMATS = ("A0", "A1", "A2", "A3")
PREV_WORDS = 60


def cut(text, n):
    """first n words; a bracket left open by the cut is dropped"""
    words = text.split()
    if len(words) <= n:
        return " ".join(words)
    out = " ".join(words[:n])
    if out.rfind("[") > out.rfind("]"):
        out = out[:out.rfind("[")].rstrip()
    return out


class ContextText:
    def __init__(self, chunks, src=SRC):
        with open(src, encoding="utf-8") as f:
            data = json.load(f)
        self.text, self.date, self.prev, where = [], [], [], []
        for ci, s in enumerate(data):
            conv = s["conversation"]
            for key, turns in conv.items():
                if not (key.startswith("session_") and isinstance(turns, list)):
                    continue
                for j, t in enumerate(turns):
                    x = f'{t["speaker"]}: {t["text"]}'
                    if t.get("blip_caption"):
                        x += f' [shares a photo: {t["blip_caption"]}]'
                    self.prev.append(len(self.text) - 1 if j else None)
                    self.text.append(x)
                    self.date.append(conv[key + "_date_time"])
                    where.append((ci, t["dia_id"]))
        if [(w[0], w[1], x) for w, x in zip(where, self.text)] != [(c["conv"], c["dia_id"], c["text"]) for c in chunks]:
            raise ValueError(f"{src} does not match the project's chunks")

    def build(self, cid, fmt, prev_words=PREV_WORDS):
        out = ""
        if fmt in ("A1", "A3"):
            out += f"[{self.date[cid]}] "
        if fmt in ("A2", "A3") and self.prev[cid] is not None and prev_words > 0:
            out += f"[Before] {cut(self.text[self.prev[cid]], prev_words)} | "
        return out + self.text[cid]
