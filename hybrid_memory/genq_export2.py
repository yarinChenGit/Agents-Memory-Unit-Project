"""
Generated questions, second pilot (docs/PLAN_GENERATED_QUESTIONS.md, version 2).

    python -m hybrid_memory.genq_export2 pilot     # 60 other chunks, colab_genq/colab_genq_pilot2.zip, FROZEN_2.json
    python -m hybrid_memory.genq_export2 sample    # 30 questions for the reviewer

Reads work/chunks.json and the session dates only, never work/questions.json.
"""
from __future__ import annotations

import json
import os
import random
import sys
import zipfile

from .colab_ctx_rerank import file_sha
from .genq_export import N_PILOT, OUT, PLAN, load_chunks

TYPES = ("direct", "paraphrase", "indirect")


def pilot():
    assert not os.path.exists(f"{OUT}/FROZEN_2.json"), "frozen already"
    old = {r["cid"] for r in json.load(open(f"{OUT}/pilot_chunks.json", encoding="utf-8"))}
    rows, rng, ch = load_chunks(), random.Random(1), []
    for conv in (0, 1, 2):
        mine = [r for r in rows if r["conv"] == conv]
        speakers = sorted({r["text"].split(":", 1)[0] for r in mine})
        assert len(speakers) == 2
        got = rng.sample([r for r in mine if r["cid"] not in old], N_PILOT)
        ch += [{**r, "speakers": speakers} for r in sorted(got, key=lambda r: r["cid"])]
    json.dump(ch, open(f"{OUT}/pilot2_chunks.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump({"files": {f: file_sha(f"{OUT}/{f}") for f in ("genq2.py", "pilot2_chunks.json")}}, open(f"{OUT}/manifest2.json", "w"), indent=1)
    zf = f"{OUT}/colab_genq_pilot2.zip"
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("genq2.py", "pilot2_chunks.json", "manifest2.json"):
            z.write(f"{OUT}/{f}", f"{OUT}/{f}")
    json.dump({f: file_sha(f) for f in (PLAN, *(f"{OUT}/{x}" for x in ("genq2.py", "pilot2_chunks.json", "manifest2.json")),
                                        "hybrid_memory/genq_export.py", "hybrid_memory/genq_export2.py")},
              open(f"{OUT}/FROZEN_2.json", "w"), indent=1)
    print(len(ch), "chunks", zf, file_sha(zf))


def pick(rows, conv_of, seed=0):
    """30 questions from 30 different chunks: 10 per type and 10 per conversation if possible;
    else 10 per type; else 30 chunks with any type. Returns the questions and which of the three it was."""
    rng, rows = random.Random(seed), [r for r in rows if r["questions"]]

    def draw(want):                                     # want: [(conversation or None, type or None)]
        for _ in range(3000):
            left, got = list(rows), []
            for conv, t in rng.sample(want, len(want)):
                have = [r for r in left if (conv is None or conv_of[r["cid"]] == conv) and (t is None or any(q["type"] == t for q in r["questions"]))]
                if not have:
                    break
                r = rng.choice(have)
                left.remove(r)
                got.append((r["cid"], rng.choice([q for q in r["questions"] if t in (None, q["type"])])))
            else:
                return sorted(got, key=lambda g: g[0])
    quota = {0: (4, 3, 3), 1: (3, 4, 3), 2: (3, 3, 4)}
    for name, want in (("balanced", [(c, t) for c, n in quota.items() for t, k in zip(TYPES, n) for _ in range(k)]),
                       ("10 per type, conversations not balanced", [(None, t) for t in TYPES for _ in range(10)]),
                       ("30 chunks, nothing balanced", [(None, None)] * 30)):
        got = draw(want)
        if got:
            return got, name
    allq = [(r["cid"], q) for r in rows for q in rng.sample(r["questions"], min(2, len(r["questions"])))]
    first = [next(g for g in allq if g[0] == r["cid"]) for r in rows]
    rest = [g for g in allq if g not in first]
    if len(rows) >= 30 or len(allq) < 30:
        raise SystemExit(f"only {len(allq)} questions from {len(rows)} chunks: no sample of 30 possible")
    return sorted(first + rng.sample(rest, 30 - len(first)), key=lambda g: g[0]), f"only {len(rows)} chunks have questions, some give two"


def sample():
    ch = {r["cid"]: r for r in json.load(open(f"{OUT}/pilot2_chunks.json", encoding="utf-8"))}
    res = json.load(open(f"{OUT}/out/pilot2.json", encoding="utf-8"))
    got, how = pick(res["rows"], {c: r["conv"] for c, r in ch.items()})
    json.dump([{"n": i + 1, "cid": c, "type": q["type"], "question": q["q"], **{k: ch[c][k] for k in ("conv", "date", "prev", "text", "forbidden")}}
               for i, (c, q) in enumerate(got)], open(f"{OUT}/out/sample30_2.json", "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(len(got), "questions,", len({c for c, _ in got}), "chunks;", how)


if __name__ == "__main__":
    {"pilot": pilot, "sample": sample}[sys.argv[1]]()
