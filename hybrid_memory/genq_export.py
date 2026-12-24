"""
Generated questions (docs/PLAN_GENERATED_QUESTIONS.md): bundle for Colab and the reviewer's sample.

    python -m hybrid_memory.genq_export pilot     # 60 chunks, colab_genq/colab_genq_pilot.zip, FROZEN.json
    python -m hybrid_memory.genq_export sample    # 30 of the pilot's questions for the reviewer

Reads work/chunks.json and the session dates only, never work/questions.json.
"""
from __future__ import annotations

import json
import os
import random
import sys
import zipfile
from collections import Counter

from .colab_ctx_rerank import file_sha
from .context_text import ContextText
from .snn_memory import content_words

OUT, PLAN, RARE, N_PILOT = "colab_genq", "docs/PLAN_GENERATED_QUESTIONS.md", 0.02, 20


def load_chunks():
    chunks = json.load(open("work/chunks.json", encoding="utf-8"))
    ctx, rows = ContextText(chunks), []
    for conv in (0, 1, 2):
        ids = [i for i, c in enumerate(chunks) if c["conv"] == conv]
        df = Counter(w for i in ids for w in set(content_words(chunks[i]["text"])))
        names = {w.lower() for i in ids for w in chunks[i]["text"].split(":", 1)[0].split()}
        names |= {n + "'s" for n in names}
        for i in ids:
            rows.append({"cid": i, "conv": conv, "date": ctx.date[i], "prev": None if ctx.prev[i] is None else ctx.text[ctx.prev[i]],
                         "text": ctx.text[i],
                         "forbidden": sorted({w for w in content_words(ctx.text[i]) if df[w] <= RARE * len(ids)} - names)})
    return rows


def pilot():
    assert not os.path.exists(f"{OUT}/FROZEN.json"), "frozen already"
    rows, rng, ch = load_chunks(), random.Random(0), []
    for conv in (0, 1, 2):
        ch += sorted(rng.sample([r for r in rows if r["conv"] == conv], N_PILOT), key=lambda r: r["cid"])
    json.dump(ch, open(f"{OUT}/pilot_chunks.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump({"files": {f: file_sha(f"{OUT}/{f}") for f in ("genq.py", "pilot_chunks.json")}}, open(f"{OUT}/manifest.json", "w"), indent=1)
    zf = f"{OUT}/colab_genq_pilot.zip"
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("genq.py", "pilot_chunks.json", "manifest.json"):
            z.write(f"{OUT}/{f}", f"{OUT}/{f}")
    json.dump({f: file_sha(f) for f in (PLAN, f"{OUT}/genq.py", f"{OUT}/pilot_chunks.json", f"{OUT}/manifest.json", "hybrid_memory/genq_export.py")},
              open(f"{OUT}/FROZEN.json", "w"), indent=1)
    print(len(ch), "chunks; forbidden words per chunk", sum(len(r["forbidden"]) for r in ch) / len(ch), zf, file_sha(zf))


def pick(rows, conv_of, seed=0):
    """30 questions from 30 different chunks: 10 per type, 10 per conversation"""
    quota = {0: (4, 3, 3), 1: (3, 4, 3), 2: (3, 3, 4)}
    types, rng = ("direct", "paraphrase", "indirect"), random.Random(seed)
    out = []
    for conv, n in quota.items():
        for _ in range(1000):
            left, got = [r for r in rows if conv_of[r["cid"]] == conv], []
            for t, k in sorted(zip(types, n), key=lambda _: rng.random()):
                have = [r for r in left if any(q["type"] == t for q in r["questions"])]
                if len(have) < k:
                    break
                for r in rng.sample(have, k):
                    left.remove(r)
                    got.append((r["cid"], t, rng.choice([q["q"] for q in r["questions"] if q["type"] == t])))
            else:
                out += got
                break
        else:
            raise SystemExit(f"conversation {conv}: not enough questions for the sample")
    return out


def sample():
    ch = {r["cid"]: r for r in json.load(open(f"{OUT}/pilot_chunks.json", encoding="utf-8"))}
    res = json.load(open(f"{OUT}/out/pilot.json", encoding="utf-8"))
    got = pick(res["rows"], {c: r["conv"] for c, r in ch.items()})
    json.dump([{"n": i + 1, "cid": c, "type": t, "question": q, **{k: ch[c][k] for k in ("conv", "date", "prev", "text", "forbidden")}}
               for i, (c, t, q) in enumerate(got)], open(f"{OUT}/out/sample30.json", "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(len(got), "questions,", len({c for c, _, _ in got}), "chunks")


if __name__ == "__main__":
    {"pilot": pilot, "sample": sample}[sys.argv[1]]()
