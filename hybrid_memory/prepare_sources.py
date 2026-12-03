"""
Fill the pointer tables for the benchmarks.

Usage (from the project folder):
    python -m hybrid_memory.prepare_sources locomo
    python -m hybrid_memory.prepare_sources limit-small
    python -m hybrid_memory.prepare_sources limit

LoCoMo  : sources/locomo/conv_<i>.txt, one turn per line "D3:5<TAB>text"
          (39 turns contain line breaks of their own and are kept verbatim,
          so they span several lines). chunk_id = global index in
          work/chunks.json, so work/emb.f32 and the reranker cache line up.
          Store: stores/locomo/memory.sqlite
LIMIT   : sources/<limit|limit-small>/corpus.txt, one document per line.
          chunk_id = line number = row in corpus.jsonl. Store:
          stores/<limit|limit_small>/memory.sqlite. Also writes the
          LoCoMo-style work folder (work_limit / work_limit_small) with
          chunks.json, questions.json, texts.json and split.json (the fixed
          200-query tuning split, the 800 report queries, and the A/B halves
          of the report queries for the learning experiment).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from .chunk_store import ChunkStore, sha256_file

ROOT = Path(".")


def _fresh_store(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()                    # benchmark stores are rebuilt from scratch
    return ChunkStore(path, ROOT)


def prepare_locomo(work="work"):
    chunks = json.load(open(f"{work}/chunks.json", encoding="utf-8"))
    out = Path("sources/locomo")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for conv in sorted({c["conv"] for c in chunks}):
        path = out / f"conv_{conv}.txt"
        data = bytearray()
        spans = []
        for gi, c in enumerate(chunks):
            if c["conv"] != conv:
                continue
            data += (c["dia_id"] + "\t").encode("utf-8")
            s = len(data)
            data += c["text"].encode("utf-8")
            spans.append((gi, s, len(data), c))
            data += b"\n"
        path.write_bytes(bytes(data))
        h = sha256_file(path)
        rel = path.as_posix()
        for gi, s, e, c in spans:
            sess = c["dia_id"].split(":")[0][1:]
            rows.append(dict(chunk_id=gi, file_path=rel, start_byte=s, end_byte=e,
                             section=f"session_{sess} / {c['dia_id']}", file_hash=h, text=c["text"]))
    rows.sort(key=lambda r: r["chunk_id"])
    store = _fresh_store("stores/locomo/memory.sqlite")
    store.add_many(rows)
    print(f"LoCoMo: {len(rows)} chunks in {len({r['file_path'] for r in rows})} transcripts "
          f"-> {store.db_path}")
    store.close()


def prepare_limit(name):
    src = Path("data") / name
    docs = [json.loads(l) for l in open(src / "corpus.jsonl", encoding="utf-8")]
    queries = [json.loads(l) for l in open(src / "queries.jsonl", encoding="utf-8")]
    qrels = [json.loads(l) for l in open(src / "qrels.jsonl", encoding="utf-8")]
    rel = {}
    for r in qrels:
        if int(r["score"]) > 0:
            rel.setdefault(r["query-id"], []).append(r["corpus-id"])

    out = Path("sources") / name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "corpus.txt"
    data, spans = bytearray(), []
    for d in docs:
        text = (d["title"] + " " + d["text"]).strip() if d.get("title") else d["text"]
        assert "\n" not in text
        s = len(data)
        data += text.encode("utf-8")
        spans.append((s, len(data), d["_id"], text))
        data += b"\n"
    path.write_bytes(bytes(data))
    h = sha256_file(path)
    store = _fresh_store(Path("stores") / name.replace("-", "_") / "memory.sqlite")
    store.add_many(dict(chunk_id=i, file_path=path.as_posix(), start_byte=s, end_byte=e,
                        section=_id, file_hash=h, text=t) for i, (s, e, _id, t) in enumerate(spans))

    work = Path("work_" + name.replace("-", "_"))
    work.mkdir(exist_ok=True)
    chunks = [{"conv": 0, "dia_id": _id, "text": t} for _, _, _id, t in spans]
    qs = [{"conv": 0, "qid": q["_id"], "question": q["text"], "evidence": sorted(rel[q["_id"]]),
           "category": 1} for q in queries]
    json.dump(chunks, open(work / "chunks.json", "w", encoding="utf-8"))
    json.dump(qs, open(work / "questions.json", "w", encoding="utf-8"))
    json.dump([c["text"] for c in chunks] + [q["question"] for q in qs],
              open(work / "texts.json", "w", encoding="utf-8"))
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(qs))
    tune, report = sorted(perm[:200].tolist()), sorted(perm[200:].tolist())
    ab = np.random.default_rng(1).permutation(report)
    split = {"tune": tune, "report": report,
             "learn_A": sorted(ab[:len(ab) // 2].tolist()), "learn_B": sorted(ab[len(ab) // 2:].tolist()),
             "note": "tune = 200 random queries (seed 0) used for all tuning; report = the other "
                     "800; learn_A/learn_B = random halves of report (seed 1)"}
    json.dump(split, open(work / "split.json", "w"), indent=1)
    n_rel = {len(v) for v in rel.values()}
    print(f"{name}: {len(docs)} documents, {len(qs)} queries (relevant per query: {sorted(n_rel)}) "
          f"-> {store.db_path}, {work}/")
    store.close()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("locomo", "all"):
        prepare_locomo()
    for name in ("limit-small", "limit"):
        if what in (name, "all"):
            prepare_limit(name)
