"""
Benchmark data in chunk_id space, shared by tuning and the benchmark.

A Setting is one memory: the chunk_ids it stores and the questions asked of
it, with gold chunk_ids, question text and embedding, and which split each
question belongs to ("tune" or "report").

  LoCoMo per_conversation : 10 settings (one memory per conversation)
  LoCoMo pooled           : 1 setting  (all 5,882 turns)
  LIMIT / LIMIT-small     : 1 setting
LoCoMo split: conversations 1-3 (conv 0..2) = tune, 4-10 = report.
LIMIT split : work_limit*/split.json (200 random tuning queries, seed 0).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

TUNING_CONVS = 3


@dataclass
class Setting:
    name: str
    chunk_ids: np.ndarray
    q_index: list                  # question indices (into the work folder's questions.json)
    gold: dict                     # q -> set of chunk_ids
    split: dict                    # q -> "tune" | "report"
    conv: dict = field(default_factory=dict)       # q -> conversation (0-based)
    category: dict = field(default_factory=dict)


@dataclass
class Dataset:
    name: str
    work: str
    chunks: list
    qs: list
    X: np.ndarray                  # chunk embeddings, row = chunk_id (float32)
    Q: np.ndarray                  # question embeddings (float32)
    settings: dict                 # setting name -> [Setting]
    ks: tuple                      # metric cut-offs
    rerank_depth: int
    n_each: int                    # RRF: list length taken from each retriever

    @property
    def texts(self):
        return [c["text"] for c in self.chunks]


def _load(work):
    chunks = json.load(open(f"{work}/chunks.json", encoding="utf-8"))
    qs = json.load(open(f"{work}/questions.json", encoding="utf-8"))
    raw = np.fromfile(f"{work}/emb.f32", dtype=np.float32)
    n = len(chunks) + len(qs)
    if raw.size % n:
        raise ValueError(f"{work}/emb.f32 does not match chunks.json + questions.json")
    E = raw.reshape(n, -1)
    return chunks, qs, E[:len(chunks)], E[len(chunks):]


def locomo(work="work"):
    chunks, qs, X, Q = _load(work)
    key = {(c["conv"], c["dia_id"]): i for i, c in enumerate(chunks)}
    gold_all = {i: {key[(q["conv"], d)] for d in q["evidence"] if (q["conv"], d) in key}
                for i, q in enumerate(qs)}
    answerable = [i for i in range(len(qs)) if gold_all[i]]

    def setting(name, cids, qidx):
        return Setting(name, np.asarray(cids), qidx, {i: gold_all[i] for i in qidx},
                       {i: "tune" if qs[i]["conv"] < TUNING_CONVS else "report" for i in qidx},
                       {i: qs[i]["conv"] for i in qidx}, {i: qs[i]["category"] for i in qidx})

    convs = sorted({c["conv"] for c in chunks})
    per_conv = [setting(f"conv{c + 1}", [i for i, ch in enumerate(chunks) if ch["conv"] == c],
                        [i for i in answerable if qs[i]["conv"] == c]) for c in convs]
    pooled = [setting("pooled", np.arange(len(chunks)), answerable)]
    return Dataset("locomo", work, chunks, qs, X, Q,
                   {"per_conversation": per_conv, "pooled": pooled}, (1, 5, 10), 30, 50)


def limit(work):
    chunks, qs, X, Q = _load(work)
    split = json.load(open(f"{work}/split.json"))
    tune = set(split["tune"])
    key = {c["dia_id"]: i for i, c in enumerate(chunks)}
    qidx = list(range(len(qs)))
    s = Setting("all", np.arange(len(chunks)), qidx,
                {i: {key[d] for d in qs[i]["evidence"]} for i in qidx},
                {i: "tune" if i in tune else "report" for i in qidx},
                {i: 0 for i in qidx}, {i: 1 for i in qidx})
    s.learn_A, s.learn_B = split["learn_A"], split["learn_B"]
    name = "limit_small" if "small" in work else "limit"
    return Dataset(name, work, chunks, qs, X, Q, {"limit": [s]}, (2, 10, 100), 100, 100)


def load(name):
    return {"locomo": lambda: locomo("work"),
            "limit_small": lambda: limit("work_limit_small"),
            "limit": lambda: limit("work_limit")}[name]()


def metrics(ranked, gold, ks):
    """hit@1 if 1 in ks, recall@k for the other ks."""
    out = {}
    for k in ks:
        if k == 1:
            out["hit@1"] = float(bool(ranked) and ranked[0] in gold)
        else:
            out[f"recall@{k}"] = len(gold & set(ranked[:k])) / len(gold)
    return out


def metric_names(ks):
    return ["hit@1" if k == 1 else f"recall@{k}" for k in ks]
