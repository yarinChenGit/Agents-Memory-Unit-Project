"""
The memory unit: embeddings in, ranked chunks with pointers and dense
embeddings out.

    store (SQLite pointer table) ─┐
    embedding store ──────────────┼── BM25 / dense / SNN ── RRF ── cross-encoder ── hits
    feature-neuron SNN ───────────┘          ▲                         │
                                             └──── reward → R-STDP ────┘
"""
from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .chunk_store import ChunkStore, extract_text, paragraph_chunks, sha256_file
from .dense import DenseRetriever
from .embedding_store import EmbeddingStore
from .fusion import rrf
from .rerank import TextReranker
from .reward import reranker_rewards
from .snn_memory import FeatureSNNMemory


@dataclass
class MemoryHit:
    chunk_id: int
    rank: int
    score: float                 # reranker score (or fused score if no reranker)
    spike_time: float | None     # SNN first-spike time, None if the SNN did not fire
    sources: dict                # {"bm25": rank, "dense": rank, "snn": rank} (1-based; missing = not in list)
    file_path: str
    start_byte: int
    end_byte: int
    section: str
    file_hash: str
    text: str
    embedding: np.ndarray        # the chunk's dense embedding (float32)


@dataclass
class MemoryResult:
    hits: list
    context_embedding: np.ndarray            # L2-normalised softmax(score)-weighted mean of hit embeddings
    snn_fired: list = field(default_factory=list)      # [(chunk_id, spike_time)] for feedback
    scores: dict = field(default_factory=dict)         # {chunk_id: reranker score} of the shortlist


class MemoryUnit:
    def __init__(self, folder, dim=1024, source_root=".", embed_fn=None, reranker=None,
                 snn_params=None, bm25_params=None, n_each=100, rerank_depth=100,
                 rrf_weights=None, reward_params=None, seed=1):
        """folder: where memory.sqlite (and saved state) live.
        embed_fn(texts, is_query) -> float32 array, needed only by ingest_file and
        by query() without an embedding. reranker: TextReranker (None = no reranking)."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.store = ChunkStore(self.folder / "memory.sqlite", source_root)
        self.emb = EmbeddingStore(dim)
        self.bm25 = BM25(**(bm25_params or {}))
        self.snn_params = {**(snn_params or {})}
        self.snn = FeatureSNNMemory(dim, seed=seed, **self.snn_params)
        self.dense = None
        self.embed_fn, self.reranker = embed_fn, reranker
        self.n_each, self.rerank_depth = n_each, rerank_depth
        self.rrf_weights = {"bm25": 1.0, "dense": 1.0, "snn": 1.0, **(rrf_weights or {})}
        self.reward_params = reward_params or {}
        self.seed = seed

    # ------------------------------------------------------------ storing
    def add_chunks(self, rows, embeddings) -> list[int]:
        """rows: dicts for ChunkStore.add_chunk (file_path, start_byte, end_byte,
        section, file_hash, text[, text_path, chunk_id]); embeddings: one per row."""
        ids = self.store.add_many(rows)
        texts = [r["text"] for r in rows]
        E = np.asarray(embeddings, dtype=np.float32)
        self.emb.put(ids, E)
        self.bm25.add(ids, texts)
        self.snn.add(ids, texts, E)
        self.dense = None
        return ids

    def ingest_file(self, path, chunker=paragraph_chunks) -> list[int]:
        """Chunk a file, store pointers, embed, add to BM25 / dense / SNN.
        Unchanged file (same SHA-256): nothing happens. Changed file: its old
        chunks are marked deleted and silenced, the new chunks get new ids."""
        path = Path(path)
        rel = self.store.rel(path)
        h = sha256_file(path)
        old = self.store.file_state(rel)
        if old == h:
            return []
        if old is not None:
            self.delete_file(rel)
        extracted = extract_text(path)
        if extracted is None:
            text, text_path = path.read_bytes().decode("utf-8"), rel
        else:                                                  # sidecar for binary formats
            side = Path(str(path) + ".txt")
            side.write_bytes(extracted.encode("utf-8"))
            text, text_path = extracted, self.store.rel(side)
        pieces = list(chunker(text))
        if not pieces:
            return []
        if self.embed_fn is None:
            raise RuntimeError("ingest_file needs embed_fn")
        E = self.embed_fn([p[3] for p in pieces], False)
        rows = [dict(file_path=rel, start_byte=s, end_byte=e, section=sec, file_hash=h, text=t,
                     text_path=text_path) for s, e, sec, t in pieces]
        return self.add_chunks(rows, E)

    def delete_file(self, file_path):
        ids = self.store.mark_deleted(file_path)
        self.snn.silence(ids)
        self.bm25.remove(ids)
        self.dense = None
        return ids

    def _live(self):
        dead = set(self.store.deleted_ids())
        return [c for c in range(len(self.emb)) if c not in dead and self.snn.n_addr > c and self.snn.live[c]]

    # ------------------------------------------------------------ querying
    def retrieve_lists(self, text, embedding, retrievers=("bm25", "dense", "snn"), snn_groups=None):
        lists, fired = {}, []
        if "bm25" in retrievers:
            lists["bm25"] = [c for c, _ in self.bm25.search(text, self.n_each)]
        if "dense" in retrievers:
            if self.dense is None:
                self.dense = DenseRetriever(self.emb, live_ids=self._live())
            lists["dense"] = [c for c, _ in self.dense.search(embedding, self.n_each)]
        if "snn" in retrievers:
            fired = self.snn.retrieve(text, embedding, top_k=self.n_each, groups=snn_groups)
            lists["snn"] = [c for c, _ in fired]
        return lists, fired

    def query(self, text, embedding=None, top_k=10, retrievers=("bm25", "dense", "snn"),
              rerank=True, learn=False) -> MemoryResult:
        if embedding is None:
            embedding = self.embed_fn([text], True)[0]
        embedding = np.asarray(embedding, dtype=np.float32)
        lists, fired = self.retrieve_lists(text, embedding, retrievers)
        names = list(lists)
        fused = rrf([lists[n] for n in names], weights=[self.rrf_weights[n] for n in names])
        short = [c for c, _ in fused[:self.rerank_depth]]
        scores = {}
        if rerank and self.reranker is not None and short:
            judge = list(dict.fromkeys(short + [c for c, _ in fired[:10]]))
            rows = {r["chunk_id"]: r for r in self.store.get(judge)}
            scores = self.reranker.score(text, [(c, rows[c]["text"]) for c in judge])
            final = sorted(short, key=lambda c: (-scores[c], c))
            final_score = [scores[c] for c in final]
        else:
            final, final_score = short, [s for _, s in fused[:self.rerank_depth]]
        final, final_score = final[:top_k], final_score[:top_k]
        rows = {r["chunk_id"]: r for r in self.store.get(final)}
        spike = dict(fired)
        rank_in = {n: {c: i + 1 for i, c in enumerate(lists[n])} for n in names}
        hits = []
        for r, (c, s) in enumerate(zip(final, final_score), start=1):
            row = rows[c]
            hits.append(MemoryHit(c, r, float(s), spike.get(c), {n: rank_in[n].get(c) for n in names},
                                  row["file_path"], row["start_byte"], row["end_byte"], row["section"],
                                  row["file_hash"], row["text"], np.asarray(self.emb.get([c])[0])))
        ctx = np.zeros(self.emb.dim, dtype=np.float32)
        if hits:
            w = np.exp(np.asarray(final_score) - max(final_score))
            ctx = (w[:, None] * np.stack([h.embedding for h in hits])).sum(0) / w.sum()
            ctx = (ctx / max(np.linalg.norm(ctx), 1e-12)).astype(np.float32)
        result = MemoryResult(hits, ctx, fired, scores)
        if learn:
            self.feedback(text, embedding, result)
        return result

    def feedback(self, text, embedding, result) -> int:
        """Reranker verdicts -> reward -> R-STDP on word -> address synapses."""
        if not result.scores:
            return 0
        rewards = reranker_rewards(result.scores, [c for c, _ in result.snn_fired], **self.reward_params)
        return self.snn.feedback(text, result.snn_fired, rewards)

    # --------------------------------------------------------- persistence
    def save(self, folder=None):
        folder = Path(folder or self.folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.emb.save(folder, "embeddings")
        with open(folder / "state.pkl", "wb") as f:
            pickle.dump({"bm25": self.bm25.state(), "snn": self.snn.state()}, f)
        json.dump({"dim": self.emb.dim, "source_root": str(self.store.root), "n_each": self.n_each,
                   "rerank_depth": self.rerank_depth, "rrf_weights": self.rrf_weights,
                   "reward_params": self.reward_params, "seed": self.seed,
                   "snn_params": self.snn_params,
                   "bm25_params": {"k1": self.bm25.k1, "b": self.bm25.b, "stop": self.bm25.stop,
                                   "stem": self.bm25.stem}},
                  open(folder / "config.json", "w"), indent=1)
        if Path(self.store.db_path).resolve() != (folder / "memory.sqlite").resolve():
            import shutil
            self.store.con.commit()
            shutil.copyfile(self.store.db_path, folder / "memory.sqlite")

    @classmethod
    def load(cls, folder, embed_fn=None, reranker=None):
        folder = Path(folder)
        cfg = json.load(open(folder / "config.json"))
        mu = cls(folder, cfg["dim"], cfg["source_root"], embed_fn, reranker, cfg["snn_params"],
                 cfg["bm25_params"], cfg["n_each"], cfg["rerank_depth"], cfg["rrf_weights"],
                 cfg["reward_params"], cfg["seed"])
        mu.emb = EmbeddingStore.load(folder, "embeddings", mmap=False)
        with open(folder / "state.pkl", "rb") as f:
            st = pickle.load(f)
        mu.bm25 = BM25.from_state(st["bm25"])
        mu.snn = FeatureSNNMemory.from_state(st["snn"])
        return mu
