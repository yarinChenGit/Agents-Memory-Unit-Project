"""
Reranker cache for the stream experiment: precomputed (Colab) scores first,
cache misses scored live on the laptop with the same model, logged.

    rr = LiveCache(ds, "gte_mb", extra_path="results/stream/live_gte_mb.npz")
    rr.ensure(keys)            # scores any missing pairs on the CPU, logs them
    rr.scores[(q, c)]

- The main cache (work*/rr_cache_<key>.npz) is only read, never written.
- Live scores go to `extra_path` (separate file, reused by later runs) and to
  a miss log (`extra_path` + ".log.jsonl": one line per ensure() call that had
  misses: run label, question, number of misses, seconds).
- Live scoring has one total budget across all runs and models, kept in a file
  (live_budget.py). Past it, LiveBudgetExceeded (a MissingPairs) is raised and
  the run stops. Pairs are saved as soon as they are scored, so a stopped run
  does not lose pairs it has already paid for.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .live_budget import LiveBudget
from .reranker_zoo import Scorer, ZooCache


class LiveCache(ZooCache):
    def __init__(self, ds, key, extra_path, label="", preload=None, budget=None):
        """preload: extra read-only scores of the SAME model to use before
        live scoring (e.g. the old MiniLM BenchReranker cache).
        budget: a LiveBudget; the default is the shared project budget."""
        super().__init__(ds.work, ds.chunks, ds.qs, key, allow_new=0)
        for k, v in (preload or {}).items():
            self.scores.setdefault(k, v)
        self.ds, self.extra_path, self.label = ds, extra_path, label
        self.budget = budget or LiveBudget()
        self.n_live, self.n_extra_loaded, self._scorer = 0, 0, None
        if os.path.exists(extra_path):
            with np.load(extra_path) as z:                  # closed: Windows cannot replace an open file
                for a, b, s in zip(z["q"], z["c"], z["s"]):
                    self.scores.setdefault((int(a), int(b)), float(s))
                self.n_extra_loaded = len(z["q"])
        self.extra = {}

    def new_run(self, label):
        """reset the per-run count used for reporting (the scores and the total
        budget stay)"""
        self.label, self.n_live = label, 0

    def ensure(self, keys, q=None):
        todo = sorted(set(keys) - self.scores.keys())
        if not todo:
            return 0
        what = f"{self.key}, run {self.label or '-'}"
        self.budget.check(len(todo), what)             # before loading the model
        if self._scorer is None:
            self._scorer = Scorer(self.key, dtype="float32", device="cpu", batch_size=16)
        t = time.time()
        self.budget.charge(len(todo), what)            # before scoring: a crash can over-count, never under-count
        s = self._scorer.score([(self.ds.qs[a]["question"], self.ds.chunks[b]["text"]) for a, b in todo])
        for k, v in zip(todo, s):
            self.scores[k] = float(v)
            self.extra[k] = float(v)
        self.n_live += len(todo)
        with open(self.extra_path + ".log.jsonl", "a") as f:
            f.write(json.dumps({"run": self.label, "q": q, "misses": len(todo), "s": round(time.time() - t, 3)}) + "\n")
        self.save()
        return len(todo)

    def save(self):
        """append this run's live scores to extra_path (never to the main cache)"""
        if not self.extra:
            return
        old = {}
        if os.path.exists(self.extra_path):
            with np.load(self.extra_path) as z:
                old = {(int(a), int(b)): float(s) for a, b, s in zip(z["q"], z["c"], z["s"])}
        old.update(self.extra)
        k = sorted(old)
        os.makedirs(os.path.dirname(self.extra_path) or ".", exist_ok=True)
        tmp = self.extra_path + ".tmp.npz"
        np.savez(tmp, q=np.array([x[0] for x in k], np.int64), c=np.array([x[1] for x in k], np.int64),
                 s=np.array([old[x] for x in k], np.float32), key=self.key)
        for attempt in range(10):                      # OneDrive may hold the file for a moment
            try:
                os.replace(tmp, self.extra_path)
                break
            except PermissionError:
                time.sleep(1 + attempt)
        else:
            os.replace(tmp, self.extra_path)
        self.extra = {}
