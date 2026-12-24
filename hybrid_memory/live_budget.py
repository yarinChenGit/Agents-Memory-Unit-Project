"""
Total budget for live-scored reranker pairs, shared by all runs and all models.

The rule: at most 300 pairs may be scored live on the laptop in total, across
all runs, counted from after the confirmation run of 15 December 2026. The
count is kept in results/live_budget.json, so a new run or a new process
continues from it.

    budget = LiveBudget()
    budget.check(n)     # raises LiveBudgetExceeded if n more pairs do not fit
    budget.charge(n)    # check, then write the new count to the file

- A request that does not fit is refused whole; nothing is counted.
- An unreadable file is an error, never a fresh start. A missing file counts
  as 0 used, so do not delete it.
- One process at a time (the project rule); there is no file lock.
- Raising the limit is the user's decision: change LIMIT only when told to.
"""
from __future__ import annotations

import json
import os
import time

from .reranker_zoo import MissingPairs

LIMIT = 300
# Approved by the project owner on 24 December 2026, for the long-learning experiment only
# (stream_long.py, docs/LONG_STREAM.md): 3,500 pairs in total. Every other caller keeps LIMIT.
EXCEPTIONS = {"long_stream": 3500}
PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "live_budget.json")


class LiveBudgetExceeded(MissingPairs):
    pass


class LiveBudget:
    def __init__(self, path=PATH, limit=LIMIT, exception=None):
        # exception: a name in EXCEPTIONS; an unknown name is a KeyError
        self.path, self.general, self.exception = str(path), limit, exception
        self.limit = limit if exception is None else EXCEPTIONS[exception]

    def used(self):
        if not os.path.exists(self.path):
            return 0
        try:
            with open(self.path, encoding="utf-8") as f:
                n = json.load(f)["used"]
            if type(n) is not int or n < 0:
                raise ValueError(f"used = {n!r}")
        except (ValueError, KeyError, TypeError) as e:
            raise RuntimeError(f"cannot read the live-scoring count in {self.path} ({e}); "
                               "repair it before scoring any pair") from e
        return n

    def check(self, n, what=""):
        used = self.used()
        if used + n > self.limit:
            raise LiveBudgetExceeded(
                f"LIVE-SCORING BUDGET REACHED{' (' + what + ')' if what else ''}: {used} of {self.limit} pairs used "
                f"in total across all runs, {n} more needed. Nothing more was scored. "
                f"Stop and ask the user before going on. Count: {self.path}")
        return used

    def charge(self, n, what=""):
        used = self.check(n, what) + n
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            d = {"used": used, "limit": self.general, "last": what,
                 "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
            if self.exception:
                d["exception"] = {"only_for": self.exception, "total": self.limit}
            json.dump(d, f, indent=1)
        for attempt in range(10):                      # OneDrive may hold the file for a moment
            try:
                return os.replace(tmp, self.path)
            except PermissionError:
                time.sleep(1 + attempt)
        os.replace(tmp, self.path)
