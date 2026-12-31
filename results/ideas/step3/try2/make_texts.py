"""Step 3: the texts for the pairs of pairs.npz. Chunk texts as in Step 0 (A0 = chunk alone, A3 = with date and previous turn). No label.

    PYTHONHASHSEED=1 python -m results.ideas.step3.try2.make_texts      # or run it from the project root
"""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from hybrid_memory.context_text import ContextText
from hybrid_memory.ideas import step3_search as s3
from hybrid_memory.reranker_zoo import MODELS

w, D = s3.World(), "results/ideas/step3/try2"
P, rw, ctx = np.load(f"{D}/pairs.npz"), s3.load_rewrites(w)[0], ContextText(w.ds.chunks)
T = {"questions": {str(q): [w.text(q), *(rw[q].get(k, "") for k in s3.KINDS)] for q in sorted(set(P["q"].tolist()))},
     "chunks": {f: {str(c): ctx.build(c, f) for c in sorted(set(P["c"][P["fmt"] == i].tolist()))} for i, f in enumerate(("A0", "A3"))}}
assert all(T["questions"][str(q)][k] for q, k in set(zip(P["q"].tolist(), P["kind"].tolist())))
old = json.load(open("results/ideas/step3/gte/check_texts.json", encoding="utf-8"))["chunks"]
same = [T["chunks"][f][c] == t for f in old for c, t in old[f].items() if c in T["chunks"][f]]
assert all(same) and len(same) > 100, "the chunk texts differ from those of Step 0"
os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODELS["gte_mb"][0], revision=MODELS["gte_mb"][1], local_files_only=True)
n = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])
Q, C = {(q, k): n(t) for q, v in T["questions"].items() for k, t in enumerate(v)}, [{c: n(t) for c, t in T["chunks"][f].items()} for f in ("A0", "A3")]
L = np.array([Q[str(q), k] + C[f][str(c)] + 3 for q, c, k, f in zip(*(P[x].tolist() for x in ("q", "c", "kind", "fmt")))])
os.makedirs(f"{D}/lambda/pairs1", exist_ok=True)
with open(f"{D}/lambda/pairs1/texts.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(T, f)
shutil.copyfile(f"{D}/pairs.npz", f"{D}/lambda/pairs1/pairs.npz")
print(f"{len(L)} pairs, {len(same)} chunk texts equal those of Step 0, tokens mean {L.mean():.0f}, max {L.max()}, over 512: {(L > 512).sum()}")
