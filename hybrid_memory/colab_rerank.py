"""
Score reranker pairs on Google Colab (GPU). Upload todo.npz, check.npz,
texts.json and this file to the Colab session's working folder, then run in
a cell:

    !pip -q install sentence-transformers==5.1.2
    !python colab_rerank.py

Writes rerank_scores.npz (q, c, s, plus check_s for the consistency check);
download it. Progress is saved every 50,000 pairs to rerank_scores_partial.npz,
and a rerun continues from it if the session was interrupted.

Same model and settings as on the laptop: cross-encoder/ms-marco-MiniLM-L-6-v2,
max_length 512, raw logits, full precision (fp32; do not switch to fp16).
"""
import json
import os
import time

import numpy as np
import torch
from sentence_transformers import CrossEncoder

T = json.load(open("texts.json", encoding="utf-8"))
todo, chk = np.load("todo.npz"), np.load("check.npz")
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {dev}; model {T['model']}, max_length {T['max_length']}; {len(todo['q']):,} pairs to score")
model = CrossEncoder(T["model"], max_length=T["max_length"], device=dev)


def score(qs, cs):
    pairs = [(T["questions"][str(q)], T["chunks"][str(c)]) for q, c in zip(qs, cs)]
    return np.asarray(model.predict(pairs, batch_size=256, show_progress_bar=False), dtype=np.float32).ravel()


# 1. consistency check against pairs the laptop already scored
check_s = score(chk["q"], chk["c"]) if len(chk["q"]) else np.zeros(0, np.float32)
d = np.abs(check_s - chk["s"])
print(f"check vs laptop on {len(d)} pairs: max |diff| {d.max():.2e}, mean {d.mean():.2e} "
      f"({'OK' if d.max() < 1e-2 else 'MISMATCH - stop and check versions'})")

# 2. the remaining pairs, with resume
q_all, c_all = todo["q"], todo["c"]
s_all = np.full(len(q_all), np.nan, np.float32)
start = 0
if os.path.exists("rerank_scores_partial.npz"):
    p = np.load("rerank_scores_partial.npz")
    start = int(p["done"])
    s_all[:start] = p["s"][:start]
    print(f"resuming after {start:,} pairs")
t0, block = time.time(), 50_000
for a in range(start, len(q_all), block):
    b = min(a + block, len(q_all))
    s_all[a:b] = score(q_all[a:b], c_all[a:b])
    np.savez("rerank_scores_partial.npz", s=s_all, done=b)
    rate = (b - start) / (time.time() - t0)
    print(f"{b:,}/{len(q_all):,} pairs, {rate:.0f} pairs/s, about {(len(q_all) - b) / rate / 60:.1f} min left",
          flush=True)
assert not np.isnan(s_all).any()
np.savez("rerank_scores.npz", q=q_all, c=c_all, s=s_all, check_s=check_s)
print("done: download rerank_scores.npz")
