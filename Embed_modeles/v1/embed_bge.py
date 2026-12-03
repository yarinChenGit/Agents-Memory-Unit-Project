"""
Embed the LoCoMo turns and questions with BAAI/bge-small-en-v1.5.

Usage:  python embed_bge.py work
  work = the folder made by prepare_locomo.py (has chunks.json, questions.json, texts.json)
Writes work/emb.f32, which locomo_benchmark.py reads.
"""
import json, sys
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # BGE's advice

work = sys.argv[1]
texts = json.load(open(f"{work}/texts.json"))
n_chunks = len(json.load(open(f"{work}/chunks.json")))

model = SentenceTransformer(MODEL)
chunks = model.encode(texts[:n_chunks], batch_size=64,
                      normalize_embeddings=True, show_progress_bar=True)
questions = model.encode([QUERY_PREFIX + q for q in texts[n_chunks:]], batch_size=64,
                         normalize_embeddings=True, show_progress_bar=True)

np.vstack([chunks, questions]).astype(np.float32).tofile(f"{work}/emb.f32")
print(f"saved {len(chunks)} turns + {len(questions)} questions, size {chunks.shape[1]}")
