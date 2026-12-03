"""
Embed the LoCoMo turns and questions with any sentence-transformers model.

Usage:  python embed_model.py work [model_name]
  default model: BAAI/bge-base-en-v1.5
  examples:      python embed_model.py work BAAI/bge-large-en-v1.5
                 python embed_model.py work Qwen/Qwen3-Embedding-0.6B
Overwrites work/emb.f32, which locomo_benchmark.py reads (any embedding size).
"""
import json, sys, time
import numpy as np
from sentence_transformers import SentenceTransformer

work = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "BAAI/bge-base-en-v1.5"
texts = json.load(open(f"{work}/texts.json"))
n_chunks = len(json.load(open(f"{work}/chunks.json")))
turns, questions = texts[:n_chunks], texts[n_chunks:]

model = SentenceTransformer(name)
kw = dict(batch_size=16, normalize_embeddings=True, show_progress_bar=True)

# Retrieval models want questions marked as questions; each family has its own way.
if "bge" in name.lower() and "m3" not in name.lower():
    q_kw = {}
    questions = ["Represent this sentence for searching relevant passages: " + q for q in questions]
elif "query" in getattr(model, "prompts", {}):       # e.g. Qwen3-Embedding
    q_kw = {"prompt_name": "query"}
else:
    q_kw = {}

t0 = time.time()
E_turns = model.encode(turns, **kw)
E_q = model.encode(questions, **kw, **q_kw)
np.vstack([E_turns, E_q]).astype(np.float32).tofile(f"{work}/emb.f32")
print(f"{name}: saved {len(E_turns)} turns + {len(E_q)} questions, "
      f"size {E_turns.shape[1]}, {time.time() - t0:.0f}s")
