"""
Embed the LoCoMo turns and questions with a sentence-transformers model.

Usage:  python embed_model.py work [model_name]
  default model: BAAI/bge-large-en-v1.5   (1,024 numbers per text, ~1.3 GB download)
  stronger, about twice as slow:
                 python embed_model.py work Qwen/Qwen3-Embedding-0.6B
  the small model used before:
                 python embed_model.py work BAAI/bge-small-en-v1.5

Writes two copies of the result:
  work/emb.f32            what locomo_benchmark.py reads
  work/emb_<model>.f32    a named copy, so you can switch models later by
                          copying it over emb.f32
If work/emb.f32 already exists it is first kept as work/emb_backup_<size>d.f32.
"""
import json, os, re, shutil, sys, time
import numpy as np
from sentence_transformers import SentenceTransformer

work = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "BAAI/bge-large-en-v1.5"
texts = json.load(open(f"{work}/texts.json", encoding="utf-8"))
n_chunks = len(json.load(open(f"{work}/chunks.json", encoding="utf-8")))
turns, questions = texts[:n_chunks], texts[n_chunks:]

print(f"loading {name} (downloads on first use) ...", flush=True)
model = SentenceTransformer(name)
kw = dict(batch_size=16, normalize_embeddings=True)

# Retrieval models want questions marked as questions; each family has its own way.
q_kw = {}
if (getattr(model, "prompts", None) or {}).get("query"):        # e.g. Qwen3-Embedding
    q_kw = {"prompt_name": "query"}
    print("questions use the model's built-in 'query' prompt")
elif re.search(r"bge-(small|base|large)-en", name.lower()):
    questions = ["Represent this sentence for searching relevant passages: " + q for q in questions]
    print("questions use the BGE search prefix")

# Time a small sample first, so you know how long the full run will take.
t0 = time.time()
model.encode(turns[:48], **kw, show_progress_bar=False)
per_text = (time.time() - t0) / 48
print(f"speed test: {1 / per_text:.1f} texts/s, so about "
      f"{per_text * len(texts) / 60:.0f} minutes for all {len(texts):,} texts", flush=True)

t0 = time.time()
E_turns = model.encode(turns, **kw, show_progress_bar=True)
E_q = model.encode(questions, **kw, **q_kw, show_progress_bar=True)
E = np.vstack([E_turns, E_q]).astype(np.float32)

main_file = f"{work}/emb.f32"
if os.path.exists(main_file):
    old_dim = os.path.getsize(main_file) // 4 // len(texts)
    backup = f"{work}/emb_backup_{old_dim}d.f32"
    if not os.path.exists(backup):
        shutil.copyfile(main_file, backup)
        print(f"kept the previous embeddings as {backup}")
named = f"{work}/emb_{re.sub(r'[^A-Za-z0-9.]+', '-', name.split('/')[-1])}.f32"
E.tofile(named)
shutil.copyfile(named, main_file)
print(f"{name}: saved {len(E_turns)} turns + {len(E_q)} questions, size {E.shape[1]}, "
      f"{(time.time() - t0) / 60:.1f} min\n  -> {main_file}\n  -> {named}")
