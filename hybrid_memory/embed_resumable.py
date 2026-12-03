"""
Resumable version of Embed_modeles/embed_model.py, for long runs (full LIMIT).

Same model, same settings: normalize_embeddings=True, batch_size=16, BGE
search prefix on the questions (or the model's own 'query' prompt). Output is
the same file layout: <work>/emb.f32 = chunks first, then questions, float32.

It works in blocks of 512 texts and appends each finished block to
<work>/emb_partial_<model>.f32, with progress in <work>/emb_partial_<model>.json.
Stop it at any time (Ctrl+C, closing the window, a reboot): run the same
command again and it continues after the last finished block. When every text
is done it writes <work>/emb_<model>.f32 and copies it to <work>/emb.f32.

Usage (cmd, from the project folder):
    python -m hybrid_memory.embed_resumable work_limit
    python -m hybrid_memory.embed_resumable work_limit BAAI/bge-large-en-v1.5
Progress, from another cmd window:
    type work_limit\\emb_partial_bge-large-en-v1.5.json
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time

import numpy as np

BLOCK = 512


def main(work, name="BAAI/bge-large-en-v1.5"):
    from sentence_transformers import SentenceTransformer
    texts = json.load(open(f"{work}/texts.json", encoding="utf-8"))
    n_chunks = len(json.load(open(f"{work}/chunks.json", encoding="utf-8")))
    slug = re.sub(r"[^A-Za-z0-9.]+", "-", name.split("/")[-1])
    part_path = f"{work}/emb_partial_{slug}.f32"
    prog_path = f"{work}/emb_partial_{slug}.json"

    named = f"{work}/emb_{slug}.f32"
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {}
    if (os.path.exists(named) and not os.path.exists(part_path) and prog.get("model") == name
            and prog.get("done") == len(texts)):
        print("all texts were already embedded; only the final copy is redone", flush=True)
        return _finish(work, named, len(texts))

    print(f"loading {name} ...", flush=True)
    model = SentenceTransformer(name)
    dim = model.get_sentence_embedding_dimension()
    q_kw, prefix = {}, ""
    if (getattr(model, "prompts", None) or {}).get("query"):
        q_kw = {"prompt_name": "query"}
    elif re.search(r"bge-(small|base|large)-en", name.lower()):
        prefix = "Represent this sentence for searching relevant passages: "

    # resume: trust only whole rows that the progress file vouches for
    done = 0
    if os.path.exists(prog_path) and os.path.exists(part_path):
        prog = json.load(open(prog_path))
        if prog.get("model") == name and prog.get("n_texts") == len(texts):
            done = min(prog["done"], os.path.getsize(part_path) // (4 * dim))
            with open(part_path, "r+b") as f:          # drop a half-written block
                f.truncate(done * 4 * dim)
            print(f"resuming after {done:,} of {len(texts):,} texts", flush=True)
    if done == 0 and os.path.exists(part_path):
        os.remove(part_path)

    t0, start_done = time.time(), done
    while done < len(texts):
        end = min(done + BLOCK, len(texts))
        if end > n_chunks and done < n_chunks:     # never mix chunks and questions in a block
            end = n_chunks
        block = texts[done:end]
        if done >= n_chunks:
            E = model.encode([prefix + t for t in block], batch_size=16, normalize_embeddings=True,
                             show_progress_bar=False, **q_kw)
        else:
            E = model.encode(block, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        with open(part_path, "ab") as f:
            f.write(np.asarray(E, dtype=np.float32).tobytes())
            f.flush()
            os.fsync(f.fileno())
        done = end
        rate = (done - start_done) / max(time.time() - t0, 1e-9)
        eta = (len(texts) - done) / max(rate, 1e-9) / 60
        json.dump({"model": name, "n_texts": len(texts), "done": done, "texts_per_s": round(rate, 2),
                   "eta_min": round(eta, 1), "updated": time.strftime("%Y-%m-%d %H:%M:%S")},
                  open(prog_path, "w"))
        print(f"{done:,}/{len(texts):,} texts, {rate:.1f} texts/s, about {eta:.0f} min left", flush=True)

    os.replace(part_path, named)
    _finish(work, named, len(texts))


def _finish(work, named, n_texts):
    """Copy the finished file to emb.f32 atomically (tmp file + rename), so an
    interruption here never leaves a half-written emb.f32."""
    main_file = f"{work}/emb.f32"
    if os.path.exists(main_file) and os.path.getsize(main_file) != os.path.getsize(named):
        old_dim = os.path.getsize(main_file) // 4 // n_texts
        backup = f"{work}/emb_backup_{old_dim}d.f32"
        if old_dim and os.path.getsize(main_file) == old_dim * 4 * n_texts and not os.path.exists(backup):
            shutil.copyfile(main_file, backup)
    tmp = main_file + ".tmp"
    shutil.copyfile(named, tmp)
    os.replace(tmp, main_file)
    dim = os.path.getsize(named) // 4 // n_texts
    print(f"finished: {n_texts:,} texts, size {dim} -> {main_file} and {named}")


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:3]))
