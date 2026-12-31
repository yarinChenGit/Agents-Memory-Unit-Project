"""
Embeds the texts of DIR/texts.json like the stored chunks (work/emb.f32): BGE-large, first-token pooling,
length 1, at most 512 tokens, no question prefix, float32. Needs only this file, sentence-transformers and
the folder, so it runs on Colab or on the laptop. Stopped? The same command continues.

    python embed_fields.py DIR        # DIR/texts.json -> DIR/emb.f32 + DIR/emb.json
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

NAME, REV, BLOCK, DIM = "BAAI/bge-large-en-v1.5", "d4aa6901d3a41ba39fb536a557fa166f842b0e09", 128, 1024


def load():
    import torch
    import sentence_transformers as st
    m = st.SentenceTransformer(NAME, revision=REV)
    assert m.max_seq_length == 512 and m.get_sentence_embedding_dimension() == DIM and next(m.parameters()).dtype == torch.float32
    info = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "torch": torch.__version__, "sentence_transformers": st.__version__}
    return lambda texts: m.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False), info


def main(folder, load=load):
    raw = open(f"{folder}/texts.json", "rb").read()
    texts, out, note = json.loads(raw)["texts"], f"{folder}/emb.f32", f"{folder}/emb.json"
    head = {"model": NAME, "revision": REV, "texts_sha256": hashlib.sha256(raw).hexdigest(), "texts": len(texts)}
    state = json.load(open(note)) if os.path.exists(note) else {**head, "done": 0, "seconds": 0.0}
    if any(state[k] != v for k, v in head.items()):
        raise SystemExit(f"REFUSED: {out} belongs to other texts or another model; move it away")
    done = state["done"] if os.path.exists(out) else 0
    with open(out, "r+b" if done else "wb") as f:
        assert f.seek(0, 2) >= done * DIM * 4, "the embedding file is shorter than its note says"
        f.truncate(done * DIM * 4)                                          # a half-written block
        f.seek(0, 2)
        if done < len(texts):
            encode, info = load()
            state.update(info)
        while done < len(texts):
            t = time.time()
            E = np.asarray(encode(texts[done:done + BLOCK]), np.float32)
            assert E.shape == (len(texts[done:done + BLOCK]), DIM) and np.isfinite(E).all()
            f.write(E.tobytes())
            f.flush()
            os.fsync(f.fileno())
            done += len(E)
            state.update(done=done, seconds=round(state["seconds"] + time.time() - t, 1))
            with open(note + ".tmp", "w", newline="\n") as g:
                json.dump(state, g, indent=1)
            os.replace(note + ".tmp", note)
            print(f"{done} of {len(texts)} texts, {time.time() - t:.0f} s", flush=True)
    print("ALL DONE", json.dumps(state), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
