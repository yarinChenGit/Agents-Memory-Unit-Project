"""
Step 0: the bundle for the missing A3 scores (tuning questions, no model, no gold labels).

    python results/ideas/step0_colab/build_bundle.py      # from the project root
"""
import json
import os
import shutil
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.getcwd())
from hybrid_memory import bench_data
from hybrid_memory.bonus_test import cached, load_lists
from hybrid_memory.colab_ctx_rerank import file_sha
from hybrid_memory.context_text import ContextText
from hybrid_memory.reranker_zoo import MODELS

D = os.path.dirname(os.path.abspath(__file__))
ds = bench_data.load("locomo")
S = cached(ds)
top = sorted({(q, c) for s in ("per_conversation", "pooled") for (seed, q), v in load_lists(s).items()
              if seed in (1, 2, 3) and ds.qs[q]["conv"] <= 2 for c in v[0][:20]})
miss = {f: [k for k in top if k not in S[f]] for f in ("A0", "A3")}
assert not miss["A0"] and len(miss["A3"]) == 378, {f: len(v) for f, v in miss.items()}
keys, rng = miss["A3"], np.random.default_rng(0)
check = []
for f in ("A0", "A3"):
    have = [k for k in top if k in S[f]]
    check += [(f, *have[j]) for j in sorted(rng.choice(len(have), 250, replace=False))]
ctx = ContextText(ds.chunks)
allk = [("A3", *k) for k in keys] + check
T = {"questions": {str(q): ds.qs[q]["question"] for q in sorted({k[1] for k in allk})},
     "chunks": {f: {str(c): ctx.build(c, f) for c in sorted({k[2] for k in allk if k[0] == f})} for f in ("A0", "A3")}}
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODELS["gte_mb"][0], revision=MODELS["gte_mb"][1], local_files_only=True)
ln = [len(tok(T["questions"][str(q)], T["chunks"][f][str(c)])["input_ids"]) for f, q, c in allk]
assert max(ln) <= MODELS["gte_mb"][3], "a pair would be cut"
json.dump(T, open(f"{D}/texts.json", "w", encoding="utf-8"))
np.savez(f"{D}/pairs.npz", q=np.array([k[0] for k in keys]), c=np.array([k[1] for k in keys]))
json.dump([[f, q, c, S[f][q, c]] for f, q, c in check], open(f"{D}/check.json", "w"))
shutil.copyfile("hybrid_memory/reranker_zoo.py", f"{D}/reranker_zoo.py")
names = ("texts.json", "pairs.npz", "check.json", "reranker_zoo.py", "score_step0.py")
json.dump({"run": "step0", "rev": MODELS["gte_mb"][1], **{n: file_sha(f"{D}/{n}") for n in names}}, open(f"{D}/manifest.json", "w"), indent=1)
with zipfile.ZipFile(f"{D}/step0_colab.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for n in (*names, "manifest.json"):
        z.write(f"{D}/{n}", f"step0_colab/{n}")
print(f"{len(keys)} pairs, {len(check)} check, tokens mean {np.mean(ln):.0f} max {max(ln)}; zip {os.path.getsize(f'{D}/step0_colab.zip'):,} bytes")
print("sha256", file_sha(f"{D}/step0_colab.zip"))
