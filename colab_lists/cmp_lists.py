"""Colab: compare freshly built lists with the saved seed-1 tuning lists (ids only)."""
import json, sys
import numpy as np, scipy, sklearn
sl = json.load(open("/content/shortlists.json"))
print("numpy", np.__version__, "scipy", scipy.__version__, "sklearn", sklearn.__version__)
for s in ("pooled", "per_conversation"):
    z = np.load(f"{sys.argv[1]}/lists_{s}.npz"); m = z["seed"] == 1
    L = {}
    for q, c in zip(z["q"][m].tolist(), z["c"][m].tolist()):
        L.setdefault(q, []).append(c)
    r = sl["locomo|" + s]
    print(s, "questions", len(r), "different top 30:", sum(L[int(q)][:30] != v["fused"] for q, v in r.items()))
