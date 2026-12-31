"""
Colab, after step0_colab/score_step0.py in the same session (its 500-pair check covers the model):
3 LIMIT pairs with gte_mb, fp32, chunk text alone, as in work_limit/rr_cache_gte_mb.npz.

    python score_limit3.py /content/step0_colab        # -> limit3_scores.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(step0, scorer=None):
    P = json.load(open(f"{HERE}/limit3.json", encoding="utf-8"))
    assert len(P["pairs"]) == 3
    if scorer is None:
        assert os.path.exists(f"{step0}/out/scores.npz"), "run score_step0.py first"
        sys.path.insert(0, step0)
        from reranker_zoo import Scorer
        scorer = Scorer("gte_mb", dtype="float32", device="cuda", batch_size=64)
    s = [float(x) for x in scorer.score([(P["question"], p["text"]) for p in P["pairs"]])]
    out = {"q": P["q"], "scores": {str(p["c"]): x for p, x in zip(P["pairs"], s)}, "lower right chunk": P["lower_right_chunk_score"],
           "all below the lower right chunk": max(s) < P["lower_right_chunk_score"]}
    json.dump(out, open(f"{HERE}/limit3_scores.json", "w"), indent=1)
    print(json.dumps(out), "\nLIMIT3 DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
