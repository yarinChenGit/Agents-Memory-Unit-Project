"""
LoCoMo retrieval benchmark: TPAM key-value memory vs cosine search.

Each dialogue turn is one stored chunk. Each question is labelled with the
turn(s) that answer it. We ask every retriever for its top 10 turns.

  hit@1     : the first turn returned is an evidence turn
  recall@k  : fraction of the evidence turns found in the top k

Two settings:
  per-conversation : one memory per conversation (369-689 turns)
  pooled           : all ten conversations in one memory (5,882 turns)

Usage: python locomo_benchmark.py work_dir [quick] [new]
  quick : first conversation only, no pooled test
  new   : skip the old TPAM variants (much faster); keeps the baselines
  work_dir holds chunks.json, questions.json and emb.f32 (float32 rows, any size,
  chunks first, then questions) made by prepare_locomo.py and embed.mjs.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpam_memory import TPAMMemory, ShardedTPAM, kwta_phasor

KS = (1, 5, 10)


def load(work):
    chunks = json.load(open(f"{work}/chunks.json"))
    qs = json.load(open(f"{work}/questions.json"))
    raw = np.fromfile(f"{work}/emb.f32", dtype=np.float32)
    n = len(chunks) + len(qs)
    if raw.size % n:
        raise ValueError("emb.f32 does not match chunks.json + questions.json; re-run the embedding step")
    E = raw.reshape(n, -1).astype(float)          # works for any embedding size
    print(f"loaded {n} embeddings of size {E.shape[1]}")
    return chunks, qs, E[:len(chunks)], E[len(chunks):]


def score(ranked, gold):
    """ranked: list of chunk indices, gold: set of chunk indices."""
    out = {"hit@1": float(ranked[0] in gold)}
    for k in KS[1:]:
        out[f"recall@{k}"] = len(gold & set(ranked[:k])) / len(gold)
    return out


# ------------------------------------------------------------- retrievers
def cosine_ranker(X, top=10):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    return lambda q: list(np.argsort(-(Xn @ q))[:top])


def centred_cosine_ranker(X):
    mu = X.mean(0)
    Xn = X - mu
    Xn /= np.linalg.norm(Xn, axis=1, keepdims=True)
    return lambda q: list(np.argsort(-(Xn @ (q - mu)))[:10])


def ridge_limit_ranker(X, lam=0.3):
    """What the TPAM index computes with unlimited neurons: no key crosstalk."""
    mu = X.mean(0)
    Xn = X - mu
    Xn /= np.linalg.norm(Xn, axis=1, keepdims=True)
    R = np.linalg.solve(Xn @ Xn.T + lam * np.eye(len(Xn)), Xn)
    return lambda q: list(np.argsort(-(R @ (q - mu)))[:10])


def rrf(*rankings, k=60, top=10):
    """Reciprocal rank fusion: merge several ranked lists into one."""
    score = {}
    for r in rankings:
        for pos, item in enumerate(r):
            score[item] = score.get(item, 0.0) + 1.0 / (k + pos + 1)
    return sorted(score, key=score.get, reverse=True)[:top]


def tfidf_ranker(texts, top=10):
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    T = v.fit_transform(texts)
    return lambda qtext: list(np.argsort(-(T @ v.transform([qtext]).T).toarray().ravel())[:top])


def tpam_ranker(X, mode="full", top=10, **kw):
    mem = TPAMMemory(X.shape[1], **kw)
    mem.add(X)
    mem._build()
    if mode == "full":          # index -> attractor clean-up -> readout, 10 times
        return lambda q: [h[0] for h in mem.retrieve(q, top_k=10)]
    if mode == "fast":          # one attractor run + cue-score ranking
        return lambda q: [h[0] for h in mem.rank(q, top_k=top)]
    if mode == "index_only":    # thresholded cue read out directly, no attractor
        return lambda q: list(np.argsort(-mem.overlaps(kwta_phasor(mem.cue(q), mem.K)))[:10])
    raise ValueError(mode)


def sharded_ranker(X, shard_size=600, **kw):
    mem = ShardedTPAM(X.shape[1], shard_size=shard_size, **kw)
    mem.add(X)
    for m in mem.shards:
        m._build()
    return lambda q: [h[0] for h in mem.rank(q, top_k=10)]


def evaluate(make_rankers, chunks, qs, X, Q, groups):
    """groups: list of (chunk index array, question index array)."""
    totals, cats = {}, {}
    for g, (ci, qi) in enumerate(groups):
        id2local = {(chunks[c]["conv"], chunks[c]["dia_id"]): j for j, c in enumerate(ci)}
        rankers = make_rankers(X[ci], [chunks[c]["text"] for c in ci])
        for name, (rank, use_text) in rankers.items():
            for i in qi:
                gold = {id2local[(qs[i]["conv"], d)] for d in qs[i]["evidence"]
                        if (qs[i]["conv"], d) in id2local}
                if not gold:
                    continue
                arg = (Q[i], qs[i]["question"]) if use_text == "both" else (qs[i]["question"] if use_text else Q[i])
                r = score(rank(arg), gold)
                totals.setdefault(name, []).append(r)
                cats.setdefault((name, qs[i]["category"]), []).append(r["recall@10"])
        print(f"  group {g + 1}/{len(groups)} done ({len(ci)} turns)", flush=True)
    return totals, cats


def report(title, totals, cats):
    print(f"\n{title}")
    print(f"{'method':38s} {'hit@1':>7s} {'recall@5':>9s} {'recall@10':>10s}   recall@10 by question type 1/2/3/4")
    rows = {}
    for name, rs in totals.items():
        m = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        c = [float(np.mean(cats[(name, k)])) for k in (1, 2, 3, 4)]
        rows[name] = {**m, "by_category": c, "n": len(rs)}
        print(f"{name:38s} {m['hit@1']:7.3f} {m['recall@5']:9.3f} {m['recall@10']:10.3f}   "
              + " / ".join(f"{x:.2f}" for x in c))
    return rows


def main(work, quick=False, new_only=False):
    chunks, qs, X, Q = load(work)
    conv_of_chunk = np.array([c["conv"] for c in chunks])
    conv_of_q = np.array([q["conv"] for q in qs])
    convs = sorted(set(conv_of_chunk))
    if quick:
        convs = convs[:1]

    def rankers(Xg, texts):
        r = {"cosine search (same embeddings)": (cosine_ranker(Xg), False),
             "TF-IDF word overlap": (tfidf_ranker(texts), True),
             "TPAM limit (unlimited neurons)": (ridge_limit_ranker(Xg), False)}
        sizes = (2000, 4000) if new_only else (500, 2000, 4000)
        for N in sizes:
            if not new_only:
                r[f"TPAM N={N}"] = (tpam_ranker(Xg, n_neurons=N, k_active=20, seed=1), False)
            r[f"TPAM N={N}, fast top-k readout"] = (
                tpam_ranker(Xg, "fast", n_neurons=N, k_active=20, seed=1), False)
        # --- sharper attractor (modern-Hopfield style)
        for N in (2000, 4000):
            r[f"TPAM N={N}, dense attractor"] = (
                tpam_ranker(Xg, "fast", n_neurons=N, k_active=20, seed=1, attractor="dense"), False)
        # --- hybrids with word matching (reciprocal rank fusion of two top-50 lists)
        tf50 = tfidf_ranker(texts, top=50)
        cos50 = cosine_ranker(Xg, top=50)
        tp50 = tpam_ranker(Xg, "fast", top=50, n_neurons=2000, k_active=20, seed=1, attractor="dense")
        r["HYBRID cosine + TF-IDF"] = (lambda a: rrf(cos50(a[0]), tf50(a[1])), "both")
        r["HYBRID TPAM N=2000 dense + TF-IDF"] = (lambda a: rrf(tp50(a[0]), tf50(a[1])), "both")
        if not new_only:
            r["cosine search, mean-centred"] = (centred_cosine_ranker(Xg), False)
            r["TPAM N=2000, no attractor clean-up"] = (
                tpam_ranker(Xg, "index_only", n_neurons=2000, k_active=20, seed=1), False)
            r["TPAM N=2000, Hebbian index"] = (
                tpam_ranker(Xg, n_neurons=2000, k_active=20, index="hebbian", seed=1), False)
        return r

    results = {}
    t0 = time.time()
    per_conv = [(np.flatnonzero(conv_of_chunk == c), np.flatnonzero(conv_of_q == c)) for c in convs]
    results["per_conversation"] = report(
        f"PER CONVERSATION ({len(convs)} memories, {min(len(c) for c, _ in per_conv)}-"
        f"{max(len(c) for c, _ in per_conv)} turns each)",
        *evaluate(rankers, chunks, qs, X, Q, per_conv))
    print(f"[{time.time() - t0:.0f}s]")
    if not quick:
        pooled = [(np.arange(len(chunks)), np.arange(len(qs)))]
        results["pooled"] = report(
            f"POOLED (one memory, {len(chunks)} turns)",
            *evaluate(rankers, chunks, qs, X, Q, pooled))
        print(f"[{time.time() - t0:.0f}s]")
        json.dump(results, open(f"{work}/locomo_results{'_new' if new_only else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    flags = set(sys.argv[2:])
    main(sys.argv[1], quick="quick" in flags, new_only="new" in flags)
