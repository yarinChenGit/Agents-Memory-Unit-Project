"""
LoCoMo retrieval benchmark: TPAM key-value memory vs cosine search.

Each dialogue turn is one stored chunk. Each question is labelled with the
turn(s) that answer it. We ask every retriever for its top 10 turns.

  hit@1     : the first turn returned is an evidence turn
  recall@k  : fraction of the evidence turns found in the top k

Two settings:
  per-conversation : one memory per conversation (369-689 turns)
  pooled           : all ten conversations in one memory (5,882 turns)

Usage: python locomo_benchmark.py work_dir [quick] [new] [rerank] [reranker=MODEL]
  quick    : first conversation only, no pooled test
  new      : skip the old TPAM variants (much faster); keeps the baselines
  rerank   : also rerank the top 30 of cosine, TPAM and both hybrids with a
             cross-encoder and keep the best 10. Scores are cached in
             work_dir/rerank_cache_*.npz, so a second run costs nothing and an
             interrupted run resumes where it stopped.
  reranker=MODEL : cross-encoder to use (default cross-encoder/ms-marco-MiniLM-L-6-v2)

  work_dir holds chunks.json, questions.json and emb.f32 (float32 rows, any
  size, chunks first, then questions) made by prepare_locomo.py and
  embed_model.py.
"""
import json, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpam_memory import TPAMMemory, ShardedTPAM, kwta_phasor

KS = (1, 5, 10)
RERANK_DEPTH = 30                      # candidates handed to the reranker
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load(work):
    chunks = json.load(open(f"{work}/chunks.json", encoding="utf-8"))
    qs = json.load(open(f"{work}/questions.json", encoding="utf-8"))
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


# --------------------------------------------------------------- reranker
class Reranker:
    """Cross-encoder scores for (question, turn) pairs, cached on disk.

    A pair is identified by (question index, global chunk index), so the cache
    stays valid across embedding models and across the per-conversation and
    pooled settings. It is tied to one reranker model and one chunks/questions
    pair.
    """

    def __init__(self, work, chunks, qs, model_name=DEFAULT_RERANKER, score_fn=None):
        self.chunks, self.qs, self.model_name = chunks, qs, model_name
        self._score_fn, self._model = score_fn, None
        slug = re.sub(r"[^A-Za-z0-9]+", "-", model_name).strip("-")
        self.path = f"{work}/rerank_cache_{slug}.npz"
        self.scores = {}
        if os.path.exists(self.path):
            z = np.load(self.path)
            if int(z["n_chunks"]) == len(chunks) and int(z["n_questions"]) == len(qs):
                self.scores = {(int(a), int(b)): float(s)
                               for a, b, s in zip(z["q"], z["c"], z["s"])}
                print(f"reranker cache: {len(self.scores):,} scores loaded from {self.path}")
            else:
                print("reranker cache ignored: it was made for different chunks/questions")

    def _save(self):
        keys = np.array(list(self.scores.keys()), dtype=np.int64).reshape(-1, 2)
        tmp = self.path + ".tmp.npz"
        np.savez(tmp, q=keys[:, 0], c=keys[:, 1],
                 s=np.array(list(self.scores.values()), dtype=np.float32),
                 n_chunks=len(self.chunks), n_questions=len(self.qs))
        os.replace(tmp, self.path)

    def _score(self, pairs):
        if self._score_fn is not None:
            return self._score_fn(pairs)
        if self._model is None:
            from sentence_transformers import CrossEncoder
            print(f"loading reranker {self.model_name} ...", flush=True)
            self._model = CrossEncoder(self.model_name, max_length=256)
        return self._model.predict(pairs, batch_size=64, show_progress_bar=False)

    def ensure(self, keys, block=2048):
        """Score every (question index, chunk index) pair not yet cached."""
        todo = sorted(set(keys) - self.scores.keys())
        if not todo:
            return
        print(f"  reranking {len(todo):,} new pairs ({len(set(keys)) - len(todo):,} already cached)",
              flush=True)
        t0 = time.time()
        for start in range(0, len(todo), block):
            part = todo[start:start + block]
            pairs = [(self.qs[q]["question"], self.chunks[c]["text"]) for q, c in part]
            for key, s in zip(part, np.asarray(self._score(pairs), dtype=float).ravel()):
                self.scores[key] = float(s)
            self._save()
            done = start + len(part)
            rate = done / max(time.time() - t0, 1e-9)
            print(f"    {done:,}/{len(todo):,} pairs, {rate:.0f} pairs/s, "
                  f"about {(len(todo) - done) / rate / 60:.1f} min left", flush=True)

    def rerank(self, q, global_cands, top=10):
        """Reorder candidate chunk indices by cross-encoder score, best first."""
        order = sorted(range(len(global_cands)),
                       key=lambda j: -self.scores[(q, global_cands[j])])
        return order[:top]


def word_overlap_scorer(pairs):
    """Stand-in scorer used only to test the reranking plumbing without a model."""
    tok = lambda s: set(re.findall(r"[a-z0-9]+", s.lower()))
    return [len(tok(a) & tok(b)) / (len(tok(a) | tok(b)) or 1) for a, b in pairs]


# ------------------------------------------------------------- evaluation
class Lazy(dict):
    """Per-question results of the basic retrievers, computed on first use."""

    def __init__(self, prims, q_emb, q_text):
        super().__init__()
        self._prims, self._q = prims, (q_emb, q_text)

    def __missing__(self, key):
        fn, takes = self._prims[key]
        self[key] = [int(i) for i in fn(self._q[1] if takes == "text" else self._q[0])]
        return self[key]


def evaluate(make_methods, chunks, qs, X, Q, groups, reranker=None):
    """groups: list of (chunk index array, question index array).

    make_methods(X_group, texts) -> (prims, methods)
      prims   : name -> (callable, "emb" | "text")   basic retrievers
      methods : name -> (callable(Lazy) -> ranked local indices, rerank: bool)
    Methods flagged for reranking must return at least RERANK_DEPTH candidates;
    their first 10 are the un-reranked result.
    """
    totals, cats = {}, {}

    def record(name, ranked, gold, category):
        r = score(ranked, gold)
        totals.setdefault(name, []).append(r)
        cats.setdefault((name, category), []).append(r["recall@10"])

    for g, (ci, qi) in enumerate(groups):
        id2local = {(chunks[c]["conv"], chunks[c]["dia_id"]): j for j, c in enumerate(ci)}
        prims, methods = make_methods(X[ci], [chunks[c]["text"] for c in ci])
        pending = []                                   # (name, q, gold, candidates)
        for i in qi:
            gold = {id2local[(qs[i]["conv"], d)] for d in qs[i]["evidence"]
                    if (qs[i]["conv"], d) in id2local}
            if not gold:
                continue
            P = Lazy(prims, Q[i], qs[i]["question"])
            for name, (fn, do_rerank) in methods.items():
                ranked = fn(P)
                record(name, ranked[:10], gold, qs[i]["category"])
                if do_rerank and reranker is not None:
                    pending.append((name, int(i), gold, ranked[:RERANK_DEPTH]))
        if pending:
            reranker.ensure([(q, int(ci[c])) for _, q, _, cand in pending for c in cand])
            for name, q, gold, cand in pending:
                order = reranker.rerank(q, [int(ci[c]) for c in cand])
                record(name + " + rerank", [cand[j] for j in order], gold, qs[q]["category"])
        print(f"  group {g + 1}/{len(groups)} done ({len(ci)} turns)", flush=True)
    return totals, cats


def report(title, totals, cats):
    print(f"\n{title}")
    print(f"{'method':44s} {'hit@1':>7s} {'recall@5':>9s} {'recall@10':>10s}   recall@10 by question type 1/2/3/4")
    rows = {}
    names = [n for n in totals if not n.endswith("+ rerank")] + \
            [n for n in totals if n.endswith("+ rerank")]
    for name in names:
        rs = totals[name]
        m = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        c = [float(np.mean(cats[(name, k)])) for k in (1, 2, 3, 4)]
        rows[name] = {**m, "by_category": c, "n": len(rs)}
        print(f"{name:44s} {m['hit@1']:7.3f} {m['recall@5']:9.3f} {m['recall@10']:10.3f}   "
              + " / ".join(f"{x:.2f}" for x in c))
    return rows


def main(work, quick=False, new_only=False, rerank=False,
         reranker_name=DEFAULT_RERANKER, fake_rerank=False):
    chunks, qs, X, Q = load(work)
    conv_of_chunk = np.array([c["conv"] for c in chunks])
    conv_of_q = np.array([q["conv"] for q in qs])
    convs = sorted(set(conv_of_chunk))
    if quick:
        convs = convs[:1]
    reranker = None
    if fake_rerank:
        reranker = Reranker(work, chunks, qs, "fake-word-overlap", word_overlap_scorer)
    elif rerank:
        reranker = Reranker(work, chunks, qs, reranker_name)

    dense = dict(k_active=20, seed=1, attractor="dense")

    def make_methods(Xg, texts):
        prims = {"cos": (cosine_ranker(Xg, top=50), "emb"),
                 "tfidf": (tfidf_ranker(texts, top=50), "text"),
                 "limit": (ridge_limit_ranker(Xg), "emb")}
        for N in (2000, 4000, 8000):
            prims[f"tpam{N}"] = (tpam_ranker(Xg, "fast", top=50, n_neurons=N, **dense), "emb")

        methods = {
            "cosine search (same embeddings)": (lambda P: P["cos"], True),
            "TF-IDF word overlap": (lambda P: P["tfidf"], False),
            "TPAM limit (unlimited neurons)": (lambda P: P["limit"], False),
            "TPAM N=2000, dense attractor": (lambda P: P["tpam2000"], False),
            "TPAM N=4000, dense attractor": (lambda P: P["tpam4000"], False),
            "TPAM N=8000, dense attractor": (lambda P: P["tpam8000"], True),
            "HYBRID cosine + TF-IDF":
                (lambda P: rrf(P["cos"], P["tfidf"], top=RERANK_DEPTH), True),
            "HYBRID TPAM N=2000 dense + TF-IDF":
                (lambda P: rrf(P["tpam2000"], P["tfidf"], top=RERANK_DEPTH), False),
            "HYBRID TPAM N=8000 dense + TF-IDF":
                (lambda P: rrf(P["tpam8000"], P["tfidf"], top=RERANK_DEPTH), True),
        }
        if not new_only:                                   # older variants
            lin = dict(k_active=20, seed=1)
            for N in (500, 2000, 4000):
                prims[f"old{N}"] = (tpam_ranker(Xg, n_neurons=N, **lin), "emb")
                methods[f"TPAM N={N}"] = (lambda P, k=f"old{N}": P[k], False)
            for N in (2000, 4000):
                prims[f"fast{N}"] = (tpam_ranker(Xg, "fast", n_neurons=N, **lin), "emb")
                methods[f"TPAM N={N}, fast top-k readout"] = (lambda P, k=f"fast{N}": P[k], False)
            prims["centred"] = (centred_cosine_ranker(Xg), "emb")
            prims["index_only"] = (tpam_ranker(Xg, "index_only", n_neurons=2000, **lin), "emb")
            prims["hebbian"] = (tpam_ranker(Xg, n_neurons=2000, index="hebbian", **lin), "emb")
            methods["cosine search, mean-centred"] = (lambda P: P["centred"], False)
            methods["TPAM N=2000, no attractor clean-up"] = (lambda P: P["index_only"], False)
            methods["TPAM N=2000, Hebbian index"] = (lambda P: P["hebbian"], False)
            if len(Xg) > 1000:      # only the pooled memory is big enough to split
                n_sh = int(np.ceil(len(Xg) / 600))
                for N in (2000, 4000):
                    prims[f"shard{N}"] = (sharded_ranker(Xg, 600, n_neurons=N, **lin), "emb")
                    methods[f"Sharded TPAM {n_sh} x N={N}, fast readout"] = (
                        lambda P, k=f"shard{N}": P[k], False)
        return prims, methods

    results = {}
    t0 = time.time()
    per_conv = [(np.flatnonzero(conv_of_chunk == c), np.flatnonzero(conv_of_q == c)) for c in convs]
    results["per_conversation"] = report(
        f"PER CONVERSATION ({len(convs)} memories, {min(len(c) for c, _ in per_conv)}-"
        f"{max(len(c) for c, _ in per_conv)} turns each)",
        *evaluate(make_methods, chunks, qs, X, Q, per_conv, reranker))
    print(f"[{time.time() - t0:.0f}s]")
    if not quick:
        pooled = [(np.arange(len(chunks)), np.arange(len(qs)))]
        results["pooled"] = report(
            f"POOLED (one memory, {len(chunks)} turns)",
            *evaluate(make_methods, chunks, qs, X, Q, pooled, reranker))
        print(f"[{time.time() - t0:.0f}s]")
        tag = ("_new" if new_only else "") + ("_rerank" if reranker else "") + f"_{X.shape[1]}d"
        results["settings"] = {"embedding_dim": int(X.shape[1]),
                               "reranker": reranker.model_name if reranker else None}
        json.dump(results, open(f"{work}/locomo_results{tag}.json", "w"), indent=1)
        print(f"saved {work}/locomo_results{tag}.json")


if __name__ == "__main__":
    flags = [a for a in sys.argv[2:] if "=" not in a]
    opts = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    main(sys.argv[1], quick="quick" in flags, new_only="new" in flags,
         rerank="rerank" in flags, fake_rerank="rerank_fake" in flags,
         reranker_name=opts.get("reranker", DEFAULT_RERANKER))
