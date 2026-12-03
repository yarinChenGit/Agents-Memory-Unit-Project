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
  pooled   : run only the pooled memory (skip one-memory-per-conversation)
  new      : skip the old TPAM variants (much faster); keeps the baselines
  rerank   : also rerank the top 30 of cosine, TPAM and both hybrids with a
             cross-encoder and keep the best 10. Scores are cached in
             work_dir/rerank_cache_*.npz, so a second run costs nothing and an
             interrupted run resumes where it stopped.
  reranker=MODEL : cross-encoder to use (default cross-encoder/ms-marco-MiniLM-L-6-v2)
  ridge=R  : ridge value of the TPAM index (default 0.3)
  link=G   : link each turn to the next turn of its session with strength G
             and add rows for TPAM with these links (default 0 = no links)
  coslink=G: neighbour strength for the "cosine + neighbours" comparison
             rows (default: same as link)
  ridge_pooled=R, link_pooled=G, coslink_pooled=G :
             the same three settings for the pooled memory (default: the
             per-conversation values)
  neurons=A,B,C : network sizes for the TPAM rows (default 2000,4000,8000).
             The LAST size is the main network: it gets the links, the
             TF-IDF hybrids and the reranker. Example: neurons=8000,16000,32000
  neurons_pooled=A,B,C : the same for the pooled memory (default: as neurons)
  seeds=S  : run every TPAM row with S different random key sets (seeds 1..S)
             and report mean +- standard deviation. Cosine, TF-IDF and the
             index limit have no randomness and run once.
  tune_pooled : for the pooled memory only, try ridge and link values and
             score each one AFTER the reranker (TPAM alone and the TPAM +
             TF-IDF hybrid), on the questions of conversations 1-3 only. Uses
             the largest size in neurons_pooled (default 32000) and seed 1.
             Options: ridges=3,10,30,100 links=0,0.2,0.3,0.5
  tune     : try several ridge and link values, print tables and a suggested
             command. Only the questions of conversations 1-3 are used, so
             conversations 4-10 stay untouched. No reranking.

Besides the summary JSON, every run with the pooled test writes
work_dir/locomo_perq_*.csv: one row per question, method and seed, with the
metrics and the ten turns returned. compare.py and llm_judge.py read it.

  work_dir holds chunks.json, questions.json and emb.f32 (float32 rows, any
  size, chunks first, then questions) made by prepare_locomo.py and
  embed_model.py.
"""
import csv, json, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpam_memory import TPAMMemory, ShardedTPAM, kwta_phasor

KS = (1, 5, 10)
RERANK_DEPTH = 30                      # candidates handed to the reranker
TUNING_CONVS = 3                       # conversations 1-3 are used for tuning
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


def session_groups(chunk_list):
    """One label per chunk: turns are neighbours only inside the same session."""
    return np.array([c["conv"] * 1000 + int(re.match(r"D(\d+):", c["dia_id"]).group(1))
                     for c in chunk_list])


def cosine_neighbour_ranker(X, groups, strength, top=10):
    """Cosine search given the same neighbour trick as the linked TPAM: the
    best direct match stays first; every other turn is ranked by its own
    score plus `strength` times the scores of the turns just before and after."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    same = np.asarray(groups)[:-1] == np.asarray(groups)[1:]

    def rank(q):
        s = Xn @ q
        b = s.copy()
        b[1:] += strength * np.where(same, s[:-1], 0)
        b[:-1] += strength * np.where(same, s[1:], 0)
        w = int(np.argmax(s))
        return [w] + [int(m) for m in np.argsort(-b)[:top + 1] if m != w][:top - 1]
    return rank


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


def tpam_ranker(X, mode="full", top=10, link=0.0, groups=None, **kw):
    mem = TPAMMemory(X.shape[1], **kw)
    mem.add(X)
    if link:
        mem.link_sequence(link, groups=groups)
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
        self.n_scored = 0                               # pairs scored in this run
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
            self.n_scored += len(part)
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

    def __init__(self, prims, q_emb, q_text, known=None):
        super().__init__(known or {})
        self._prims, self._q = prims, (q_emb, q_text)

    def __missing__(self, key):
        fn, takes = self._prims[key]
        self[key] = [int(i) for i in fn(self._q[1] if takes == "text" else self._q[0])]
        return self[key]


def evaluate(make_methods, chunks, qs, X, Q, groups, reranker=None, seeds=(1,)):
    """Run every method on every question. Returns one record per
    (question, method, seed) with the metrics and the ten turns returned.

    groups: list of (chunk index array, question index array).
    make_methods(X_group, texts, session_labels, seed, cache, with_fixed)
        -> (prims, methods)
      prims   : name -> (callable, "emb" | "text")       basic retrievers
      methods : name -> (callable(Lazy) -> ranked local indices,
                         rerank: bool, random: bool)
    Methods flagged for reranking must return at least RERANK_DEPTH
    candidates; their first 10 are the un-reranked result. Methods that do not
    depend on the random keys (random=False) run once and get seed 0.
    """
    records = []

    def record(name, seed, i, ranked, ci, gold):
        records.append({"method": name, "seed": seed, "q": int(i), "conv": int(qs[i]["conv"]),
                        "category": int(qs[i]["category"]), **score(ranked[:10], gold),
                        "top10": [int(ci[c]) for c in ranked[:10]]})

    for g, (ci, qi) in enumerate(groups):
        id2local = {(chunks[c]["conv"], chunks[c]["dia_id"]): j for j, c in enumerate(ci)}
        golds = {int(i): {id2local[(qs[i]["conv"], d)] for d in qs[i]["evidence"]
                          if (qs[i]["conv"], d) in id2local} for i in qi}
        texts = [chunks[c]["text"] for c in ci]
        labels = session_groups([chunks[c] for c in ci])
        cache, fixed, fixed_names = {}, {}, set()      # shared across this group's seeds
        pending = []                                   # (name, seed, question, candidates)
        for si, seed in enumerate(seeds):
            prims, methods = make_methods(X[ci], texts, labels, seed, cache, si == 0)
            if si == 0:
                fixed_prims = {k: v for k, v in prims.items() if not k.startswith("tpam:")}
                fixed_names = set(fixed_prims)
            prims = {**fixed_prims, **prims}
            for i in qi:
                i = int(i)
                if not golds[i]:
                    continue
                P = Lazy(prims, Q[i], qs[i]["question"], fixed.get(i))
                for name, (fn, do_rerank, is_random) in methods.items():
                    if si > 0 and not is_random:
                        continue
                    ranked = fn(P)
                    s = seed if is_random else 0
                    record(name, s, i, ranked, ci, golds[i])
                    if do_rerank and reranker is not None:
                        pending.append((name, s, i, ranked[:RERANK_DEPTH]))
                if si == 0:
                    fixed[i] = {k: v for k, v in P.items() if k in fixed_names}
        if pending:
            reranker.ensure([(q, int(ci[c])) for _, _, q, cand in pending for c in cand])
            for name, s, q, cand in pending:
                order = reranker.rerank(q, [int(ci[c]) for c in cand])
                record(name + " + rerank", s, q, [cand[j] for j in order], ci, golds[q])
        print(f"  group {g + 1}/{len(groups)} done ({len(ci)} turns)", flush=True)
    return records


METRICS = ("hit@1", "recall@5", "recall@10")


def aggregate(records):
    """method -> {metric: (mean, std across seeds)}, plus per-category recall@10.
    Each seed is averaged over questions first; mean and std are across seeds."""
    by = {}
    for r in records:
        by.setdefault(r["method"], {}).setdefault(r["seed"], []).append(r)
    out = {}
    for name, per_seed in by.items():
        row = {"n": len(next(iter(per_seed.values()))), "seeds": len(per_seed)}
        for m in METRICS:
            vals = [float(np.mean([r[m] for r in rs])) for rs in per_seed.values()]
            row[m] = float(np.mean(vals))
            row[m + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        row["by_category"] = [
            float(np.mean([np.mean([r["recall@10"] for r in rs if r["category"] == k] or [np.nan])
                           for rs in per_seed.values()])) for k in (1, 2, 3, 4)]
        out[name] = row
    return out


def ordered(names):
    return [n for n in names if not n.endswith("+ rerank")] + \
           [n for n in names if n.endswith("+ rerank")]


def report(title, records):
    rows = aggregate(records)
    many = any(r["seeds"] > 1 for r in rows.values())
    print(f"\n{title}")
    if many:
        print(f"{'method':44s} {'hit@1':<13s} {'recall@5':<13s} {'recall@10':<13s}   "
              f"recall@10 by question type 1/2/3/4     (+- = std over seeds)")
    else:
        print(f"{'method':44s} {'hit@1':>7s} {'recall@5':>9s} {'recall@10':>10s}   recall@10 by question type 1/2/3/4")
    for name in ordered(rows):
        m = rows[name]
        cats = " / ".join(f"{x:.2f}" for x in m["by_category"])
        if many:
            cell = lambda k: f"{m[k]:6.3f}" + (f"+-{m[k + '_std']:.3f}" if m["seeds"] > 1 else " " * 7)
            print(f"{name:44s} {cell('hit@1')} {cell('recall@5')} {cell('recall@10')}   {cats}")
        else:
            print(f"{name:44s} {m['hit@1']:7.3f} {m['recall@5']:9.3f} {m['recall@10']:10.3f}   {cats}")

    # the same results split into the tuning conversations and the held-out ones
    tuned = aggregate([r for r in records if r["conv"] < TUNING_CONVS])
    held = aggregate([r for r in records if r["conv"] >= TUNING_CONVS])
    if tuned and held:
        print(f"\n  split by conversation: 1-{TUNING_CONVS} were used to choose ridge and link; "
              f"{TUNING_CONVS + 1}-10 are held out")
        print(f"  {'method':44s} {'conv 1-' + str(TUNING_CONVS) + ': hit@1  r@5   r@10':>28s}"
              f" {'held out: hit@1  r@5   r@10':>30s}")
        for name in ordered(rows):
            a, b = tuned[name], held[name]
            print(f"  {name:44s} {a['hit@1']:14.3f} {a['recall@5']:6.3f} {a['recall@10']:6.3f}"
                  f" {b['hit@1']:16.3f} {b['recall@5']:6.3f} {b['recall@10']:6.3f}")
        for name in rows:
            rows[name]["tuning_convs"] = {k: tuned[name][k] for k in METRICS}
            rows[name]["heldout_convs"] = {k: held[name][k] for k in METRICS}
    return rows


def save_per_question(path, per_setting):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["setting", "method", "seed", "q", "conv", "category", *METRICS, "top10"])
        for setting, records in per_setting.items():
            for r in records:
                w.writerow([setting, r["method"], r["seed"], r["q"], r["conv"], r["category"],
                            *(f"{r[m]:.6g}" for m in METRICS), " ".join(map(str, r["top10"]))])


def method_builder(ridge, link, coslink, new_only, sizes=(2000, 4000, 8000)):
    """The list of methods for one setting (per-conversation or pooled).
    sizes: TPAM network sizes; the last one is the main network."""
    sizes = tuple(int(n) for n in sizes)
    main_n = sizes[-1]

    def make_methods(Xg, texts, groups, seed, cache, with_fixed):
        dense = dict(k_active=20, seed=seed, attractor="dense", ridge=ridge, cache=cache)
        prims = {}
        if with_fixed:                                 # no randomness: built once
            prims["cos"] = (cosine_ranker(Xg, top=50), "emb")
            prims["tfidf"] = (tfidf_ranker(texts, top=50), "text")
            prims["limit"] = (ridge_limit_ranker(Xg, ridge), "emb")
            if coslink:
                prims["cos_nb"] = (cosine_neighbour_ranker(Xg, groups, coslink, top=50), "emb")
        for N in sizes:
            prims[f"tpam:{N}"] = (tpam_ranker(Xg, "fast", top=50, n_neurons=N, **dense), "emb")
        if link:
            prims["tpam:link"] = (tpam_ranker(Xg, "fast", top=50, n_neurons=main_n, link=link,
                                              groups=groups, **dense), "emb")

        # name -> (function, rerank its top 30?, depends on the random keys?)
        methods = {
            "cosine search (same embeddings)": (lambda P: P["cos"], True, False),
            "TF-IDF word overlap": (lambda P: P["tfidf"], False, False),
            "TPAM limit (unlimited neurons)": (lambda P: P["limit"], False, False),
        }
        for N in sizes:
            methods[f"TPAM N={N}, dense attractor"] = (
                lambda P, k=f"tpam:{N}": P[k], N == main_n, True)
        methods["HYBRID cosine + TF-IDF"] = (
            lambda P: rrf(P["cos"], P["tfidf"], top=RERANK_DEPTH), True, False)
        if sizes[0] != main_n:
            methods[f"HYBRID TPAM N={sizes[0]} dense + TF-IDF"] = (
                lambda P: rrf(P[f"tpam:{sizes[0]}"], P["tfidf"], top=RERANK_DEPTH), False, True)
        methods[f"HYBRID TPAM N={main_n} dense + TF-IDF"] = (
            lambda P: rrf(P[f"tpam:{main_n}"], P["tfidf"], top=RERANK_DEPTH), True, True)
        if coslink:
            methods["cosine + neighbours"] = (lambda P: P["cos_nb"], True, False)
            methods["HYBRID cosine neighbours + TF-IDF"] = (
                lambda P: rrf(P["cos_nb"], P["tfidf"], top=RERANK_DEPTH), True, False)
        if link:
            methods[f"TPAM N={main_n} dense + links"] = (lambda P: P["tpam:link"], True, True)
            methods[f"HYBRID TPAM N={main_n} links + TF-IDF"] = (
                lambda P: rrf(P["tpam:link"], P["tfidf"], top=RERANK_DEPTH), True, True)
        if not new_only:                                   # older variants
            lin = dict(k_active=20, seed=seed)
            for N in (500, 2000, 4000):
                prims[f"tpam:old{N}"] = (tpam_ranker(Xg, n_neurons=N, **lin), "emb")
                methods[f"TPAM N={N}"] = (lambda P, k=f"tpam:old{N}": P[k], False, True)
            for N in (2000, 4000):
                prims[f"tpam:fast{N}"] = (tpam_ranker(Xg, "fast", n_neurons=N, **lin), "emb")
                methods[f"TPAM N={N}, fast top-k readout"] = (
                    lambda P, k=f"tpam:fast{N}": P[k], False, True)
            if with_fixed:
                prims["centred"] = (centred_cosine_ranker(Xg), "emb")
            prims["tpam:index_only"] = (tpam_ranker(Xg, "index_only", n_neurons=2000, **lin), "emb")
            prims["tpam:hebbian"] = (tpam_ranker(Xg, n_neurons=2000, index="hebbian", **lin), "emb")
            methods["cosine search, mean-centred"] = (lambda P: P["centred"], False, False)
            methods["TPAM N=2000, no attractor clean-up"] = (lambda P: P["tpam:index_only"], False, True)
            methods["TPAM N=2000, Hebbian index"] = (lambda P: P["tpam:hebbian"], False, True)
            if len(Xg) > 1000:      # only the pooled memory is big enough to split
                n_sh = int(np.ceil(len(Xg) / 600))
                for N in (2000, 4000):
                    prims[f"tpam:shard{N}"] = (sharded_ranker(Xg, 600, n_neurons=N, **lin), "emb")
                    methods[f"Sharded TPAM {n_sh} x N={N}, fast readout"] = (
                        lambda P, k=f"tpam:shard{N}": P[k], False, True)
        return prims, methods

    return make_methods


def main(work, quick=False, new_only=False, rerank=False,
         reranker_name=DEFAULT_RERANKER, fake_rerank=False,
         ridge=0.3, link=0.0, coslink=None,
         ridge_pooled=None, link_pooled=None, coslink_pooled=None, seeds=1,
         neurons=(2000, 4000, 8000), neurons_pooled=None, pooled_only=False):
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

    coslink = link if coslink is None else coslink
    ridge_pooled = ridge if ridge_pooled is None else ridge_pooled
    link_pooled = link if link_pooled is None else link_pooled
    coslink_pooled = coslink if coslink_pooled is None else coslink_pooled
    neurons_pooled = neurons if neurons_pooled is None else neurons_pooled
    seed_list = tuple(range(1, seeds + 1))
    print(f"settings: index ridge = {ridge}, TPAM link strength = {link}, "
          f"cosine neighbour strength = {coslink}")
    if (ridge_pooled, link_pooled, coslink_pooled) != (ridge, link, coslink):
        print(f"pooled memory: index ridge = {ridge_pooled}, TPAM link strength = {link_pooled}, "
              f"cosine neighbour strength = {coslink_pooled}")
    if seeds > 1:
        print(f"TPAM rows use {seeds} random key sets (seeds 1-{seeds})")
    if tuple(neurons) != (2000, 4000, 8000) or tuple(neurons_pooled) != tuple(neurons):
        print(f"network sizes: {', '.join(map(str, neurons))} per conversation; "
              f"{', '.join(map(str, neurons_pooled))} pooled (main network = last size)")

    results, per_question = {}, {}
    t0 = time.time()
    per_conv = [(np.flatnonzero(conv_of_chunk == c), np.flatnonzero(conv_of_q == c)) for c in convs]
    if not pooled_only:
        per_question["per_conversation"] = evaluate(
            method_builder(ridge, link, coslink, new_only, neurons), chunks, qs, X, Q, per_conv,
            reranker, seed_list)
        results["per_conversation"] = report(
            f"PER CONVERSATION ({len(convs)} memories, {min(len(c) for c, _ in per_conv)}-"
            f"{max(len(c) for c, _ in per_conv)} turns each)", per_question["per_conversation"])
        print(f"[{time.time() - t0:.0f}s]")
    if not quick:
        pooled = [(np.arange(len(chunks)), np.arange(len(qs)))]
        per_question["pooled"] = evaluate(
            method_builder(ridge_pooled, link_pooled, coslink_pooled, new_only, neurons_pooled),
            chunks, qs, X, Q, pooled, reranker, seed_list)
        results["pooled"] = report(f"POOLED (one memory, {len(chunks)} turns)",
                                   per_question["pooled"])
        print(f"[{time.time() - t0:.0f}s]")
        tag = ("_new" if new_only else "") + ("_rerank" if reranker else "") + f"_{X.shape[1]}d"
        if ridge != 0.3 or link:
            tag += f"_ridge{ridge:g}_link{link:g}"
        if (ridge_pooled, link_pooled) != (ridge, link):
            tag += f"_pooled-ridge{ridge_pooled:g}-link{link_pooled:g}"
        if seeds > 1:
            tag += f"_seeds{seeds}"
        if pooled_only:
            tag += "_pooled-only"
        if tuple(neurons) != (2000, 4000, 8000) or tuple(neurons_pooled) != tuple(neurons):
            tag += f"_N{max(neurons)}-{max(neurons_pooled)}"
        results["settings"] = {"embedding_dim": int(X.shape[1]), "ridge": ridge, "link": link,
                               "coslink": coslink, "ridge_pooled": ridge_pooled,
                               "link_pooled": link_pooled, "coslink_pooled": coslink_pooled,
                               "seeds": seeds, "neurons": list(neurons),
                               "neurons_pooled": list(neurons_pooled),
                               "reranker": reranker.model_name if reranker else None}
        json.dump(results, open(f"{work}/locomo_results{tag}.json", "w"), indent=1)
        save_per_question(f"{work}/locomo_perq{tag}.csv", per_question)
        print(f"saved {work}/locomo_results{tag}.json")
        print(f"saved {work}/locomo_perq{tag}.csv  (per-question results for compare.py)")
    if reranker is not None:
        print(f"reranker pairs scored in this run: {reranker.n_scored:,}")


def tune(work, n_convs=TUNING_CONVS):
    """Try ridge and link values using only the questions of the first
    conversations, so the remaining conversations stay untouched by the
    choice of settings. Two parts: one memory per conversation, then the
    pooled memory (all turns stored, tuning questions only)."""
    chunks, qs, X, Q = load(work)
    conv_of_chunk = np.array([c["conv"] for c in chunks])
    conv_of_q = np.array([q["conv"] for q in qs])
    convs = sorted(set(conv_of_chunk))[:n_convs]
    n_q = int(np.isin(conv_of_q, convs).sum())
    print(f"tuning with the questions of conversations 1-{n_convs} only ({n_q} questions); "
          f"TPAM uses 8,000 neurons, seed 1")
    head = (f"{'method':24s} {'ridge':>6s} {'link':>5s} {'hit@1':>7s} {'recall@5':>9s} "
            f"{'recall@10':>10s} {'recall@30':>10s}")

    def run_setting(groups, ridges, links, cos_links):
        """groups: (chunk indices, question indices). Returns the best settings."""
        gold_local = []
        for ci, qi in groups:
            local = {(chunks[x]["conv"], chunks[x]["dia_id"]): j for j, x in enumerate(ci)}
            gold_local.append({int(i): {local[(qs[i]["conv"], d)] for d in qs[i]["evidence"]
                                        if (qs[i]["conv"], d) in local} for i in qi})
        labels = [session_groups([chunks[x] for x in ci]) for ci, _ in groups]

        def measure(rankers):
            rows = []
            for rank, golds in zip(rankers, gold_local):
                for i, gold in golds.items():
                    if gold:
                        r = [int(m) for m in rank(Q[i])]
                        rows.append((*score(r, gold).values(), len(gold & set(r[:30])) / len(gold)))
            return np.mean(rows, axis=0)

        def show(name, ridge, g, m):
            print(f"{name:24s} {ridge:>6s} {g:5.1f} {m[0]:7.3f} {m[1]:9.3f} {m[2]:10.3f} {m[3]:10.3f}",
                  flush=True)

        print(head)
        best_cos, best_tpam = (0.0, -1.0), (0.3, 0.0, -1.0)
        for g in cos_links:
            m = measure([cosine_neighbour_ranker(X[ci], lab, g, top=30)
                         for (ci, _), lab in zip(groups, labels)])
            show("cosine" + (" + neighbours" if g else ""), "-", g, m)
            if m[3] > best_cos[1]:
                best_cos = (g, m[3])
        for ridge in ridges:
            mems = []
            for ci, _ in groups:                       # index built once per ridge
                mem = TPAMMemory(X.shape[1], n_neurons=8000, k_active=20, seed=1,
                                 attractor="dense", ridge=ridge)
                mem.add(X[ci])
                mems.append(mem)
            for g in links:
                for mem, lab in zip(mems, labels):
                    mem.clear_links()
                    if g:
                        mem.link_sequence(g, groups=lab)
                m = measure([lambda q, mem=mem: [h[0] for h in mem.rank(q, top_k=30)]
                             for mem in mems])
                show("TPAM" + (" + links" if g else ""), f"{ridge:.1f}", g, m)
                if m[3] > best_tpam[2]:
                    best_tpam = (ridge, g, m[3])
        return best_tpam[0], best_tpam[1], best_cos[0]

    print("\nONE MEMORY PER CONVERSATION")
    per_conv = [(np.flatnonzero(conv_of_chunk == c), np.flatnonzero(conv_of_q == c)) for c in convs]
    r1, g1, c1 = run_setting(per_conv, (0.3, 1.0, 3.0, 10.0), (0.0, 0.3, 0.5, 0.8),
                             (0.0, 0.2, 0.3, 0.5))
    print(f"\nPOOLED MEMORY (all {len(chunks)} turns stored; only the {n_q} tuning questions asked)")
    pooled = [(np.arange(len(chunks)), np.flatnonzero(np.isin(conv_of_q, convs)))]
    r2, g2, c2 = run_setting(pooled, (1.0, 3.0, 10.0, 30.0, 100.0), (0.0, 0.3, 0.5),
                             (0.0, 0.2, 0.3))
    print("\nbest recall@30 (the list the reranker works from):")
    print(f"  per conversation: TPAM ridge={r1:g} link={g1:g}; cosine neighbours={c1:g}")
    print(f"  pooled          : TPAM ridge={r2:g} link={g2:g}; cosine neighbours={c2:g}")
    print(f"suggested full run:\n  python locomo_benchmark.py {work} new rerank "
          f"ridge={r1:g} link={g1:g} coslink={c1:g} "
          f"ridge_pooled={r2:g} link_pooled={g2:g} coslink_pooled={c2:g}")


def tune_pooled(work, n_neurons=32000, ridges=(3, 10, 30, 100), links=(0, 0.2, 0.3, 0.5),
                reranker_name=DEFAULT_RERANKER, fake=False, n_convs=TUNING_CONVS):
    """Ridge x link sweep for the pooled memory, judged after reranking.
    All 5,882 turns are stored; only the questions of conversations 1-3 are
    asked, so conversations 4-10 stay untouched by the choice."""
    chunks, qs, X, Q = load(work)
    conv_of_q = np.array([q["conv"] for q in qs])
    qi = [int(i) for i in np.flatnonzero(conv_of_q < n_convs)]
    key = {(c["conv"], c["dia_id"]): j for j, c in enumerate(chunks)}
    gold = {i: {key[(qs[i]["conv"], d)] for d in qs[i]["evidence"] if (qs[i]["conv"], d) in key}
            for i in qi}
    qi = [i for i in qi if gold[i]]
    labels = session_groups(chunks)
    reranker = (Reranker(work, chunks, qs, "fake-word-overlap", word_overlap_scorer) if fake
                else Reranker(work, chunks, qs, reranker_name))
    print(f"pooled tuning: {len(chunks)} turns stored, {len(qi)} questions from conversations "
          f"1-{n_convs}; TPAM {n_neurons:,} neurons, seed 1; scored after reranking the top "
          f"{RERANK_DEPTH}")

    tf = tfidf_ranker([c["text"] for c in chunks], top=50)
    cos = cosine_ranker(X, top=50)
    tf_lists = {i: [int(m) for m in tf(qs[i]["question"])] for i in qi}
    cos_lists = {i: [int(m) for m in cos(Q[i])] for i in qi}

    configs = {}                     # name -> {question: candidates}
    configs[("cosine", "-", "-")] = {i: cos_lists[i][:RERANK_DEPTH] for i in qi}
    configs[("cosine + TF-IDF", "-", "-")] = {i: rrf(cos_lists[i], tf_lists[i], top=RERANK_DEPTH)
                                              for i in qi}
    cache = {}
    for ridge in ridges:
        t0 = time.time()
        mem = TPAMMemory(X.shape[1], n_neurons=n_neurons, k_active=20, seed=1,
                         attractor="dense", ridge=ridge, cache=cache)
        mem.add(X)
        for g in links:
            mem.clear_links()
            if g:
                mem.link_sequence(g, groups=labels)
            lists = {i: [h[0] for h in mem.rank(Q[i], top_k=50)] for i in qi}
            configs[("TPAM", ridge, g)] = {i: lists[i][:RERANK_DEPTH] for i in qi}
            configs[("TPAM + TF-IDF", ridge, g)] = {i: rrf(lists[i], tf_lists[i], top=RERANK_DEPTH)
                                                    for i in qi}
        print(f"  ridge {ridge:g}: {len(links)} link settings done [{time.time() - t0:.0f}s]",
              flush=True)

    reranker.ensure([(i, c) for cands in configs.values() for i, cs in cands.items() for c in cs])

    def metrics(cands, rerank):
        rows = []
        for i, cs in cands.items():
            order = [cs[j] for j in reranker.rerank(i, cs)] if rerank else cs
            rows.append((*score(order[:10], gold[i]).values(),
                         len(gold[i] & set(cs)) / len(gold[i])))
        return np.mean(rows, axis=0)

    print(f"\n{'method':16s} {'ridge':>6s} {'link':>5s}   {'recall@30':>9s}   "
          f"{'after rerank: hit@1':>20s} {'recall@5':>9s} {'recall@10':>10s}")
    best = {}
    for (name, ridge, g), cands in configs.items():
        m = metrics(cands, rerank=True)
        r = "-" if ridge == "-" else f"{ridge:g}"
        l = "-" if g == "-" else f"{g:g}"
        print(f"{name:16s} {r:>6s} {l:>5s}   {m[3]:9.3f}   {m[0]:20.3f} {m[1]:9.3f} {m[2]:10.3f}",
              flush=True)
        if name == "TPAM + TF-IDF" and m[2] > best.get("r10", -1):
            best = {"r10": m[2], "ridge": ridge, "link": g}
    print(f"\nbest TPAM + TF-IDF after reranking (recall@10): ridge={best['ridge']:g} "
          f"link={best['link']:g}")
    print(f"suggested full run:\n  python locomo_benchmark.py {work} new rerank pooled "
          f"ridge_pooled={best['ridge']:g} link_pooled={best['link']:g} coslink_pooled=0 "
          f"neurons_pooled=8000,{n_neurons} seeds=3")


if __name__ == "__main__":
    flags = [a for a in sys.argv[2:] if "=" not in a]
    opts = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    num = lambda k: float(opts[k]) if k in opts else None
    sizes = lambda k: tuple(int(x) for x in opts[k].split(",")) if k in opts else None
    floats = lambda k, d: tuple(float(x) for x in opts[k].split(",")) if k in opts else d
    if "tune_pooled" in flags:
        tune_pooled(sys.argv[1], n_neurons=max(sizes("neurons_pooled") or (32000,)),
                    ridges=floats("ridges", (3, 10, 30, 100)),
                    links=floats("links", (0, 0.2, 0.3, 0.5)),
                    reranker_name=opts.get("reranker", DEFAULT_RERANKER),
                    fake="rerank_fake" in flags)
    elif "tune" in flags:
        tune(sys.argv[1])
    else:
        main(sys.argv[1], quick="quick" in flags, new_only="new" in flags,
             rerank="rerank" in flags, fake_rerank="rerank_fake" in flags,
             reranker_name=opts.get("reranker", DEFAULT_RERANKER),
             ridge=float(opts.get("ridge", 0.3)), link=float(opts.get("link", 0)),
             coslink=num("coslink"), ridge_pooled=num("ridge_pooled"),
             link_pooled=num("link_pooled"), coslink_pooled=num("coslink_pooled"),
             seeds=int(opts.get("seeds", 1)),
             neurons=sizes("neurons") or (2000, 4000, 8000),
             neurons_pooled=sizes("neurons_pooled"), pooled_only="pooled" in flags)
