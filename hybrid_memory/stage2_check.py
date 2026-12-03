"""Stage 2 check: BM25 vs brute force and rank_bm25, dense vs cosine_ranker,
RRF vs locomo_benchmark.rrf, BM25 speed and recall on LIMIT.

    python -m hybrid_memory.stage2_check
"""
import json, math, time
import numpy as np

import locomo_benchmark as lb
from .bm25 import BM25, tokenize
from .dense import DenseRetriever
from .embedding_store import EmbeddingStore
from .fusion import rrf


def brute_bm25(docs_tok, q_tok, k1, b):
    N = len(docs_tok)
    avgdl = sum(map(len, docs_tok)) / N
    df = {}
    for d in docs_tok:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    out = []
    for d in docs_tok:
        s = 0.0
        for t in q_tok:
            if t not in df:
                continue
            tf = d.count(t)
            idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
        out.append(s)
    return np.array(out)


def limit_recall(work, k1, b, qids=None):
    chunks = json.load(open(f"{work}/chunks.json", encoding="utf-8"))
    qs = json.load(open(f"{work}/questions.json", encoding="utf-8"))
    id_of = {c["dia_id"]: i for i, c in enumerate(chunks)}
    t0 = time.time()
    m = BM25(k1, b)
    m.add(range(len(chunks)), [c["text"] for c in chunks])
    m._build()
    t_build = time.time() - t0
    qids = range(len(qs)) if qids is None else qids
    rec = {2: [], 10: [], 100: []}
    t0 = time.time()
    for i in qids:
        gold = {id_of[e] for e in qs[i]["evidence"]}
        got = [c for c, _ in m.search(qs[i]["question"], 100)]
        for k in rec:
            rec[k].append(len(gold & set(got[:k])) / len(gold))
    t_q = (time.time() - t0) / len(qids)
    return {k: float(np.mean(v)) for k, v in rec.items()}, t_build, t_q


def main():
    # 1. BM25 == brute force on a small corpus (LoCoMo conversation 1)
    chunks, qs, X, Q = lb.load("work")
    conv = [i for i, c in enumerate(chunks) if c["conv"] == 0]
    texts = [chunks[i]["text"] for i in conv]
    qconv = [i for i, q in enumerate(qs) if q["conv"] == 0]
    worst = 0.0
    for k1, b in ((0.9, 0.4), (1.2, 0.75)):
        m = BM25(k1, b)
        m.add(conv, texts)
        dt = [tokenize(t) for t in texts]
        for i in qconv[:60]:
            a = m.scores(qs[i]["question"])
            ref = brute_bm25(dt, tokenize(qs[i]["question"]), k1, b)
            worst = max(worst, float(np.abs(a - ref).max()))
    print(f"BM25 vs brute force (60 questions x 2 settings): max |diff| = {worst:.2e}")

    # 2. same formula as rank_bm25 once its idf is replaced by ours
    from rank_bm25 import BM25Okapi
    dt = [tokenize(t) for t in texts]
    ref = BM25Okapi(dt, k1=0.9, b=0.4)
    N = len(dt)
    ref.idf = {t: math.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in
               ((t, sum(1 for d in dt if t in d)) for t in ref.idf)}
    m = BM25(0.9, 0.4)
    m.add(conv, texts)
    worst = max(float(np.abs(m.scores(qs[i]["question"]) - ref.get_scores(tokenize(qs[i]["question"]))).max())
                for i in qconv[:60])
    print(f"BM25 vs rank_bm25 (with the Lucene idf): max |diff| = {worst:.2e}")

    # 3. dense == cosine_ranker, pooled LoCoMo, all questions
    st, Qe = EmbeddingStore.from_work("work")
    d = DenseRetriever(st)
    cr = lb.cosine_ranker(X, top=50)
    same = sum([c for c, _ in d.search(Qe[i], 50)] == [int(x) for x in cr(Q[i])] for i in range(len(qs)))
    print(f"dense vs cosine_ranker (pooled LoCoMo, top 50): identical lists for {same}/{len(qs)} questions")

    # 4. RRF == locomo_benchmark.rrf
    rng = np.random.default_rng(0)
    ok = 0
    for _ in range(500):
        lists = [list(rng.choice(200, 50, replace=False)) for _ in range(3)]
        ok += [c for c, _ in rrf(lists, top=30)] == lb.rrf(*lists, top=30)
    print(f"RRF vs locomo_benchmark.rrf: identical for {ok}/500 random triples")

    # 5. BM25 on LIMIT (the paper: BM25 far above dense models)
    for work in ("work_limit_small", "work_limit"):
        for k1, b in ((0.9, 0.4), (1.2, 0.75)):
            r, tb, tq = limit_recall(work, k1, b)
            print(f"BM25 {work} k1={k1} b={b}: recall@2 {r[2]:.3f}  @10 {r[10]:.3f}  @100 {r[100]:.3f}"
                  f"   (build {tb:.1f}s, {tq * 1000:.1f} ms/query, all 1,000 queries)")


if __name__ == "__main__":
    main()
