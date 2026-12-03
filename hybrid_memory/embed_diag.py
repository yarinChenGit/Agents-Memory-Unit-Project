"""
Embedder diagnostics: how BGE-large-en-v1.5 turns our texts into vectors, and
why dense retrieval fails on LoCoMo and LIMIT. Read-only: it reads the stored
embeddings (work*/emb.f32) and only encodes a few hundred short texts itself.

Usage (cmd, project folder; times measured on the laptop CPU, encoder limited to 2 threads):
    python -m hybrid_memory.embed_diag model                 model facts, tokens, pooling check       16 s
    python -m hybrid_memory.embed_diag cos locomo            cosine distributions, failures, types     2 s
    python -m hybrid_memory.embed_diag cos limit_small       same for LIMIT-small                      2 s
    python -m hybrid_memory.embed_diag cos limit             same for full LIMIT (50,000 docs)        ~5 s
    python -m hybrid_memory.embed_diag prefix locomo         questions re-encoded WITHOUT the prefix 135 s
    python -m hybrid_memory.embed_diag prefix limit          same, scored on full LIMIT and LIMIT-small 69 s
    python -m hybrid_memory.embed_diag limitdoc [name]       one LIMIT document vs its liked items    18 s
    python -m hybrid_memory.embed_diag ideas                 cheap vector-only fixes, tuned on conv 1-3 2 s
Add  > out.txt  to keep the printout.

Dense here = cosine of the stored L2-normalised vectors, exactly as
hybrid_memory/dense.py (float64; full LIMIT uses float32 to save memory).
"""
from __future__ import annotations

import json
import re
import sys
import time

import numpy as np

from . import bench_data
from .bm25 import tokenize

PREFIX = "Represent this sentence for searching relevant passages: "
MODEL = "BAAI/bge-large-en-v1.5"


def _model(threads=2):
    """BGE-large on the CPU, limited to `threads` threads so other jobs keep running."""
    import torch
    torch.set_num_threads(threads)
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL, device="cpu")


def _unit(X, dtype=np.float64):
    X = np.asarray(X, dtype=dtype)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def _settings(ds):
    key = "per_conversation" if ds.name == "locomo" else "limit"
    return ds.settings[key]


def _scores_by_question(ds, dtype=np.float64):
    """Yield (setting, q, chunk_ids, cosines) for every REPORT question."""
    Qn = _unit(ds.Q, dtype)
    for s in _settings(ds):
        Xn = _unit(ds.X[s.chunk_ids], dtype)
        rep = [q for q in s.q_index if s.split[q] == "report"]
        S = Qn[rep] @ Xn.T
        for row, q in zip(S, rep):
            yield s, q, s.chunk_ids, row


# ---------------------------------------------------------------- words
_SPEAKER = re.compile(r"^([^:]{1,40}):\s*")


_PHOTO = re.compile(r"\s*\[shares a photo:[^\]]*\]")


def body(text):
    """Turn text without the 'Speaker: ' prefix."""
    return _SPEAKER.sub("", text, count=1)


def spoken(text):
    """What the speaker said: no 'Speaker: ' prefix, no '[shares a photo: ...]' caption."""
    return _PHOTO.sub("", body(text)).strip()


def words(text, drop=()):
    return {w for w in tokenize(text, stop=True, stem=True) if w not in drop}


# ---------------------------------------------------------------- model
def cmd_model():
    import torch
    t0 = time.time()
    m = _model()
    tok = m.tokenizer
    bert = m[0].auto_model
    n_par = sum(p.numel() for p in bert.parameters())
    cfg = bert.config
    print(f"{MODEL}: {type(bert).__name__}, {cfg.num_hidden_layers} layers, hidden {cfg.hidden_size}, "
          f"{cfg.num_attention_heads} heads, FFN {cfg.intermediate_size}, vocab {cfg.vocab_size}, "
          f"{n_par:,} parameters; max_seq_length {m.max_seq_length}; modules: "
          f"{[type(x).__name__ for x in m]}; pooling: {m[1].get_pooling_mode_str()}  (load {time.time() - t0:.0f} s)")

    loco = json.load(open("work/chunks.json", encoding="utf-8"))
    lq = json.load(open("work/questions.json", encoding="utf-8"))
    lim = json.load(open("work_limit_small/chunks.json", encoding="utf-8"))
    examples = [("LoCoMo turn (chunk 100)", loco[100]["text"]),
                ("LoCoMo question 0 + prefix", PREFIX + lq[0]["question"]),
                ("LIMIT document (Geneva Durben)", lim[0]["text"])]
    for name, text in examples:
        ids = tok(text, truncation=True, max_length=m.max_seq_length)["input_ids"]
        toks = tok.convert_ids_to_tokens(ids)
        print(f"\n{name}: {len(text)} characters -> {len(ids)} tokens (incl. [CLS] and [SEP])")
        print(" ".join(toks))

    # CLS pooling check: hidden state of [CLS] after layer 24, then L2 normalisation
    text = loco[100]["text"]
    feat = tok([text], return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        h = bert(**feat).last_hidden_state[0]
    cls, mean = h[0].numpy(), h.mean(0).numpy()
    st = m.encode([text], normalize_embeddings=True)[0]
    stored = np.fromfile("work/emb.f32", dtype=np.float32).reshape(-1, 1024)[100]
    print(f"\nchunk 100: |[CLS] hidden| = {np.linalg.norm(cls):.3f} before normalisation; "
          f"first 6 numbers after: {np.round(cls / np.linalg.norm(cls), 4)[:6].tolist()}")
    print(f"cos(CLS/|CLS|, model.encode) = {_unit(cls) @ _unit(st):.6f};  "
          f"cos(mean-pool, model.encode) = {_unit(mean) @ _unit(st):.4f};  "
          f"max |encode - stored emb.f32 row| = {np.abs(st - stored).max():.2e}")

    # token lengths over both corpora: what the 512 limit cuts
    for name, texts in (("LoCoMo turns", [c["text"] for c in loco]),
                        ("LoCoMo questions + prefix", [PREFIX + q["question"] for q in lq]),
                        ("LIMIT docs (full, 50,000)", [c["text"] for c in
                                                       json.load(open("work_limit/chunks.json", encoding="utf-8"))])):
        n = np.array([len(x) for x in tok(texts, add_special_tokens=True)["input_ids"]])
        print(f"{name}: tokens min {n.min()} median {int(np.median(n))} p99 {int(np.percentile(n, 99))} "
              f"max {n.max()}; over 512: {(n > 512).sum()}")


# ---------------------------------------------------------------- cos
def _classify(ds, s, q, best_gold, wrong1, speakers):
    """Heuristic failure type for one LoCoMo question (first match wins) plus extra labels."""
    qs, ch = ds.qs[q], ds.chunks
    qw = words(qs["question"], speakers)
    g_text, w_text = ch[best_gold]["text"], ch[wrong1]["text"]
    gw, ww = words(body(g_text), speakers), words(body(w_text), speakers)
    g_len = len(spoken(g_text).split())             # spoken words only, photo caption not counted
    ov_g, ov_w = len(qw & gw), len(qw & ww)
    sess = re.match(r"D(\d+):(\d+)", ch[best_gold]["dia_id"])
    nb = []
    for d in (-1, 1):
        j = best_gold + d
        if 0 <= j < len(ch) and ch[j]["conv"] == ch[best_gold]["conv"] and \
                ch[j]["dia_id"].split(":")[0] == f"D{sess.group(1)}":
            nb.append(j)
    ov_nb = max((len(qw & words(body(ch[j]["text"]), speakers)) for j in nb), default=0)
    if qs["category"] == 2 or qs["question"].lower().startswith("when"):
        t = "date: answer needs the session date (not in any turn's text)"
    elif g_len <= 8:
        t = "short reply (<= 8 spoken words)"
    elif ov_g == 0 and ov_nb > 0:
        t = "context in the neighbouring turn (it has the question's words, the gold turn none)"
    elif ov_g == 0:
        t = "different words (no shared content word)"
    elif g_len >= 30:
        t = "detail inside a long turn (>= 30 spoken words)"
    elif ov_w > ov_g:
        t = "decoy: the wrong #1 shares more question words"
    else:
        t = "other: shares words, still ranked lower"
    m = re.findall(r"\b(" + "|".join(map(re.escape, speakers)) + r")\b", qs["question"]) if speakers else []
    g_speaker = _SPEAKER.match(g_text).group(1) if _SPEAKER.match(g_text) else ""
    labels = {"multi-evidence (>= 2 gold turns)": len(s.gold[q]) >= 2,
              "gold has a photo caption": "[shares a photo:" in g_text,
              "gold's shared words are only in its photo caption":
                  ov_g > 0 and not (qw & words(spoken(g_text), speakers)),
              "gold said by the OTHER person than the one asked about": bool(m) and g_speaker not in m,
              "gold shares no content word": ov_g == 0}
    return t, labels, dict(ov_gold=ov_g, ov_wrong=ov_w, gold_words=g_len)


def cmd_cos(name, n_examples=None):
    ds = bench_data.load(name)
    loco = name == "locomo"
    n_examples = n_examples or (10 if loco else 5)
    dtype = np.float32 if name == "limit" else np.float64
    rows, fails = [], []
    rng = np.random.default_rng(0)
    rand_cos, cat = [], {}
    for s, q, cids, sc in _scores_by_question(ds, dtype):
        gold = s.gold[q]
        is_g = np.isin(cids, list(gold))
        order = np.argsort(-sc, kind="stable")
        top1 = int(cids[order[0]])
        wrong = order[~is_g[order]]
        g_sc = sc[is_g]
        rank_best = int(np.where(is_g[order])[0][0]) + 1
        rows.append(dict(q=q, gold_best=float(g_sc.max()), gold_mean=float(g_sc.mean()),
                         top1=float(sc[order[0]]), wrong1=float(sc[wrong[0]]),
                         all_mean=float(sc.mean()), rank_best=rank_best,
                         below=float(g_sc.max() < sc[wrong[0]]),
                         frac_gold_below=float((g_sc < sc[wrong[0]]).mean()),
                         hit1=float(top1 in gold),
                         recall=float(np.isin(cids[order[:2 if not loco else 10]], list(gold)).sum() / len(gold))))
        rand_cos.extend(rng.choice(sc[~is_g], 5, replace=False).tolist())
        if (loco and top1 not in gold) or (not loco and rows[-1]["recall"] < 1):
            fails.append((s, q, cids, sc, int(cids[np.argmax(np.where(is_g, sc, -9))]), int(cids[wrong[0]])))
        if loco:
            cat.setdefault(ds.qs[q]["category"], []).append(rows[-1]["hit1"])

    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    print(f"{name}: {len(rows)} report questions ({'per conversation' if loco else 'all docs'}), "
          f"{len(fails)} dense failures ({'hit@1 = 0' if loco else 'recall@2 < 1'})")
    print(f"dense hit@1 {a['hit1'].mean():.3f}; recall@{10 if loco else 2} {a['recall'].mean():.3f}")
    for k, lab in (("gold_best", "cos(question, best right answer)"), ("gold_mean", "cos(question, right answers, mean)"),
                   ("top1", "cos(question, dense #1)"), ("wrong1", "cos(question, best WRONG chunk)"),
                   ("all_mean", "cos(question, average chunk in the memory)")):
        print(f"  {lab:46s} mean {a[k].mean():.3f}  median {np.median(a[k]):.3f}  "
              f"p10 {np.percentile(a[k], 10):.3f}  p90 {np.percentile(a[k], 90):.3f}")
    rc = np.array(rand_cos)
    print(f"  {'cos(question, random non-gold chunk)':46s} mean {rc.mean():.3f}  median {np.median(rc):.3f}  "
          f"p10 {np.percentile(rc, 10):.3f}  p90 {np.percentile(rc, 90):.3f}")
    d = a["gold_best"] - a["wrong1"]
    print(f"  best right answer below the best wrong one: {a['below'].mean():.3f} of questions "
          f"({int(a['below'].sum())}/{len(rows)}); of all gold chunks, {np.mean(a['frac_gold_below']):.3f} "
          f"(question-averaged) are below it")
    print(f"  margin gold_best - wrong1: mean {d.mean():+.3f} median {np.median(d):+.3f}; "
          f"rank of the best right answer: median {int(np.median(a['rank_best']))}, "
          f"mean {a['rank_best'].mean():.1f}, > 10 for {(a['rank_best'] > 10).mean():.3f}")
    if loco:
        names = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
        print("  dense hit@1 by category: " + ", ".join(
            f"{c} {names.get(c, '?')} {np.mean(v):.3f} (n={len(v)})" for c, v in sorted(cat.items())))

    # examples, chosen at random (seed 0) among the failures
    pick = sorted(np.random.default_rng(0).choice(len(fails), min(n_examples, len(fails)), replace=False))
    speakers_of = {}
    for c in ds.chunks:
        m = _SPEAKER.match(c["text"])
        if m:
            speakers_of.setdefault(c["conv"], set()).add(m.group(1))
    print(f"\n{len(pick)} failures (random, seed 0):")
    for i in pick:
        s, q, cids, sc, g, w = fails[i]
        pos = {int(c): j for j, c in enumerate(cids)}
        rank_g = int((sc > sc[pos[g]]).sum()) + 1
        print(f"\n[q {q}] {ds.qs[q]['question']}" + (f"   (category {ds.qs[q]['category']})" if loco else ""))
        print(f"  RIGHT  chunk {g} ({ds.chunks[g]['dia_id']}) cos {sc[pos[g]]:.3f}, dense rank {rank_g}: "
              f"{_short(ds.chunks[g]['text'], 400 if loco else 160)}")
        print(f"  #1     chunk {w} ({ds.chunks[w]['dia_id']}) cos {sc[pos[w]]:.3f}: "
              f"{_short(ds.chunks[w]['text'], 400 if loco else 2000)}")
        if loco:
            sp = speakers_of.get(ds.chunks[g]["conv"], set())
            t, labels, info = _classify(ds, s, q, g, w, {x.lower() for x in sp} | sp)
            print(f"  type: {t}; {info}; " + ", ".join(k for k, v in labels.items() if v))

    if loco:
        types, lab = {}, {}
        for s, q, cids, sc, g, w in fails:
            sp = speakers_of.get(ds.chunks[g]["conv"], set())
            t, labels, _ = _classify(ds, s, q, g, w, {x.lower() for x in sp} | sp)
            types[t] = types.get(t, 0) + 1
            for k, v in labels.items():
                lab[k] = lab.get(k, 0) + int(v)
        print(f"\nFailure types (first match wins, {len(fails)} failures):")
        for t, n in sorted(types.items(), key=lambda x: -x[1]):
            print(f"  {n:4d}  {n / len(fails):.3f}  {t}")
        print("Extra labels (can overlap):")
        for t, n in lab.items():
            print(f"  {n:4d}  {n / len(fails):.3f}  {t}")


def _short(t, n):
    t = t.replace("\n", " ")
    return t if len(t) <= n else t[:n] + " ..."


# ---------------------------------------------------------------- prefix
def _dense_metrics(ds, Q, dtype=np.float64):
    Qn = _unit(Q, dtype)
    out = []
    for s in _settings(ds):
        Xn = _unit(ds.X[s.chunk_ids], dtype)
        rep = [q for q in s.q_index if s.split[q] == "report"]
        S = Qn[rep] @ Xn.T
        top = np.argsort(-S, axis=1, kind="stable")[:, :max(ds.ks)]
        for row, q in zip(top, rep):
            out.append(bench_data.metrics([int(s.chunk_ids[j]) for j in row], s.gold[q], ds.ks))
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}, len(out)


def cmd_prefix(name):
    names = [name] if name != "limit" else ["limit", "limit_small"]
    ds = bench_data.load(names[0])
    rep = sorted({q for s in _settings(ds) for q in s.q_index if s.split[q] == "report"})
    m = _model()
    t0 = time.time()
    chk = m.encode([PREFIX + ds.qs[q]["question"] for q in rep[:32]], batch_size=16, normalize_embeddings=True)
    print(f"reproduction check, 32 questions WITH the prefix: max |new - stored| = "
          f"{np.abs(chk - ds.Q[rep[:32]]).max():.2e}  ({time.time() - t0:.0f} s)")
    t0 = time.time()
    E = m.encode([ds.qs[q]["question"] for q in rep], batch_size=16, normalize_embeddings=True)
    print(f"{len(rep)} questions encoded WITHOUT the prefix in {time.time() - t0:.0f} s")
    Q2 = ds.Q.copy()
    Q2[rep] = E
    print(f"cos(with prefix, without) per question: mean {np.mean(np.sum(_unit(E) * _unit(ds.Q[rep]), 1)):.3f}")
    for n in names:
        d = ds if n == names[0] else bench_data.load(n)
        dt = np.float32 if n == "limit" else np.float64
        a, k = _dense_metrics(d, d.Q, dt)
        b, _ = _dense_metrics(d, Q2, dt)
        print(f"{n} ({k} report questions) dense, WITH prefix:    " + "  ".join(f"{x} {v:.3f}" for x, v in a.items()))
        print(f"{n} ({k} report questions) dense, WITHOUT prefix: " + "  ".join(f"{x} {v:.3f}" for x, v in b.items()))


# ---------------------------------------------------------------- limitdoc
def _items(text):
    name, rest = text.split(" likes ", 1)
    rest = rest.rstrip(".")
    head, last = rest.rsplit(" and ", 1)
    return name, [x.strip() for x in head.split(", ")] + [last.strip()]


def cmd_limitdoc(person="Geneva Durben"):
    ds = bench_data.load("limit_small")
    docs = {c["dia_id"]: i for i, c in enumerate(ds.chunks)}
    i = docs[person]
    name, items = _items(ds.chunks[i]["text"])
    other = sorted({it for c in ds.chunks for it in _items(c["text"])[1]} - set(items))
    absent = list(np.random.default_rng(0).choice(other, len(items), replace=False))
    m = _model()
    t0 = time.time()
    qin = m.encode([PREFIX + f"Who likes {x}?" for x in items], batch_size=16, normalize_embeddings=True)
    qout = m.encode([PREFIX + f"Who likes {x}?" for x in absent], batch_size=16, normalize_embeddings=True)
    Xn = _unit(ds.X)
    d = Xn[i]
    cin, cout = qin @ d, qout @ d
    rank_in = [(Xn @ q > q @ d).sum() + 1 for q in qin]
    print(f"{person}: {len(items)} liked items; {len(ds.chunks)} LIMIT-small documents  ({time.time() - t0:.0f} s)")
    print(f"cos(doc, 'Who likes <item>?') for its {len(items)} items:   mean {cin.mean():.3f} "
          f"min {cin.min():.3f} max {cin.max():.3f}")
    print(f"cos(doc, 'Who likes <item>?') for {len(absent)} items it lacks: mean {cout.mean():.3f} "
          f"min {cout.min():.3f} max {cout.max():.3f}")
    thr = np.sort(cout)[-1]
    print(f"liked items scoring below the best absent item ({thr:.3f}): {(cin < thr).sum()}/{len(items)}; "
          f"AUC (liked vs absent) {np.mean(cin[:, None] > cout[None, :]):.3f}")
    print(f"rank of {person} among the {len(ds.chunks)} docs for its own items: "
          f"#1 for {sum(r == 1 for r in rank_in)}, top 2 for {sum(r <= 2 for r in rank_in)}, "
          f"median {int(np.median(rank_in))}")
    pos = np.arange(len(items))
    print(f"position in the list vs cos: Spearman {_spearman(pos, cin):+.3f} "
          f"(first 10 items mean {cin[:10].mean():.3f}, last 10 {cin[-10:].mean():.3f})")
    print("per item (list order): " + ", ".join(f"{x} {c:.3f}" for x, c in zip(items, cin)))
    print("absent items:          " + ", ".join(f"{x} {c:.3f}" for x, c in zip(absent, cout)))

    # dilution: the same person liking only the first k items
    print(f"\nDilution: '{person} likes <first k items>.' vs the questions for those k items and for the absent ones")
    ks = [k for k in (1, 2, 3, 5, 10, 20) if k < len(items)] + [len(items)]
    docs_k = [f"{person} likes {items[0]}." if k == 1 else
              f"{person} likes {', '.join(items[:k - 1])} and {items[k - 1]}." for k in ks]
    Dk = m.encode(docs_k, batch_size=16, normalize_embeddings=True)
    print(f"  stored doc vs re-encoded full doc: max diff {np.abs(Dk[-1] - ds.X[i]).max():.2e}")
    for k, v in zip(ks, Dk):
        print(f"  k={k:3d}: cos with item 1 ('{items[0]}') {qin[0] @ v:.3f}; mean over its k items "
              f"{(qin[:k] @ v).mean():.3f}; mean over absent items {(qout @ v).mean():.3f}; "
              f"gap {(qin[:k] @ v).mean() - (qout @ v).mean():+.3f}")


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------- ideas
def cmd_ideas():
    """Vector-only changes to the chunk vectors, chosen on the tuning conversations."""
    ds = bench_data.load("locomo")
    sess = np.array([c["conv"] * 1000 + int(c["dia_id"].split(":")[0][1:]) for c in ds.chunks])

    def run(split, centre, alpha):
        hits, r10 = [], []
        for s in ds.settings["per_conversation"]:
            qs = [q for q in s.q_index if s.split[q] == split]
            if not qs:
                continue
            X = ds.X[s.chunk_ids].astype(np.float64)
            Q = ds.Q[qs].astype(np.float64)
            if centre:
                mu = X.mean(0)
                X, Q = X - mu, Q - mu
            Xn = _unit(X)
            if alpha:
                g = sess[s.chunk_ids]
                same = g[:-1] == g[1:]
                Y = Xn.copy()
                Y[1:] += alpha * np.where(same[:, None], Xn[:-1], 0)
                Y[:-1] += alpha * np.where(same[:, None], Xn[1:], 0)
                Xn = _unit(Y)
            top = np.argsort(-(_unit(Q) @ Xn.T), axis=1, kind="stable")[:, :10]
            for row, q in zip(top, qs):
                m = bench_data.metrics([int(s.chunk_ids[j]) for j in row], s.gold[q], (1, 10))
                hits.append(m["hit@1"]); r10.append(m["recall@10"])
        return np.mean(hits), np.mean(r10), len(hits)

    grid = [(c, a) for c in (False, True) for a in (0.0, 0.1, 0.2, 0.3, 0.5)]
    tune = {g: run("tune", *g) for g in grid}
    best = max(grid, key=lambda g: (tune[g][1], tune[g][0]))
    print("LoCoMo per conversation, chunk vector x_t -> unit(x_t + alpha*(x_t-1 + x_t+1)) within a session,")
    print("optionally centred (corpus mean removed). Chosen on TUNING conversations by recall@10.")
    for g in grid:
        print(f"  centre={g[0]!s:5s} alpha={g[1]:.1f}: tune hit@1 {tune[g][0]:.3f} R@10 {tune[g][1]:.3f}"
              + ("   <- chosen" if g == best else ""))
    for g in [(False, 0.0), best]:
        h, r, n = run("report", *g)
        print(f"REPORT ({n} questions) centre={g[0]} alpha={g[1]}: hit@1 {h:.3f} R@10 {r:.3f}")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"model": cmd_model, "cos": cmd_cos, "prefix": cmd_prefix, "limitdoc": cmd_limitdoc,
     "ideas": cmd_ideas}[cmd](*args)
