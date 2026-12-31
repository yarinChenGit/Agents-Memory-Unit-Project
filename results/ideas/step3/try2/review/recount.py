"""Independent recount of Step 3, second try. Run from the project folder:
    PYTHONHASHSEED=1 python recount_step3.py
Reads only, writes nothing."""
import sys
sys.dont_write_bytecode = True
import difflib
import glob
import json
import math
import os
import re
import time

sys.path.insert(0, os.getcwd())
import numpy as np

from hybrid_memory.ideas.harness import World, tuned, frozen_R
from hybrid_memory.retrievers import bm25_for, dense_for, snn_for
from hybrid_memory.snn_memory import content_words

T0 = time.time()
ST, D = "per_conversation", "results/ideas/step3/try2/"
KINDS = ("everyday", "statement", "statement2", "broader", "keywords")
FOUR = KINDS[:4]
SEEDS, CONVS = (1, 2, 3), (0, 1, 2)
PREFIX = "Represent this sentence for searching relevant passages: "
bad = []


def load(f):
    with open(f, encoding="utf-8") as h:
        return json.load(h)


def same(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return a == b
    return a == b or abs(a - b) <= 1e-6


def nice(x):
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(nice(y) for y in x) + "]"
    return "%.5f" % x if isinstance(x, float) else str(x)


def show(what, mine, saved):
    ok = same(mine, saved)
    if not ok:
        bad.append(what)
    print("%-58s mine %-34s saved %-34s %s" % (what, nice(mine), nice(saved), "ok" if ok else "<<< DIFFERENT"))


def fuse(lists, weights):
    """reciprocal rank fusion, k = 60; ties keep the first appearance"""
    score = {}
    for l, x in zip(lists, weights):
        if x:
            for i, c in enumerate(l):
                score[c] = score.get(c, 0.0) + x / (60 + i + 1)
    return sorted(score, key=lambda c: -score[c])


def reserved(order, own, r):
    top = order[:20]
    new = [c for c in own if c not in top][:r]
    top = top[:20 - len(new)] + new
    return top + [c for c in order if c not in top]


w = World()
t = tuned()[ST]
R = frozen_R()
assert R == 2
W3 = [t["rrf_weights"][k] for k in ("bm25", "dense", "snn")]
qs, gold = w.qs, w.gold
conv = {q: int(c) for q, c in zip(qs, w.conv)}
C = np.array([conv[q] for q in qs])

# ------------------------------------------------------------ rewrites
raw = {}
with open(D + "out/rewrites.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if "id" in r:
            raw[r["id"]] = r
assert sorted(raw) == list(qs)
texts = load(D + "emb/texts.json")["texts"]
E = np.fromfile(D + "emb/emb.f32", np.float32).reshape(len(texts), 1024)


def plain_words(x):
    return re.findall(r"[a-z0-9]+", x.lower().replace("'", "").replace("\u2019", ""))


kept, dropped, near, at = {}, set(), set(), 0
for q in qs:
    r = raw[q]
    use = next((k for k in ("first", "second") if r.get(k) and not r.get(k + "_problem")), None)
    answer = json.loads(r[use]["text"]) if use else {}
    for k in KINDS:
        if k not in answer:
            continue
        x = answer[k].strip()
        a, b = plain_words(w.text(q)), plain_words(x)
        if set(a) == set(b) or difflib.SequenceMatcher(None, " ".join(a), " ".join(b), autojunk=False).ratio() >= .9:
            near.add((q, k))
        if at < len(texts) and texts[at] == PREFIX + x:
            kept[q, k] = (x, E[at])
            at += 1
        else:
            dropped.add((q, k))
assert at == len(texts), "the embedded texts are not the rewrites in order"
print("\n== rewrites")
show("kept rewrites by kind", [sum(k == x for _, x in kept) for k in KINDS],
     [load(D + "answer_words.json")["kept rewrites"][k] for k in KINDS])
print("dropped: %d; nearly the same by my own check: %d; in both: %d" % (len(dropped), len(near), len(dropped & near)))

# ------------------------------------------------------------ all lists
kw = {k: t[k] for k in ("n_pop", "pop_k", "group_norm", "ent_norm_power", "gains", "theta")}
base, snn, merged, memory = {}, {}, {}, {}
for s in w.ds.settings[ST]:
    cv = conv[s.q_index[0]]
    bm, de = bm25_for(w.ds, s, t["bm25_k1"], t["bm25_b"]), dense_for(w.ds, s)
    ask = [(q, "original", w.text(q), w.ds.Q[q]) for q in s.q_index]
    ask += [(q, k) + kept[q, k] for q in s.q_index for k in FOUR if (q, k) in kept]
    for q, k, x, v in ask:
        base[q, k] = ([c for c, _ in bm.search(x, 50)], [c for c, _ in de.search(v, 50)])
    for sd in SEEDS:
        m = memory[cv, sd] = snn_for(w.ds, s, seed=sd, **kw)
        for q, k, x, v in ask:
            snn[sd, q, k] = [c for c, _ in m.retrieve(x, v, top_k=50)]
            merged[sd, q, k] = fuse(base[q, k] + (snn[sd, q, k],), W3)
print("lists built [%.0fs]" % (time.time() - T0))


def recall(tops):
    """mean over the seeds, one value per question"""
    return np.array([[len(gold[q] & set(tops[s, q][:20])) / len(gold[q]) for q in qs] for s in SEEDS]).mean(0)


KEYS = [(s, q) for s in SEEDS for q in qs]
S0 = recall({(s, q): merged[s, q, "original"] for s, q in KEYS})
result = load(D + "learn_result.json")["main"]
print("\n== today")
show("recall@20 of today's system", float(S0.mean()), result["IDEA"]["recall@20"]["S0"])

# ------------------------------------------------------------ ceiling
print("\n== ceiling")
saved = load(D + "ceiling.json")
users = {}
for q in qs:
    for c in gold[q]:
        users.setdefault(c, set()).add(q)
missing, one, two = [], [], []
for s in SEEDS:
    miss = [(q, c) for q in qs for c in gold[q] if c not in merged[s, q, "original"][:20]]
    hit = [(q, c) for q, c in miss if any((s, q, k) in merged and c in merged[s, q, k][:20] for k in FOUR)]
    missing.append(miss)
    one.append(hit)
    two.append([(q, c) for q, c in hit if users[c] - {q}])
for name, x in (("missing", missing), ("1 brought in by a rewrite", one), ("2 of (1), also a right chunk of another question", two)):
    show(name + ": chunks", [len(y) for y in x], saved[name]["chunks per seed"])
    show("   gain", float(np.mean([sum(1 / len(gold[q]) for q, _ in y) / len(qs) for y in x])), saved[name]["gain"])


# ------------------------------------------------------------ statistics
def leave_one_out(options):
    """{conversation: best option on the other two}; ties: the first one"""
    out = {}
    for c in CONVS:
        best = None
        for name, r in options:
            v = round(float(r[C != c].mean()), 12)
            if best is None or v > best[0]:
                best = (v, name)
        out[c] = best[1]
    return out


def test(new, old):
    d = new - old
    n = len(d)
    boot = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=10000) @ d / n
    lo, hi = np.quantile(boot, [.025, .975])
    flip = np.abs(np.random.default_rng(1).choice((-1.0, 1.0), size=(10000, n)) @ d)
    p = (int((flip >= abs(d.sum()) - 1e-9).sum()) + 1) / 10001
    return float(d.mean()), [float(lo), float(hi)], p


# ------------------------------------------------------------ REWRITE-AT-QUERY
print("\n== REWRITE-AT-QUERY")
saved = load(D + "rewrite_at_query.json")["REWRITE-AT-QUERY"]
x1, r2 = {}, {}
for s, q in KEYS:
    l = [merged[s, q, k][:50] for k in FOUR if (s, q, k) in merged]
    new = fuse(l, [1.0] * len(l))[:50]
    x1[s, q] = fuse(base[q, "original"] + (snn[s, q, "original"], new), W3 + [1.0])
    r2[s, q] = reserved(merged[s, q, "original"], new, R)
opts = [("x1", recall(x1)), ("R2", recall(r2))]
for name, r in opts:
    show("recall@20, " + name, float(r.mean()), saved["recall@20_all_settings"][name])
pick = leave_one_out(opts)
show("chosen options", [pick[c] for c in CONVS], [saved["chosen"][str(c)] for c in CONVS])
g, ci, p = test(np.array([dict(opts)[pick[c]][i] for i, c in enumerate(C)]), S0)
show("gain", g, saved["vs_S0"]["gain"])
show("interval", ci, saved["vs_S0"]["ci"])
show("p", p, saved["vs_S0"]["p"])

# ------------------------------------------------------------ groups and teacher
rng, group = np.random.default_rng(0), {}
for c in CONVS:
    by_text = {}
    for q in qs:
        if conv[q] == c:
            by_text.setdefault(w.text(q), []).append(q)
    packs = list(by_text.values())
    for i, j in enumerate(rng.permutation(len(packs))):
        for q in packs[j]:
            group[q] = i % 5

score = [dict(w.scores["A0"])] + [{} for _ in FOUR]
z = np.load(D + "scores.npz")
for q, c, k, f, v in zip(*(z[n].tolist() for n in ("q", "c", "kind", "fmt", "s"))):
    if f == 0 and k <= 4:
        score[k].setdefault((q, c), v)

item = {}
for s, q in KEYS:
    ks = [k for k in FOUR if (q, k) in kept]
    ids = []
    for l in [merged[s, q, k][:20] for k in ["original"] + ks] + [snn[s, q, "original"][:10]]:
        ids += [c for c in l if c not in ids]
    S = np.array([[score[n][q, c] for c in ids] for n in [0] + [1 + FOUR.index(k) for k in ks]])
    Z = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
    item[s, q] = {"ids": ids, "S": S, "Z": Z, "gold": np.array([c in gold[q] for c in ids]),
                  "snn": np.array([c in snn[s, q, "original"][:10] for c in ids])}


def passes(Z, S, a, b):
    ok = (Z > a) & (S > b)
    return ok[0] | (ok[1:].sum(0) >= 2)


def three_lowest(x, pos):
    j = [i for i in range(len(pos)) if x["snn"][i] and not pos[i]]
    return sorted(j, key=lambda i: x["Z"][0, i])[:3]


def fit(items):
    def pad(M):
        return np.vstack([M, np.full((5 - len(M), M.shape[1]), -np.inf)])
    Z, S = (np.hstack([pad(x[n]) for x in items]) for n in ("Z", "S"))
    G = np.concatenate([x["gold"] for x in items])
    grid = lambda n, top, m: np.unique(np.quantile(np.concatenate([x[n].ravel() for x in items]), np.linspace(0, top, m)))

    def best(values, f):
        top, arg = -1.0, None
        for v in values:
            pos = f(v)
            y = round(1.25 * int((pos & G).sum()) / (.25 * int(G.sum()) + int(pos.sum())), 12)
            if y > top:
                top, arg = y, float(v)
        return arg
    a = best(grid("Z", .999, 300), lambda v: passes(Z, S, v, -np.inf))
    b = best([-np.inf] + grid("S", .999, 400).tolist(), lambda v: passes(Z, S, a, v))
    low = [(x["Z"][0, i], x["gold"][i]) for x in items for i in three_lowest(x, passes(x["Z"], x["S"], a, b))]
    lz, lg = np.array([v for v, _ in low]), np.array([y for _, y in low], bool)
    n = -np.inf
    for v in np.unique(np.quantile(np.concatenate([x["Z"][0][x["snn"]] for x in items]), np.linspace(0, 1, 400))):
        m = lz < v
        if (m & lg).sum() <= .015 * max(int(m.sum()), 1):
            n = max(n, float(v))
    return a, b, n


def rewards(x, th):
    pos = passes(x["Z"], x["S"], th[0], th[1])
    out = {x["ids"][i]: 1 for i in np.flatnonzero(pos)}
    out.update({x["ids"][i]: -1 for i in three_lowest(x, pos) if x["Z"][0, i] < th[2]})
    return out


TH = [fit([item[k] for k in KEYS if group[k[1]] != g]) for g in range(5)]
print("\n== IDEA's teacher, test group 0 [%.0fs]" % (time.time() - T0))
saved_th = load(D + "learn_thresholds.json")["IDEA"]
for i, n in enumerate(("T_POS", "FLOOR", "T_NEG")):
    show(n, TH[0][i], saved_th[0][n])
learn = [k for k in KEYS if group[k[1]] != 0]
given = {k: rewards(item[k], TH[0]) for k in KEYS}
plus = [(k, c) for k in learn for c, r in given[k].items() if r > 0]
minus = [(k, c) for k in learn for c, r in given[k].items() if r < 0]
right = lambda l: sum(c in gold[k[1]] for k, c in l)
show("fitted on (questions x seeds)", len(learn), saved_th[0]["fitted on (questions x seeds)"])
show("+1 per question", len(plus) / len(learn), saved_th[0]["+1 per question"])
show("+1 right", right(plus) / len(plus), saved_th[0]["+1 right"])
show("right chunks that got +1", right(plus) / int(sum(item[k]["gold"].sum() for k in learn)), saved_th[0]["right chunks that got +1"])
show("-1 per question", len(minus) / len(learn), saved_th[0]["-1 per question"])
show("-1 on right chunks", right(minus) / max(len(minus), 1), saved_th[0]["-1 on right chunks"])
for g in range(1, 5):
    show("thresholds, test group %d" % g, list(TH[g]), [saved_th[g][n] for n in ("T_POS", "FLOOR", "T_NEG")])

# ------------------------------------------------------------ saved lists of IDEA
STORED = {}
for c in CONVS:
    want = [group[q] for q in qs if conv[q] == c]
    for s in SEEDS:
        ok = []
        for f in glob.glob("results/ideas/cache/learn*_IDEA_conv%d_s%d*.json" % (c, s)):
            if "unmarked" in os.path.basename(f):
                continue
            y = load(f)
            pr = y["params"]
            if pr.get("system") == "IDEA" and pr.get("conversation") == c and pr.get("seed") == s and pr.get("groups") == want and "main" in pr.get("tests", []):
                ok.append((os.path.getmtime(f), f, y["x"]))
        if not ok:
            raise SystemExit("no saved IDEA lists with my groups for conversation %d, seed %d" % (c, s))
        if len(ok) > 1:
            print("note: %d saved files fit conversation %d, seed %d; the newest is used" % (len(ok), c, s))
        STORED[c, s] = max(ok, key=lambda y: y[0])[2]


def stored(label, s, q):
    return [int(x) for x in STORED[conv[q], s][label]["main"][str(q)].split()]


# ------------------------------------------------------------ word links, written again
def fire(m, I):
    """[(chunk, spike time)], at most 50"""
    top = I.max()
    if top <= 0:
        return []
    I = I / top
    on = np.flatnonzero(I > m.theta)
    tm = m.tau * np.log(I[on] / (I[on] - m.theta))
    return [(int(on[i]), float(tm[i])) for i in np.lexsort((on, tm))[:50]]


def word_lists(cv, sd, gain):
    m = memory[cv, sd]                                    # never changed: the links live in `link`
    mine = [q for q in qs if conv[q] == cv]
    still = {q: m.input_current(m.encode_query(w.text(q), w.ds.Q[q])) for q in mine}
    order = [q for q in np.random.default_rng(0).permutation(qs).tolist() if conv[q] == cv]
    out = {}
    for g in range(5):
        link = {}                                         # word -> one weight per chunk

        def ask(q):
            I, known = still[q].copy(), [x for x in sorted(set(content_words(w.text(q)))) if x in link]
            if known:
                add = np.zeros(len(I))
                for x in known:
                    add += link[x] * (1.0 / len(known))
                top = add[m.live].max()
                if top > 0:
                    I = I + gain * (add / top)
            I[~m.live] = 0.0
            return fire(m, I)
        for q in order:
            if group[q] == g:
                continue
            fired, rew = dict(ask(q)), rewards(item[sd, q], TH[g])
            ws = sorted(set(content_words(w.text(q))))
            if not ws or not rew:
                continue
            for x in ws:
                link.setdefault(x, np.zeros(m.n_addr))
            for c, r in rew.items():
                trace = math.exp(-fired[c] / .02) if c in fired else (.5 if r > 0 else 0.0)
                for x in ws:
                    link[x][c] = min(2.0, max(-2.0, link[x][c] + .5 * r * (1.0 / len(ws)) * trace))
        for q in mine:
            if group[q] == g:
                out[q] = [c for c, _ in ask(q)]
    return out


print("\n== IDEA learned again: conversation 1, seed 1, main test")
for label, gain in (("word links, gain 1", 1.0), ("word links, gain 0.1", .1)):
    own = word_lists(1, 1, gain)
    show(label + ": equal lists", sum(own[q] == stored(label, 1, q) for q in own), len(own))
    rec = lambda f: float(np.mean([len(gold[q] & set(fuse(base[q, "original"] + (f(q),), W3)[:20])) / len(gold[q]) for q in own]))
    show(label + ": recall@20 after x1", rec(lambda q: own[q]), rec(lambda q: stored(label, 1, q)))
print("(the 'saved' recall here is counted from the saved lists)")

# ------------------------------------------------------------ final comparison
print("\n== IDEA against S0, main test, from the saved lists [%.0fs]" % (time.time() - T0))
saved = result["IDEA"]
opts = []
for label in ["word links, gain " + x for x in ("0.1", "0.3", "1")] + ["associations, gain " + x for x in ("3", "9", "30")]:
    own = {(s, q): stored(label, s, q) for s, q in KEYS}
    a = {k: fuse(base[k[1], "original"] + (own[k],), W3) for k in KEYS}
    opts.append((label + ", x1", recall(a)))
    opts.append((label + ", R2", recall({k: reserved(a[k], own[k], R) for k in KEYS})))
for name, r in opts:
    show(name, float(r.mean()), saved["recall@20_all_settings"][name])
pick = leave_one_out(opts)
for c in CONVS:
    show("chosen for conversation %d" % c, pick[c], saved["chosen"][str(c)])
idea = np.array([dict(opts)[pick[c]][i] for i, c in enumerate(C)])
show("recall@20 of IDEA", float(idea.mean()), saved["recall@20"]["IDEA"])
for c in CONVS:
    show("   conversation %d" % c, float(idea[C == c].mean()), saved["by_conversation"][str(c)]["IDEA"])
g, ci, p = test(idea, S0)
show("gain", g, saved["vs_S0"]["gain"])
show("interval", ci, saved["vs_S0"]["ci"])
show("p", p, saved["vs_S0"]["p"])
if g < -.01:
    word = "HARMFUL"
elif g < .01:
    word = "NO GAIN SHOWN"
else:
    word = "a gain: look at the interval, p, S0w and hit@1"
show("verdict word", word, saved["verdict"])
out = set(load(D + "marked.json")["questions"])
stay = np.array([q not in out for q in qs])
g, ci, p = test(idea[stay], S0[stay])
less = result["(a) marked questions not tested"]["IDEA"]["vs_S0"]
show("(a) without marked questions: gain", g, less["gain"])
show("(a) interval", ci, less["ci"])
show("(a) p", p, less["p"])

print("\n%s [%.0fs]" % ("ALL NUMBERS AGREE" if not bad else "DIFFERENT: " + "; ".join(bad), time.time() - T0))
