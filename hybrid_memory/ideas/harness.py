"""
Shared test setup for the SNN ideas (docs/ideas/IDEAS_00_MASTER.md, rules: docs/ideas/PRE_0.md).

    from hybrid_memory.ideas.harness import World, evaluate
    w = World()                                                    # needs PYTHONHASHSEED=1
    res = evaluate(w, "PLAIN", {"alpha=1": fn1, "alpha=2": fn2})   # fn(seed, q) -> ranked chunk ids

A system is one or more ranked lists per question. Its list takes the SNN's place in the merge
(PLAIN), or is the changed SNN's own list (IDEA). BM25 and dense stay as they are.
Only the 383 tuning questions (LoCoMo conversations 0-2) exist here; the gold labels of the other
conversations are thrown away while loading. No model is loaded: reranker scores are read from files.
"""
from __future__ import annotations

import csv
import functools
import glob
import hashlib
import json
import os

import numpy as np

from .. import bench_data
from ..fusion import rrf
from ..hybrid_benchmark import snn_kwargs
from ..retrievers import bm25_for, dense_for, snn_for

RES, CACHE = "results/ideas", "results/ideas/cache"
FROZEN_R = f"{RES}/frozen_R.json"
SETTINGS, SEEDS, N_EACH, DEPTH = ("per_conversation", "pooled"), (1, 2, 3), 50, 20
CONVS, DRAWS, MAX_SETTINGS = (0, 1, 2), 10_000, 12


def require_hashseed():
    if os.environ.get("PYTHONHASHSEED") != "1":
        raise SystemExit("set PYTHONHASHSEED=1 before starting Python")


def save_json(path, obj):
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ merge
@functools.lru_cache(None)
def tuned():
    return json.load(open("tuning/locomo.json"))


def frozen_R():
    """the number of reserved places chosen in Step 0"""
    if not os.path.exists(FROZEN_R):
        raise RuntimeError(f"{FROZEN_R} is missing: reserved places may not be used before R is frozen (step0 reserved)")
    return int(json.load(open(FROZEN_R))["R"])


def reserve(merged, snn, r, depth=DEPTH):
    """The last r places of the merged top `depth` go to the SNN's highest chunks that are not in it,
    in SNN order (fewer places if the SNN has fewer). The pushed-out chunks follow in merged order."""
    top = merged[:depth]
    held = set(top)
    new = [c for c in snn if c not in held][:r]
    top = top[:max(0, depth - len(new))] + new
    held = set(top)
    return top + [c for c in merged if c not in held]


def merge(lists, setting, option="x1"):
    """lists = (bm25, dense, snn) -> the whole merged order, final top 20 first.
    option: "x1" = today's weights, "x2" = the SNN's weight doubled, ("R", r) = x1 with r reserved places.
    setting: its name (weights from tuning/locomo.json) or a dict of weights."""
    w = setting if isinstance(setting, dict) else tuned()[setting]["rrf_weights"]
    if option not in ("x1", "x2") and not (isinstance(option, tuple) and option[0] == "R" and option[1] > 0):
        raise ValueError(f"unknown merge option {option!r}")
    out = [c for c, _ in rrf(lists, weights=[w["bm25"], w["dense"], w["snn"] * (2 if option == "x2" else 1)])]
    return reserve(out, lists[2], option[1]) if isinstance(option, tuple) else out


# ------------------------------------------------------------- statistics
@functools.lru_cache(4)
def _boot(n):
    return np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=DRAWS).astype(float) / n


@functools.lru_cache(4)
def _flips(n):
    return np.random.default_rng(1).choice((-1.0, 1.0), size=(DRAWS, n))


def flip_p(D):
    """two-sided sign-flip p of the mean, for one difference per question (n,) or many runs (runs, n)"""
    D = np.asarray(D, float)
    X = np.atleast_2d(D)
    s = np.abs(X @ _flips(X.shape[1]).T)
    p = ((s >= np.abs(X.sum(1))[:, None] - 1e-9).sum(1) + 1) / (DRAWS + 1)
    return p if D.ndim == 2 else float(p[0])


def paired(new, old):
    """mean(new - old) over questions, 95% bootstrap interval, sign-flip p"""
    d = np.asarray(new, float) - np.asarray(old, float)
    lo, hi = np.quantile(_boot(len(d)) @ d, [.025, .975])
    return {"gain": float(d.mean()), "ci": [float(lo), float(hi)], "p": flip_p(d),
            "questions_better": int((d > 1e-12).sum()), "questions_worse": int((d < -1e-12).sum())}


def leave_one_out(scores, conv):
    """scores: {setting: one value per question}, listed from closest to today's system to farthest.
    -> {conversation: setting with the best mean on the OTHER conversations}; ties: the one listed first."""
    conv = np.asarray(conv)
    return {int(c): max(scores, key=lambda k: round(float(np.mean(scores[k][conv != c])), 12)) for c in np.unique(conv)}


def verdict(vs_s0, above_s0w, hit1_change=None, seconds=None):
    """the master's words; what is not measured yet is named"""
    g, sig = round(vs_s0["gain"], 12), vs_s0["ci"][0] > 0 and vs_s0["p"] < .05
    if g < -.01:
        return "HARMFUL"
    if g < .01:
        return "NO GAIN SHOWN"
    if not sig:
        return "PROMISING"
    bad = [t for t, x in (("not above S0w", not above_s0w), ("hit@1 more than 0.01 lower", hit1_change is not None and hit1_change < -.01 - 1e-12),
                          ("over 5 s per question", seconds is not None and seconds > 5)) if x]
    if bad:
        return "NOT PASSED: significant gain, but " + ", ".join(bad)
    todo = [t for t, x in (("hit@1", hit1_change), ("seconds per question", seconds)) if x is None]
    return "PASSED" if not todo else "PASSED so far, not measured: " + ", ".join(todo)


# ------------------------------------------------------------------ world
def _sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()


class World:
    """The tuning questions, their gold chunks and the three lists of today's system.
    qs: the 383 question numbers in order; conv: their conversations; gold: {q: set of chunk ids}"""

    def __init__(self):
        require_hashseed()
        self.ds = bench_data.load("locomo")
        for name in SETTINGS:                                     # keep the tuning questions only
            keep = []
            for s in self.ds.settings[name]:
                s.q_index = [q for q in s.q_index if s.conv[q] in CONVS]
                s.gold = {q: s.gold[q] for q in s.q_index}
                keep += [s] if s.q_index else []
            self.ds.settings[name] = keep
        self.gold = self.ds.settings["pooled"][0].gold
        self.qs = sorted(self.gold)
        self.conv = np.array([self.ds.qs[q]["conv"] for q in self.qs])
        assert len(self.qs) == 383 and sum(map(len, self.gold.values())) == 519 and set(self.conv) == set(CONVS)
        read = lambda f: open(f, "rb").read()
        self._data = _sha(read("work/emb.f32"), read("work/chunks.json"), read("work/questions.json"),
                          *(read(f"hybrid_memory/{m}.py") for m in ("snn_memory", "retrievers", "bench_data")), np.__version__)
        self._base, self._snn, self._S0w = {}, {}, {}

    def text(self, q):
        return self.ds.qs[q]["question"]

    def memory(self, setting, q):
        """the chunk ids a question may return"""
        s = self.ds.settings[setting]
        return set((s[0] if setting == "pooled" else next(x for x in s if q in x.gold)).chunk_ids.tolist())

    def base(self, setting, n_each=N_EACH):
        """{q: (BM25 list, dense list)}, built on this computer"""
        if (setting, n_each) not in self._base:
            t, out = tuned()[setting], {}
            for s in self.ds.settings[setting]:
                bm, de = bm25_for(self.ds, s, t["bm25_k1"], t["bm25_b"]), dense_for(self.ds, s)
                for q in s.q_index:
                    out[q] = ([c for c, _ in bm.search(self.text(q), n_each)], [c for c, _ in de.search(self.ds.Q[q], n_each)])
            self._base[setting, n_each] = out
        return self._base[setting, n_each]

    def cached(self, name, params, build):
        """build() -> anything JSON can hold; kept in results/ideas/cache under a key of `params`, data and code"""
        f = f"{CACHE}/{name}_{_sha(json.dumps(params, sort_keys=True), self._data)[:16]}.json"
        if not os.path.exists(f):
            os.makedirs(CACHE, exist_ok=True)
            x = build()
            save_json(f, {"params": params, "x": x})
        return json.load(open(f))["x"]

    def snn(self, setting, n_each=N_EACH, gains=None, **changes):
        """{(seed, q): the SNN's own list}. gains / changes replace tuned settings,
        e.g. gains={"entity": .25, "concept": .15} switches names and topics on."""
        kw = {**snn_kwargs(tuned()[setting]), **changes}
        kw["gains"] = {**kw["gains"], **(gains or {})}
        key = json.dumps([setting, n_each, kw], sort_keys=True)
        if key not in self._snn:
            out = {}
            for s in self.ds.settings[setting]:
                for seed in SEEDS:
                    def build():
                        m = snn_for(self.ds, s, seed=seed, **kw)
                        return [[q, [c for c, _ in m.retrieve(self.text(q), self.ds.Q[q], top_k=n_each)]] for q in s.q_index]
                    p = {"setting": setting, "memory": s.name, "seed": seed, "n_each": n_each, "snn": kw}
                    out.update({(seed, q): l for q, l in self.cached(f"snn_{s.name}_s{seed}", p, build)})
            self._snn[key] = out
        return self._snn[key]

    def recall(self, lists, k=DEPTH):
        """{(seed, q): list} -> seeds x questions"""
        return np.array([[len(self.gold[q] & set(lists[s, q][:k])) / len(self.gold[q]) for q in self.qs] for s in SEEDS])

    def merged(self, setting, own, option="x1"):
        """own: {(seed, q): the third list} -> {(seed, q): merged order}"""
        base = self.base(setting)
        return {(s, q): merge((*base[q], own[s, q]), setting, option) for s in SEEDS for q in self.qs}

    def S0(self, setting):
        return self.merged(setting, self.snn(setting))

    # ---------------------------------------------- final ranking, saved scores only
    @functools.cached_property
    def scores(self):
        """{"A0": {(q, c): s}, "A3": ...}: the project's caches plus results/ideas/*_colab/scores.npz (arrays q, c, A0 and/or A3)"""
        from ..bonus_test import cached
        S = cached(self.ds)
        for f in sorted(glob.glob(f"{RES}/*_colab/scores.npz")):
            z = np.load(f)
            for fmt in {"A0", "A3"} & set(z.files):
                assert np.isfinite(z[fmt]).all()
                for q, c, v in zip(z["q"].tolist(), z["c"].tolist(), z[fmt].astype(float).tolist()):
                    assert abs(S[fmt].setdefault((q, c), v) - v) <= 1e-3, f"{f} disagrees with an older score: {fmt} {q} {c}"
        return S

    def missing_scores(self, tops):
        return sorted({(q, c, f) for (_, q), l in tops.items() for c in l[:DEPTH] for f in ("A0", "A3") if (q, c) not in self.scores[f]})

    def final(self, tops):
        """{(seed, q): the top 20 in the order of A0+A3}"""
        from ..bonus_test import ranked
        S = self.scores
        return {(s, q): ranked(l[:DEPTH], *({c: S[f][q, c] for c in l[:DEPTH]} for f in ("A0", "A3"))) for (s, q), l in tops.items()}

    def final_measures(self, tops):
        """hit@1 and recall@5 after A0+A3, seeds x questions"""
        o = self.final(tops)
        return {"hit@1": np.array([[float(o[s, q][0] in self.gold[q]) for q in self.qs] for s in SEEDS]), "recall@5": self.recall(o, 5)}


# --------------------------------------------------------------- compare
def write_missing(name, pairs):
    """the pairs to score; an old list is removed when nothing is missing any more"""
    f = f"{RES}/missing_{name}.csv".replace(" ", "_")
    if not pairs:
        if os.path.exists(f):
            os.remove(f)
        return None
    with open(f, "w", encoding="utf-8", newline="\n") as h:
        wr = csv.writer(h, lineterminator="\n")
        wr.writerows([("q", "c", "format"), *pairs])
    return f


def compare(w, tops, setting, own=None, name="system", s0w=None, seconds=None):
    """Every measure of one system. tops: {(seed, q): merged order}; own: its own list, to replace the
    SNN's; s0w: merged orders of S0w. Seeds are averaged for each question before any test."""
    snn, s0 = w.snn(setting), w.S0(setting)
    base, r, r0 = w.base(setting), w.recall(tops).mean(0), w.recall(s0).mean(0)
    keys = [(s, q) for s in SEEDS for q in w.qs]
    gain = {k: w.gold[k[1]] & (set(tops[k][:DEPTH]) - set(s0[k][:DEPTH])) for k in keys}
    loss = {k: w.gold[k[1]] & (set(s0[k][:DEPTH]) - set(tops[k][:DEPTH])) for k in keys}
    count = lambda d: {"chunks_per_seed": [sum(len(d[s, q]) for q in w.qs) for s in SEEDS], "chunks": sum(map(len, d.values())) / len(SEEDS),
                       "questions": sum(map(bool, d.values())) / len(SEEDS), "questions_any_seed": len({q for (_, q), v in d.items() if v})}
    any_seed = lambda f: len({q for s, q in keys if f((s, q))})
    changed = lambda a, b, d: {"content_or_order": any_seed(lambda k: a[k][:d] != b[k][:d]), "content": any_seed(lambda k: set(a[k][:d]) != set(b[k][:d]))}
    out = {"name": name, "setting": setting, "n_questions": len(w.qs), "recall@20": {"S0": float(r0.mean()), name: float(r.mean())}, "vs_S0": paired(r, r0),
           "new_finds": count(gain), "losses": count(loss), "questions_top20_changed": changed(tops, s0, DEPTH)}
    if own is not None:
        out["questions_own_list_changed"] = changed(own, snn, N_EACH)
        only = lambda l: count({(s, q): w.gold[q] & (set(l[s, q][:DEPTH]) - set(base[q][0][:DEPTH]) - set(base[q][1][:DEPTH])) for s, q in keys})
        out["snn_only_finds"] = {"S0": only(snn), name: only(own)}
    rw = None
    if s0w is not None:
        rw = w.recall(s0w).mean(0)
        out["recall@20"]["S0w"], out["vs_S0w"] = float(rw.mean()), paired(r, rw)
    out["by_conversation"] = {int(c): {"S0": float(r0[w.conv == c].mean()), **({"S0w": float(rw[w.conv == c].mean())} if rw is not None else {}),
                                       name: float(r[w.conv == c].mean()), "n": int((w.conv == c).sum())} for c in CONVS}
    need = sorted({*w.missing_scores(tops), *w.missing_scores(s0)})
    hit, file = None, write_missing(f"{name}_{setting}", need)
    if need:
        out["final_ranking"] = {"missing_pairs": len(need), "file": file}
    else:
        a, b = w.final_measures(tops), w.final_measures(s0)
        out["final_ranking"] = {m: {"S0": float(b[m].mean()), name: float(a[m].mean()), "vs_S0": paired(a[m].mean(0), b[m].mean(0))} for m in a}
        hit = out["final_ranking"]["hit@1"]["vs_S0"]["gain"]
    out["seconds_per_question"] = seconds
    out["verdict"] = verdict(out["vs_S0"], rw is None or r.mean() > rw.mean() + 1e-12, hit, seconds)
    return out


def _options(options):
    """"R" = the frozen number of reserved places"""
    out = [("R", frozen_R()) if o == "R" else o for o in options]
    if any(isinstance(o, tuple) and o != ("R", frozen_R()) for o in out):
        raise ValueError("only the frozen number of reserved places may be tested")
    return out


def choose(w, systems, setting, options=("x1", "R")):
    """systems: {label: fn(seed, q) or {(seed, q): list}}, closest to today's system first.
    Merge option and setting are chosen together, one conversation left out at a time by recall@20.
    Order for ties: setting first, then x1 before reserved places.
    -> (merged orders, own lists, {conversation: (label, option)}, mean recall@20 of every combination)"""
    if not 0 < len(systems) <= MAX_SETTINGS:
        raise ValueError(f"1 to {MAX_SETTINGS} settings per system")
    options, own, tops = _options(options), {}, {}
    for label, f in systems.items():
        get = f if callable(f) else lambda s, q, f=f: f[s, q]
        own[label] = {(s, q): [int(c) for c in get(s, q)] for s in SEEDS for q in w.qs}
        for (s, q), l in own[label].items():
            if len(l) > N_EACH or len(set(l)) < len(l) or not set(l) <= _memory(w, setting, q):
                raise ValueError(f"{label}, seed {s}, question {q}: more than {N_EACH} chunks, a repeated one, or one from another memory")
        for o in options:
            tops[label, o] = w.merged(setting, own[label], o)
    R = {k: w.recall(t).mean(0) for k, t in tops.items()}
    pick = leave_one_out(R, w.conv)
    of = {q: pick[int(c)] for q, c in zip(w.qs, w.conv)}
    keys = [(s, q) for s in SEEDS for q in w.qs]
    return {k: tops[of[k[1]]][k] for k in keys}, {k: own[of[k[1]][0]][k] for k in keys}, pick, {k: float(v.mean()) for k, v in R.items()}


@functools.lru_cache(None)
def _memory(w, setting, q):
    return w.memory(setting, q)


def option_name(o):
    return o if isinstance(o, str) else f"R{o[1]}"


def evaluate(w, name, systems, setting="per_conversation", options=("x1", "R"), seconds=None):
    """The whole test of one system: fair choice of its settings, all measures against S0 and S0w, verdict."""
    tops, own, pick, means = choose(w, systems, setting, options)
    if setting not in w._S0w:
        w._S0w[setting] = choose(w, {"S0": w.snn(setting)}, setting)
    s0w, _, pick0, _ = w._S0w[setting]
    out = compare(w, tops, setting, own, name, s0w, seconds)
    show = lambda p: {c: [l, option_name(o)] for c, (l, o) in p.items()}
    out["chosen"], out["chosen_S0w"] = show(pick), show(pick0)
    out["recall@20_all_settings"] = [[l, option_name(o), v] for (l, o), v in means.items()]
    return out
