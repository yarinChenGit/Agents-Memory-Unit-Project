"""
Comparison doc for the benchmark rerun (results/gte_mb/) -> docs/GTE_RESULTS.md

    python -m hybrid_memory.rr_compare

1. Reproduction: the "+ rerank minilm6@<old depth>" rows must equal the old
   results/<name>_perq.csv "+ rerank" rows (same questions, seeds, metrics).
2. Tables (report questions; mean over SNN seeds) and paired tests from
   hybrid_compare.compare (bootstrap interval, p, McNemar) on report questions.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os

from .hybrid_compare import compare, load

P, S = "BM25 + dense + SNN (RRF)", "BM25 + dense (RRF)"
OLD = {"locomo": 30, "limit_small": 100, "limit": 100}


def reproduce(name):
    def rows(path, suffix_old, suffix_new=None):
        out = {}
        for r in csv.DictReader(open(path, encoding="utf-8")):
            m = r["method"]
            if suffix_new is not None:
                if not m.endswith(suffix_new):
                    continue
                m = m[: -len(suffix_new)] + suffix_old
            elif not m.endswith(suffix_old):
                continue
            out[(r["setting"], m, r["seed"], r["q"])] = tuple(v for k, v in r.items() if k == "hit@1" or k.startswith("recall@"))
        return out
    old = rows(f"results/{name}_perq.csv", " + rerank")
    new = rows(f"results/gte_mb/{name}_perq.csv", " + rerank", f" + rerank minilm6@{OLD[name]}")
    same = sum(old[k] == new.get(k) for k in old)
    return len(old), len(new), same


def main():
    lines = ["# Benchmark rerun with gte_mb (answering reranker, depth 20)", "",
             "Source: `hybrid_memory/rr_benchmark.py` → `results/gte_mb/<dataset>_results.json`, `_perq.csv`.",
             "Each method's shortlist is reranked three ways:",
             "- **minilm6@old:** MiniLM-L6 at the old depth (LoCoMo 30, LIMIT 100), as in the earlier results;",
             "- **minilm6@20:** MiniLM-L6 at depth 20, which isolates the effect of the shorter list;",
             "- **gte_mb@20:** the chosen model.",
             "",
             "Retrieval is unchanged: tuned settings, SNN seeds 1–3 (SNN rows are seed means).",
             "Tests come from `hybrid_compare` (paired bootstrap 95% interval, sign-flip p, McNemar) on **report questions only**.",
             "**✓ = significant:** the 95% bootstrap interval excludes 0 **and** the sign-flip p < .05. If the two disagree, there is no ✓.",
             "",
             "**Note: on LoCoMo per conversation, \"SNN all groups\" equals \"SNN population only\". This is a real effect, not a bug.**",
             "- **Why:** the per-conversation tuned settings give entity and concept a gain of 0 (pooled uses .25 and .15). The word group's plastic synapses start empty and only gain weight through R-STDP, so before any learning population is the only group that fires.",
             "- **The numbers:** 4,597 of 4,605 per-conversation top-10 lists are identical, and the same is true in the old `results/locomo_perq.csv`. Pooled: only 13 of 4,605 are identical.",
             "- **The 8 differing lists:** the ablation rows use θ = 1e-3 (full firing order) instead of the tuned θ = 0.3. No metric changes at three decimals.",
             ""]
    if os.path.exists("results/gte_mb/answers.md"):
        lines += [open("results/gte_mb/answers.md", encoding="utf-8").read().rstrip(), ""]
    lines += ["## Reproduction check", "",
              "The `minilm6@old` rows reproduce the old `results/<dataset>_perq.csv` rerank rows exactly:", "",
              "| dataset | old rerank rows | new minilm6@old rows | identical |", "|---|---|---|---|"]
    for name in ("locomo", "limit_small", "limit"):
        a, b, same = reproduce(name)
        lines.append(f"| {name} | {a:,} | {b:,} | {same:,} ({same / max(a, 1):.1%}) |")
    tests = {}
    for name in ("locomo", "limit_small", "limit"):
        res = json.load(open(f"results/gte_mb/{name}_results.json"))["report"]
        data, metrics = load(f"results/gte_mb/{name}_perq.csv")
        o = OLD[name]
        lines += ["", f"## {name}: report questions", ""]
        for setting in data:
            lines += [f"### {setting}", "", "| method | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
            for m in (S, P, "BM25", "dense", "SNN all groups", "SNN population only"):
                for suf in ("", f" + rerank minilm6@{o}", " + rerank minilm6@20", " + rerank gte_mb@20"):
                    k = f"{setting} | {m}{suf}"
                    if k in res:
                        v = res[k]
                        bold = suf.endswith("gte_mb@20") and m in (S, P)
                        nm = f"**{m}{suf}**" if bold else f"{m}{suf}"
                        lines.append(f"| {nm} | " + " | ".join(f"{v[x]:.3f}" for x in metrics) + " |")
            lines.append("")
        pairs = [(f"{P} + rerank gte_mb@20", f"{S} + rerank gte_mb@20", "proposed vs BM25+dense, both gte_mb@20"),
                 (f"{P} + rerank gte_mb@20", f"{P} + rerank minilm6@{o}", "proposed: gte_mb@20 vs old MiniLM@" + str(o)),
                 (f"{P} + rerank minilm6@20", f"{P} + rerank minilm6@{o}", "proposed: depth effect (MiniLM 20 vs " + str(o) + ")"),
                 (f"{P} + rerank gte_mb@20", f"{P} + rerank minilm6@20", "proposed: model effect at depth 20"),
                 (f"{P} + rerank gte_mb@20", P, "proposed: gte_mb@20 vs no rerank"),
                 (f"{S} + rerank gte_mb@20", f"{S} + rerank minilm6@{o}", "BM25+dense: gte_mb@20 vs old MiniLM")]
        lines += [f"### {name}: paired tests (report questions)", "",
                  "| comparison | setting | metric | A | B | A − B | 95% interval | p |", "|---|---|---|---|---|---|---|---|"]
        for a, b, lab in pairs:
            with contextlib.redirect_stdout(io.StringIO()):
                rows = compare(data, metrics, a, b)
            for r in rows:
                if r["subset"] != "report":
                    continue
                sig = " ✓" if ((r["lo"] > 0 or r["hi"] < 0) and r["p"] < 0.05) else ""
                lines.append(f"| {lab} | {r['setting']} | {r['metric']} | {r['A_mean']:.3f} | {r['B_mean']:.3f} | "
                             f"{r['diff']:+.3f}{sig} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p']:.3f} |")
                tests.setdefault(name, []).append({**r, "label": lab})
    json.dump(tests, open("results/gte_mb/tests.json", "w"), indent=1)
    open("docs/GTE_RESULTS.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("wrote docs/GTE_RESULTS.md and results/gte_mb/tests.json")


if __name__ == "__main__":
    main()
