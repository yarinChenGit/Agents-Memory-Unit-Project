"""
Markdown tables for docs/HYBRID_RESULTS.md, generated from results/*.json,
tuning/*.json and the existing TPAM result file (never rerun).

    python -m hybrid_memory.make_tables          -> docs/HYBRID_TABLES.md
"""
from __future__ import annotations

import json
import os

import numpy as np

ORDER = ["BM25", "dense", "BM25 + dense (RRF)", "BM25 + dense + SNN (RRF)", "SNN all groups",
         "SNN population only", "SNN population + concept", "SNN entity only", "SNN entity + word"]
LABEL = {"BM25 + dense + SNN (RRF)": "**BM25 + dense + SNN (RRF), proposed**",
         "SNN population only": "SNN population only (capacity test)",
         "SNN entity only": "SNN entity only (keyword-like)"}
TPAM_FILE = "work/locomo_results_new_rerank_1024d_ridge3_link0.3_pooled-ridge100-link0_seeds5.json"
TPAM_ROWS = [("HYBRID TPAM N=8000 links + TF-IDF + rerank", "TPAM N=8000 + links + TF-IDF + rerank (old best, 5 seeds)"),
             ("HYBRID TPAM N=8000 dense + TF-IDF + rerank", "TPAM N=8000 + TF-IDF + rerank (5 seeds)"),
             ("HYBRID cosine + TF-IDF + rerank", "cosine + TF-IDF + rerank (old pipeline)"),
             ("cosine search (same embeddings) + rerank", "cosine + rerank (old pipeline)")]


def cell(v, m):
    s = f"{v[m]:.3f}"
    if v.get("seeds", 1) > 1:
        s += f" ± {v[m + '_std']:.3f}"
    return s


def results_table(res, part, setting, metrics, title):
    rows = {k.split(" | ", 1)[1]: v for k, v in res[part].items() if k.split(" | ")[0] == setting}
    if not rows:
        return ""
    n = next(iter(rows.values()))["n"]
    out = [f"**{title}** ({n} questions; mean ± std over SNN seeds where the method is random)\n",
           "| method | " + " | ".join(metrics) + " | " + " | ".join(m + " + rerank" for m in metrics) + " |",
           "|---|" + "---|" * (2 * len(metrics))]
    for name in ORDER:
        if name not in rows:
            continue
        a = rows[name]
        b = rows.get(name + " + rerank")
        out.append(f"| {LABEL.get(name, name)} | " + " | ".join(cell(a, m) for m in metrics) + " | "
                   + " | ".join(cell(b, m) if b else "–" for m in metrics) + " |")
    return "\n".join(out) + "\n"


def tpam_reference(setting):
    if not os.path.exists(TPAM_FILE):
        return ""
    r = json.load(open(TPAM_FILE))[setting]
    out = [f"Reference rows from the existing TPAM run (`{TPAM_FILE}`, not rerun), on the same held-out "
           "conversations 4-10:\n", "| method | hit@1 | recall@5 | recall@10 |", "|---|---|---|---|"]
    for key, label in TPAM_ROWS:
        if key in r and "heldout_convs" in r[key]:
            h = r[key]["heldout_convs"]
            out.append(f"| {label} | {h['hit@1']:.3f} | {h['recall@5']:.3f} | {h['recall@10']:.3f} |")
    return "\n".join(out) + "\n"


def tests_table(path, keep=None):
    if not os.path.exists(path):
        return ""
    t = json.load(open(path))
    out = ["| setting | A | B | metric | A | B | A − B | 95% interval | p |", "|---|---|---|---|---|---|---|---|---|"]
    for r in t:
        if r["subset"] != "report" or (keep and r["metric"] not in keep):
            continue
        out.append(f"| {r['setting']} | {r['A']} | {r['B']} | {r['metric']} | {r['A_mean']:.3f} | "
                   f"{r['B_mean']:.3f} | {r['diff']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p']:.3f} |")
    return "\n".join(out) + "\n"


def learning_table(path, metrics):
    if not os.path.exists(path):
        return ""
    L = json.load(open(path))
    out = [f"Feedback half A = {L['A']} questions, test half B = {L['B']}; {L['seeds']} seeds; values are "
           "means over seeds, before → after one feedback pass over A.\n",
           "| reward | half | method | " + " | ".join(metrics) + " |", "|---|---|---|" + "---|" * len(metrics)]
    by = {}
    for run in L["runs"]:
        by.setdefault(run["reward"], []).append(run)
    err_rows = []
    for reward, runs in by.items():
        halves = ["A", "B"] + (["A paraphrased"] if "A paraphrased" in runs[0]["before"] else [])
        for half in halves:
            if half == "A paraphrased":
                for tag in runs[0]["before"][half]:
                    for meth in runs[0]["before"][half][tag]:
                        b = [np.mean([r["before"][half][tag][meth][m] for r in runs]) for m in metrics]
                        a = [np.mean([r["after"][half][tag][meth][m] for r in runs]) for m in metrics]
                        out.append(f"| {reward} | A reworded ('{tag}') | {meth} | "
                                   + " | ".join(f"{x:.3f} → {y:.3f}" for x, y in zip(b, a)) + " |")
                continue
            for meth in runs[0]["before"][half]:
                b = [np.mean([r["before"][half][meth][m] for r in runs]) for m in metrics]
                a = [np.mean([r["after"][half][meth][m] for r in runs]) for m in metrics]
                out.append(f"| {reward} | {half} | {meth} | "
                           + " | ".join(f"{x:.3f} → {y:.3f}" for x, y in zip(b, a)) + " |")
        e = {k: np.mean([r["learning"][k] for r in runs]) for k in runs[0]["learning"]}
        err_rows.append(f"| {reward} | {e['n_plus']:.0f} | {e['wrong_plus']:.0f} ({e['wrong_plus_rate']:.1%}) | "
                        f"{e['n_minus']:.0f} | {e['wrong_minus']:.0f} ({e['wrong_minus_rate']:.1%}) | "
                        f"{e['synapses_changed']:.0f} |")
    wg = L["runs"][0].get("word_gain"), L["runs"][0].get("eta")
    if wg[0] is None:                          # first run, before learning was tuned
        out.append("\nSettings: word gain 1.0, eta 0.5 (draft defaults, NOT tuned).\n")
    else:
        out.append(f"\nSettings: word gain {wg[0]}, eta {wg[1]}.\n")
    out += ["\nReward errors (per seed, mean):\n",
            "| reward | +1 given | +1 on non-evidence | −1 given | −1 on evidence | synapse updates |",
            "|---|---|---|---|---|---|"] + err_rows
    return "\n".join(out) + "\n"


def settings_table():
    out = ["| dataset / setting | n_pop | pop_k | group_norm | gains entity / concept / population | "
           "theta | BM25 k1, b | RRF weight of SNN |", "|---|---|---|---|---|---|---|---|"]
    for name in ("limit_small", "locomo", "limit"):
        p = f"tuning/{name}.json"
        if not os.path.exists(p):
            continue
        for s, t in json.load(open(p)).items():
            g = t["gains"]
            out.append(f"| {name} / {s} | {t['n_pop']} | {t['pop_k']} | {t['group_norm']} | "
                       f"{g['entity']} / {g['concept']} / {g['population']} | {t['theta']} | "
                       f"{t['bm25_k1']}, {t['bm25_b']} | {t['rrf_weights']['snn']} |")
    return "\n".join(out) + "\n"


def main():
    os.makedirs("docs", exist_ok=True)
    parts = ["# Generated tables (python -m hybrid_memory.make_tables)\n", "## Tuned settings\n", settings_table()]
    for name, metrics, settings in (("limit_small", ["recall@2", "recall@10", "recall@100"], ["limit"]),
                                    ("limit", ["recall@2", "recall@10", "recall@100"], ["limit"]),
                                    ("locomo", ["hit@1", "recall@5", "recall@10"], ["per_conversation", "pooled"])):
        p = f"results/{name}_results.json"
        if not os.path.exists(p):
            continue
        res = json.load(open(p))
        parts.append(f"## {name}\n")
        for s in settings:
            parts.append(results_table(res, "report", s, metrics, f"{name} / {s}, REPORT questions"))
            parts.append(results_table(res, "tune", s, metrics, f"{name} / {s}, tuning questions (for comparison)"))
            if name == "locomo":
                parts.append(tpam_reference(s))
        parts.append("### Paired tests (report questions)\n")
        parts.append(tests_table(f"results/{name}_perq_tests.json"))
        for lp in sorted(f for f in os.listdir("results") if f.startswith(f"{name}_learning")):
            parts.append(f"### Learning: {lp}\n")
            parts.append(learning_table(f"results/{lp}", metrics))
    open("docs/HYBRID_TABLES.md", "w", encoding="utf-8").write("\n".join(parts))
    print("wrote docs/HYBRID_TABLES.md")


if __name__ == "__main__":
    main()
