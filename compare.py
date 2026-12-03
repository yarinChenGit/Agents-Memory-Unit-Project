"""
Is method A really better than method B? Compares two retrieval methods
question by question, using the per-question file the benchmark writes.

Usage:
  python compare.py work                      newest work/locomo_perq_*.csv, default pair
  python compare.py work "METHOD A" "METHOD B"
  python compare.py work/locomo_perq_X.csv "METHOD A" "METHOD B"
  python compare.py work list                 show the method names in the file
  python compare.py work best                 compare the main TPAM pipeline in the
                                              file (largest network) with the cosine one

For each metric it prints the mean of A and B, the difference A - B, a 95%
confidence interval for the difference (paired bootstrap over questions,
10,000 resamples) and a p-value (paired sign-flip permutation test). For hit@1
it also runs McNemar's exact test. If the interval contains 0, the two methods
are tied as far as this data can tell.

When a method was run with several seeds, each question's value is its average
over the seeds; McNemar's test uses the first seed.

Limits: questions are treated as independent draws, although questions about
the same conversation are related, so the intervals are somewhat too narrow.
"""
import csv, glob, os, sys
import numpy as np
from scipy.stats import binomtest

DEFAULT_A = "HYBRID TPAM N=8000 links + TF-IDF + rerank"
DEFAULT_B = "HYBRID cosine + TF-IDF + rerank"
METRICS = ("hit@1", "recall@5", "recall@10")
TUNING_CONVS = 3
N_RESAMPLES = 10_000


def load(path):
    """setting -> method -> seed -> {question: (conv, metrics...)}"""
    data = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = data.setdefault(r["setting"], {}).setdefault(r["method"], {})
            d.setdefault(int(r["seed"]), {})[int(r["q"])] = (
                int(r["conv"]), *(float(r[m]) for m in METRICS))
    return data


def per_question(seeds, questions, col):
    """Average over seeds, one value per question."""
    return np.mean([[s[q][col] for q in questions] for s in seeds.values()], axis=0)


def paired_stats(a, b, rng):
    d = a - b
    n = len(d)
    boot = d[rng.integers(0, n, size=(N_RESAMPLES, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    flips = rng.choice([-1.0, 1.0], size=(N_RESAMPLES, n))
    p = (np.sum(np.abs((flips * d).mean(axis=1)) >= abs(d.mean()) - 1e-15) + 1) / (N_RESAMPLES + 1)
    return d.mean(), lo, hi, p


def mcnemar(a, b):
    """Exact McNemar test on two yes/no outcomes per question."""
    only_a = int(np.sum((a == 1) & (b == 0)))
    only_b = int(np.sum((a == 0) & (b == 1)))
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


def compare(data, name_a, name_b):
    rng = np.random.default_rng(0)
    for setting, methods in data.items():
        if name_a not in methods or name_b not in methods:
            missing = [n for n in (name_a, name_b) if n not in methods]
            print(f"\n{setting}: not in this file: {missing}. Run with 'list' to see the names.")
            continue
        A, B = methods[name_a], methods[name_b]
        first_a, first_b = A[min(A)], B[min(B)]
        common = sorted(set(first_a) & set(first_b))
        conv = np.array([first_a[q][0] for q in common])
        print(f"\n=== {setting.replace('_', ' ').upper()} ===")
        print(f"A = {name_a}  ({len(A)} seed{'s' if len(A) > 1 else ''})")
        print(f"B = {name_b}  ({len(B)} seed{'s' if len(B) > 1 else ''})")
        subsets = [("all 10 conversations", np.ones(len(common), bool)),
                   (f"held out: conversations {TUNING_CONVS + 1}-10", conv >= TUNING_CONVS),
                   (f"tuning: conversations 1-{TUNING_CONVS}", conv < TUNING_CONVS)]
        for label, mask in subsets:
            if not mask.any():
                continue
            print(f"\n  {label} ({int(mask.sum())} questions)")
            print(f"  {'metric':10s} {'A':>7s} {'B':>7s} {'A - B':>8s}   {'95% interval':>18s} "
                  f"{'p':>7s}   verdict")
            for col, metric in enumerate(METRICS, start=1):
                a = per_question(A, common, col)[mask]
                b = per_question(B, common, col)[mask]
                diff, lo, hi, p = paired_stats(a, b, rng)
                verdict = ("A is better" if lo > 0 else "B is better" if hi < 0
                           else "tie (within the noise)")
                print(f"  {metric:10s} {a.mean():7.3f} {b.mean():7.3f} {diff:+8.3f}   "
                      f"[{lo:+.3f}, {hi:+.3f}] {p:7.3f}   {verdict}")
            a1 = np.array([first_a[q][1] for q in common])[mask]
            b1 = np.array([first_b[q][1] for q in common])[mask]
            only_a, only_b, p = mcnemar(a1, b1)
            print(f"  McNemar on hit@1: only A right on {only_a} questions, only B right on "
                  f"{only_b}, p = {p:.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path = sys.argv[1]
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "locomo_perq_*.csv")), key=os.path.getmtime)
        if not files:
            sys.exit(f"no locomo_perq_*.csv in {path}; run the benchmark first")
        path = files[-1]
    print(f"reading {path}")
    data = load(path)
    args = sys.argv[2:]
    if args[:1] == ["best"]:
        import re
        for setting, methods in data.items():
            tp = [m for m in methods if re.match(r"HYBRID TPAM N=\d+ (links|dense) \+ TF-IDF \+ rerank$", m)]
            if tp:
                best = max(tp, key=lambda m: (int(re.search(r"N=(\d+)", m).group(1)), "links" in m))
                compare({setting: methods}, best, DEFAULT_B)
    elif args[:1] == ["list"]:
        for setting, methods in data.items():
            print(f"\n{setting}:")
            for name, seeds in methods.items():
                print(f"  {name}   ({len(seeds)} seed{'s' if len(seeds) > 1 else ''})")
    else:
        compare(data, args[0] if len(args) > 0 else DEFAULT_A,
                args[1] if len(args) > 1 else DEFAULT_B)
