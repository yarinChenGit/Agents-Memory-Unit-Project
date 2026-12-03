"""Stage 3 check: the SNN at its default settings (untuned).

    python -m hybrid_memory.stage3_check
"""
import json, time
import numpy as np

from .snn_memory import FeatureSNNMemory

ABLATIONS = {"all": None, "population": ("population",), "population+concept": ("population", "concept"),
             "entity": ("entity",), "entity+word": ("entity", "word")}


def load_work(work):
    chunks = json.load(open(f"{work}/chunks.json", encoding="utf-8"))
    qs = json.load(open(f"{work}/questions.json", encoding="utf-8"))
    E = np.fromfile(f"{work}/emb.f32", dtype=np.float32).reshape(len(chunks) + len(qs), -1)
    return chunks, qs, E[:len(chunks)], E[len(chunks):]


def recall(ranked, gold, k):
    return len(gold & set(ranked[:k])) / len(gold)


def run(work, conv=None, ks=(2, 10, 100), n_q=None, seed=0):
    chunks, qs, X, Q = load_work(work)
    ci = [i for i, c in enumerate(chunks) if conv is None or c["conv"] == conv]
    qi = [i for i, q in enumerate(qs) if conv is None or q["conv"] == conv][:n_q]
    key = {(chunks[i]["conv"], chunks[i]["dia_id"]): i for i in ci}
    gold = {i: {key[(qs[i]["conv"], d)] for d in qs[i]["evidence"] if (qs[i]["conv"], d) in key} for i in qi}
    qi = [i for i in qi if gold[i]]
    t0 = time.time()
    m = FeatureSNNMemory(X.shape[1], seed=seed)
    m.add(ci, [chunks[i]["text"] for i in ci], X[ci])
    m._compile()
    print(f"\n{work}{'' if conv is None else f' conversation {conv + 1}'}: {len(ci)} chunks, "
          f"{len(qi)} questions, build {time.time() - t0:.1f}s, "
          f"{len(m.entity_index)} entity neurons, {len(m.concepts)} concepts")
    for name, groups in ABLATIONS.items():
        t0 = time.time()
        res = {k: [] for k in ks}
        n_fired = []
        for i in qi:
            r = [c for c, _ in m.retrieve(qs[i]["question"], Q[i], top_k=max(ks), groups=groups)]
            n_fired.append(len(r))
            for k in ks:
                res[k].append(recall(r, gold[i], k))
        dt = (time.time() - t0) / len(qi) * 1000
        print(f"  SNN {name:20s} " + "  ".join(f"R@{k} {np.mean(v):.3f}" for k, v in res.items())
              + f"   (fired: median {int(np.median(n_fired))} of {max(ks)}; {dt:.1f} ms/q)")
    return m, chunks, qs, Q, qi


def lif_checks(m, qs, Q, qi, n=300, top_k=50):
    """Euler simulation == analytic order; analytic order == raw-current order."""
    same_euler, same_raw, t_sim = 0, 0, 0.0
    for i in qi[:n]:
        a = [c for c, _ in m.retrieve(qs[i]["question"], Q[i], top_k=top_k)]
        t0 = time.time()
        e = [c for c, _ in m.simulate_lif(qs[i]["question"], Q[i], top_k=top_k)]
        t_sim += time.time() - t0
        I = m.input_current(m.encode_query(qs[i]["question"], Q[i]))
        fire = np.flatnonzero(m.normalised_current(I) > m.theta)
        raw = fire[np.lexsort((fire, -I[fire]))][:top_k].tolist()
        same_euler += a == e
        same_raw += a == raw
    k = min(n, len(qi))
    print(f"  LIF: Euler (dt = 1 ms) order == analytic order for {same_euler}/{k} questions "
          f"({t_sim / k * 1000:.0f} ms/q); analytic order == raw-current order for {same_raw}/{k}")


def main():
    m, chunks, qs, Q, qi = run("work_limit_small")
    lif_checks(m, qs, Q, qi)
    # deleted chunks never fire
    dead = list(range(0, 46, 3))
    m.silence(dead)
    hits = sum(c in dead for i in qi for c, _ in m.retrieve(qs[i]["question"], Q[i], top_k=46))
    print(f"  silenced {len(dead)} chunks: they appear {hits} times in 1,000 full rankings")
    m, chunks, qs, Q, qi = run("work", conv=0, ks=(1, 5, 10))
    lif_checks(m, qs, Q, qi)


if __name__ == "__main__":
    main()
