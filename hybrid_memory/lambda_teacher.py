"""
Lambda (one A10, 24 GB): score the teacher candidates, resumable.
Needs only this folder and the pinned packages of requirements.txt.

    python lambda_teacher.py pilot OUT                       # checks + speed -> time and cost
    python lambda_teacher.py run OUT --stage 1               # all four models
    python lambda_teacher.py run OUT --stage 2 --models KEY  # one model, only after approval

Raw score = log-odds of "yes" against "no" at the answer position. For the
rerankers this is the value the model cards print; the judge sums the cases
(Yes/yes, No/no). The last layer is recomputed in fp32: bf16 logits come in
steps of up to 0.125, which would create ties.
Only pairs of exactly equal token length share a batch, so there is no padding.
Every part file stores the sha256 of the texts, the pairs and its own token
ids, plus model, revision and precision. A part that does not match stops the run.
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PINS = {"transformers": "5.22.2", "tokenizers": "0.23.3", "huggingface_hub": "2.8.0", "accelerate": "1.12.0", "bitsandbytes": "0.49.2"}
PART, BUDGET, USD_PER_H = 1024, 8192, 1.29          # pairs per part, tokens per batch, A10 price on lambda.ai

SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct '
          'provided. Note that the answer can only be "yes" or "no".')
PREFIX = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
JUDGE = ("Below is a question about a long conversation between two people, and one chunk (one message) of that conversation.\n\n"
         "Question: {q}\n\nChunk: {d}\n\nDoes this chunk help answer the question? Answer with only Yes or No.")

CAPITAL = "What is the capital of China?"
BEIJING = "The capital of China is Beijing."
GRAVITY = ("Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is "
           "responsible for the movement of planets around the sun.")
QWEN_DOCS = [(CAPITAL, BEIJING), (CAPITAL, GRAVITY)]
MEM_DOCS = [(CAPITAL, BEIJING), (CAPITAL, "Beijing has been the capital of various Chinese dynasties."),
            (CAPITAL, "Python is a popular programming language.")]
# card = (pairs, scores printed on the model card); the judge's card has no yes/no example, so only signs are checked
MODELS = {
    "mem4b": dict(repo="IAAR-Shanghai/MemReranker-4B", rev="22890bb4adff85b83b2181ed91e940ffb5a4ec45", kind="rerank",
                  dtype="float32", card=(MEM_DOCS, [2.969, 1.328, -3.141])),
    "qwen4b": dict(repo="Qwen/Qwen3-Reranker-4B", rev="22e683669bc0f0bd69640a1354a6d0aebcfeede5", kind="rerank",
                   dtype="float32", card=(QWEN_DOCS, [6.4375, -14.375])),
    "qwen8b": dict(repo="Qwen/Qwen3-Reranker-8B", rev="77d193c791ed757ca307ee72715aa132723da912", kind="rerank",
                   dtype="bfloat16", card=(QWEN_DOCS, [5.0625, -14.25])),
    "gemma12b": dict(repo="google/gemma-4-12B-it", rev="43c9d014b231474fa7212dbb48a762566c2b255d", kind="judge",
                     dtype="int8", card=(QWEN_DOCS, [1, -1])),
}
CARD_TOL, MASS_MIN = 0.5, 0.9


def sha(b):
    return hashlib.sha256(b).hexdigest()


def ids_sha(ids):
    return sha(b"".join(np.asarray([len(x), *x], np.int64).tobytes() for x in ids))


class Data:
    def __init__(self, here=HERE):
        raw = open(f"{here}/texts.json", "rb").read()
        t = json.loads(raw)
        z = np.load(f"{here}/pairs.npz")
        self.q, self.c, self.stage = z["q"], z["c"], z["stage"]
        self.questions, self.chunks = t["questions"], t["chunks"]
        self.texts_sha = sha(raw)
        self.pairs_sha = sha(np.stack([self.q, self.c, self.stage]).astype(np.int64).tobytes())
        want = json.load(open(f"{here}/manifest.json"))
        assert (self.texts_sha, self.pairs_sha) == (want["texts_sha"], want["pairs_sha"]), "texts or pairs changed since export"

    def pairs(self, idx):
        return [(self.questions[str(self.q[i])], self.chunks[str(self.c[i])]) for i in idx]


class Scorer:
    def __init__(self, key, dtype=None):
        import torch
        from transformers import AutoTokenizer
        m = MODELS[key]
        self.torch, self.key, self.kind, self.dtype, self.budget = torch, key, m["kind"], dtype or m["dtype"], BUDGET
        self.tok = AutoTokenizer.from_pretrained(m["repo"], revision=m["rev"])
        self.model = self.load(m).eval()
        cfg = self.model.config.get_text_config()
        self.cap = getattr(cfg, "final_logit_softcapping", None)
        if self.kind == "rerank":        # transformers 4 silently reads 10,000 from MemReranker's config
            theta = (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta")
            assert theta == 1_000_000, f"{key}: rope_theta is {theta}, expected 1,000,000"
        self.setup()

    def load(self, m):
        from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, BitsAndBytesConfig
        cls = AutoModelForMultimodalLM if self.kind == "judge" else AutoModelForCausalLM
        kw = dict(quantization_config=BitsAndBytesConfig(load_in_8bit=True), dtype=self.torch.bfloat16) if self.dtype == "int8" \
            else dict(dtype=getattr(self.torch, self.dtype))
        return cls.from_pretrained(m["repo"], revision=m["rev"], device_map={"": 0}, **kw)

    def setup(self):
        one = lambda w: self.tok.encode(w, add_special_tokens=False)
        yes, no = (["yes"], ["no"]) if self.kind == "rerank" else (["Yes", "yes"], ["No", "no"])
        assert all(len(one(w)) == 1 for w in yes + no)
        self.ans = [one(w)[0] for w in yes + no]
        if self.kind == "rerank":
            assert self.ans == [9693, 2152], self.ans                # ids given by the cards
            self.pre, self.suf = one(PREFIX), one(SUFFIX)
        head = self.model.get_output_embeddings()
        self.W = head.weight[self.ans].detach().float()
        assert getattr(head, "bias", None) is None
        head.register_forward_pre_hook(lambda mod, a: setattr(self, "h", a[0].detach()))

    def ids(self, pairs):
        if self.kind == "rerank":
            body = self.tok([f"<Instruct>: {INSTRUCTION}\n<Query>: {q}\n<Document>: {d}" for q, d in pairs],
                            add_special_tokens=False)["input_ids"]
            out = [self.pre + b + self.suf for b in body]
        else:                                                       # the card's own template, thinking off
            msg = [[{"role": "user", "content": JUDGE.format(q=q, d=d)}] for q, d in pairs]
            out = self.tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                                               return_dict=True)["input_ids"]
        assert max(map(len, out)) < 8192
        return out

    def batch(self, ids):
        torch = self.torch
        x = torch.tensor(ids, device=self.model.device)
        lg = self.model(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=1, use_cache=False).logits[:, -1].float()
        a = self.h[:, -1].float() @ self.W.T
        if self.cap:
            a = self.cap * torch.tanh(a / self.cap)
        k = a.shape[1] // 2
        z = torch.logsumexp(a[:, :k], 1) - torch.logsumexp(a[:, k:], 1)
        mass = lg.softmax(-1)[:, self.ans].sum(-1)
        b = lg[:, self.ans]
        self.head_diff = max(getattr(self, "head_diff", 0.0), float((a - b).abs().max()))
        return z.cpu().numpy(), mass.cpu().numpy()

    def score(self, ids):
        torch = self.torch
        z, mass = np.zeros(len(ids), np.float32), np.zeros(len(ids), np.float32)
        groups = {}
        for i, x in enumerate(ids):
            groups.setdefault(len(x), []).append(i)
        with torch.inference_mode():
            for n, g in sorted(groups.items()):
                s = 0
                while s < len(g):
                    sel = g[s:s + max(1, self.budget // n)]
                    try:
                        z[sel], mass[sel] = self.batch([ids[i] for i in sel])
                    except torch.cuda.OutOfMemoryError:
                        if len(sel) == 1:
                            raise
                        self.budget //= 2
                        torch.cuda.empty_cache()
                        print(f"  out of memory: tokens per batch now {self.budget}", flush=True)
                        continue
                    s += len(sel)
        assert np.isfinite(z).all(), "NaN or inf in the scores"
        return z, mass


def check(sc, data):
    """the model card's example, the last-layer recomputation, and (judge) that the answer really is yes/no"""
    pairs, want = MODELS[sc.key]["card"]
    got, mass = sc.score(sc.ids(pairs))
    print(f"{sc.key}: card example, got {np.round(got, 3).tolist()}, card {want}", flush=True)
    if sc.kind == "rerank":
        d = float(np.abs(got - np.array(want)).max())
        assert d <= CARD_TOL, f"{sc.key}: differs from its card by {d:.2f}: STOP and report"
        rep = {"card_max_diff": d}
    else:
        assert all(np.sign(got) == np.array(want)), "judge: wrong sign on the simple example: STOP and report"
        idx = np.random.default_rng(2).choice(np.flatnonzero(data.stage == 1), 200, replace=False)
        m = float(np.median(sc.score(sc.ids(data.pairs(idx)))[1]))
        assert m >= MASS_MIN, f"judge: yes/no get only {m:.2f} of the probability: STOP and report"
        rep = {"median_yes_no_mass": m}
        print(f"{sc.key}: median probability on yes/no {m:.3f}", flush=True)
    assert sc.head_diff < 0.5, f"last-layer recomputation differs by {sc.head_diff:.2f}: STOP and report"
    return {**rep, "card_scores": got.tolist(), "head_max_diff": sc.head_diff}


def free():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def report(out, key, **kw):
    f = f"{out}/report.json"
    r = json.load(open(f)) if os.path.exists(f) else {}
    r.setdefault(key, {}).update(kw)
    json.dump(r, open(f + ".tmp", "w"), indent=1)
    os.replace(f + ".tmp", f)


def pilot(out, keys, data):
    import torch
    total, rows = {1: 0.0, 2: {}}, []
    for key in keys:
        t = time.time(); sc = Scorer(key); load = time.time() - t
        rep = check(sc, data)
        ids = sc.ids(data.pairs(range(len(data.q))))
        L = np.array([len(x) for x in ids])
        order = np.argsort(L, kind="stable")
        sel = np.concatenate([order[s:s + 48] for s in np.linspace(0, len(order) - 48, 8).astype(int)])
        sample = [ids[i] for i in sel]
        sc.score(sample[:48])
        t = time.time(); z, _ = sc.score(sample); rate = L[sel].sum() / (time.time() - t)
        est = {s: float(L[data.stage == s].sum() / rate) for s in (1, 2)}
        rep.update(load_s=load, tokens_per_s=float(rate), stage1_min=est[1] / 60, stage2_min=est[2] / 60,
                   peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        if sc.dtype == "float32":        # how much would bf16 change? (the 8B can only run in bf16)
            sc.model = None; del sc; free()
            sc = Scorer(key, "bfloat16")
            rep["bf16_vs_fp32_max_diff"] = float(np.abs(sc.score(sample)[0] - z).max())
        report(out, key, pilot=rep)
        total[1] += est[1] + load; total[2][key] = est[2] + load
        rows.append(f"{key:9s} load {load / 60:4.1f} min | stage 1 {est[1] / 60:5.1f} min, ${est[1] / 3600 * USD_PER_H:.2f} | "
                    f"stage 2 {est[2] / 60:5.1f} min, ${est[2] / 3600 * USD_PER_H:.2f} | peak {rep['peak_gib']:.1f} GiB"
                    + (f" | bf16 vs fp32 max diff {rep['bf16_vs_fp32_max_diff']:.3f}" if "bf16_vs_fp32_max_diff" in rep else ""))
        print(rows[-1], flush=True)
        sc.model = None; del sc; free(); torch.cuda.reset_peak_memory_stats()
    print("\nPILOT SUMMARY\n" + "\n".join(rows))
    print(f"STAGE 1, all listed models, loading included: about {total[1] / 60:.0f} min, ${total[1] / 3600 * USD_PER_H:.2f}")


def run(out, keys, stage, data):
    import torch
    idx = np.flatnonzero(data.stage == stage)
    for key in keys:
        final = f"{out}/scores_{key}_s{stage}.npz"
        ident = dict(texts_sha=data.texts_sha, pairs_sha=data.pairs_sha, repo=MODELS[key]["repo"], rev=MODELS[key]["rev"],
                     dtype=MODELS[key]["dtype"], stage=stage, n_pairs=len(idx), part_size=PART)
        if os.path.exists(final):
            got = json.loads(str(np.load(final)["meta"]))
            assert {k: got.get(k) for k in ident} == ident, f"{final} was made from other texts or another model: STOP"
            print(f"{key}: stage {stage} done already", flush=True)
            continue
        sc = Scorer(key)
        rep = check(sc, data)
        ids = sc.ids(data.pairs(idx))
        order = np.argsort([len(x) for x in ids], kind="stable")
        parts = [order[i:i + PART] for i in range(0, len(order), PART)]
        tokens = [sum(len(ids[i]) for i in p) for p in parts]
        t0, done, files = time.time(), 0, []
        for n, p in enumerate(parts):
            pf = f"{out}/part_{key}_s{stage}_{n:03d}.npz"
            files.append(pf)
            sel = [ids[i] for i in p]
            meta = {**ident, "part": n, "prompt_sha": ids_sha(sel)}
            if os.path.exists(pf):
                assert json.loads(str(np.load(pf)["meta"])) == meta, f"{pf} was made from other texts or another model: STOP"
                continue
            z, mass = sc.score(sel)
            np.savez(pf + ".tmp.npz", q=data.q[idx[p]], c=data.c[idx[p]], s=z, mass=mass, meta=json.dumps(meta))
            os.replace(pf + ".tmp.npz", pf)
            done += tokens[n]
            rate = done / (time.time() - t0)
            print(f"  {key} stage {stage} part {n + 1}/{len(parts)}  eta {sum(tokens[n + 1:]) / rate / 60:.0f} min", flush=True)
        P = [np.load(f) for f in files]
        shas = [json.loads(str(x["meta"]))["prompt_sha"] for x in P]
        np.savez(final + ".tmp.npz", **{k: np.concatenate([x[k] for x in P]) for k in ("q", "c", "s", "mass")},
                 meta=json.dumps({**ident, "prompt_shas": shas}))
        os.replace(final + ".tmp.npz", final)
        report(out, key, **{f"stage{stage}": {**rep, "minutes": (time.time() - t0) / 60, "gpu": torch.cuda.get_device_name(0),
                                              "torch": torch.__version__, "token_budget": sc.budget, **ident}})
        print(f"{key}: stage {stage}, {len(idx):,} pairs done", flush=True)
        sc.model = None; del sc; free()
    print("ALL DONE. Download the results, then TERMINATE the instance.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "run"]); ap.add_argument("out")
    ap.add_argument("--stage", type=int, choices=[1, 2]); ap.add_argument("--models", nargs="+", choices=list(MODELS))
    a = ap.parse_args()
    import importlib
    for m, v in PINS.items():
        got = importlib.import_module(m).__version__
        assert got == v, f"{m} is {got}, expected {v}"
    import torch
    assert torch.cuda.is_available(), "no GPU visible"
    os.makedirs(a.out, exist_ok=True)
    data = Data()
    if a.cmd == "pilot":
        return pilot(a.out, a.models or list(MODELS), data)
    assert a.stage, "give --stage 1 or --stage 2"
    assert a.stage == 1 or (a.models and len(a.models) == 1), "stage 2 takes exactly one model: --models KEY"
    run(a.out, a.models or list(MODELS), a.stage, data)


if __name__ == "__main__":
    main()
