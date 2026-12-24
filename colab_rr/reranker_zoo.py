"""
Every reranker candidate behind one interface, exactly as its model card uses it.

    Scorer(key).score([(query, doc), ...]) -> np.float32 raw scores

The raw score is the model's own logit before the card's final squashing:
  cross-encoders : the single classification logit (the cards apply a sigmoid
                   on top, which keeps the order);
  Qwen3 / Yuanbao: the log-odds z = logit("yes") - logit("no"); the card's
                   score p(yes) = softmax([no, yes])[1] = sigmoid(z).
So for every model the card's score is sigmoid(raw) (`card_score`), and the
raw value never saturates, so near-certain pairs keep their order.

This file needs only numpy, torch and transformers (optimum/onnxruntime only
for the ONNX backends), so the same file runs on Colab and on the laptop.
Revisions are pinned. Each model has its own cache file
(<work>/rr_cache_<key>.npz), never shared with another model or with the old
MiniLM cache files.
"""
from __future__ import annotations

import os
import time

import numpy as np

QWEN_SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct '
               'provided. Note that the answer can only be "yes" or "no".')
QWEN_PREFIX = f"<|im_start|>system\n{QWEN_SYSTEM}<|im_end|>\n<|im_start|>user\n"
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"   # both cards' default

MODELS = {
    # key        repo, pinned revision, kind, max_length (from the card), licence
    "minilm6":   ("cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a", "ce", 512, "apache-2.0"),
    "minilm12":  ("cross-encoder/ms-marco-MiniLM-L-12-v2", "7b0235231ca2674cb8ca8f022859a6eba2b1c968", "ce", 512, "apache-2.0"),
    "gte_mb":    ("Alibaba-NLP/gte-reranker-modernbert-base", "f7481e6055501a30fb19d090657df9ec1f79ab2c", "ce", 512, "apache-2.0"),
    "bge_base":  ("BAAI/bge-reranker-base", "2cfc18c9415c912f9d8155881c133215df768a70", "ce", 512, "mit"),
    "mxbai_xs":  ("mixedbread-ai/mxbai-rerank-xsmall-v1", "b5c6e9da73abc3711f593f705371cdbe9e0fe422", "ce", 512, "apache-2.0"),
    "jina_v2":   ("jinaai/jina-reranker-v2-base-multilingual", "9cfeff2df7d40d1b78e75e5e9cebec92a99813c9", "jina", 1024, "cc-by-nc-4.0"),
    "qwen06":    ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473", "qwen", 8192, "apache-2.0"),
    "yuanbao06": ("Yuanbao-Search/Yuanbao-Reranker-0.6B", "67ca28e610fd09986bd572cdf70b880e412a0be3", "yuanbao", 8192, "apache-2.0"),
    "qwen4b":    ("Qwen/Qwen3-Reranker-4B", "22e683669bc0f0bd69640a1354a6d0aebcfeede5", "qwen", 8192, "apache-2.0"),
}
LAPTOP = [k for k in MODELS if k != "qwen4b"]          # the 4B is a Colab-only reference
TEACHERS = ["qwen06", "yuanbao06", "qwen4b"]
ONNX_DIR = os.path.expanduser("~/.cache/memunit_onnx")


def card_score(raw):
    return 1.0 / (1.0 + np.exp(-np.asarray(raw, dtype=np.float64)))


class Scorer:
    """backend: 'torch' (dtype float32 / float16), 'torch_int8' (dynamic int8
    Linear layers, CPU), 'onnx' or 'onnx_int8' (cross-encoders only, CPU)."""

    def __init__(self, key, dtype="float32", device=None, backend="torch", batch_size=16, threads=None):
        import torch
        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        self.key, self.backend, self.batch_size = key, backend, batch_size
        self.repo, self.rev, self.kind, self.max_length, _ = MODELS[key]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.truncated = 0
        from transformers import AutoTokenizer
        if self.kind in ("qwen", "yuanbao"):
            self.tok = AutoTokenizer.from_pretrained(self.repo, revision=self.rev, padding_side="left")
            if self.tok.pad_token_id is None:
                self.tok.pad_token = self.tok.eos_token
            if self.kind == "qwen":                       # Qwen3 card
                self.yes = self.tok.convert_tokens_to_ids("yes")
                self.no = self.tok.convert_tokens_to_ids("no")
            else:                                         # Yuanbao card
                self.yes = self.tok.encode("yes", add_special_tokens=False)[0]
                self.no = self.tok.encode("no", add_special_tokens=False)[0]
            self.prefix_ids = self.tok.encode(QWEN_PREFIX, add_special_tokens=False)
            self.suffix_ids = self.tok.encode(QWEN_SUFFIX, add_special_tokens=False)
        else:
            self.tok = AutoTokenizer.from_pretrained(self.repo, revision=self.rev)
        self.model = self._load()

    # ----------------------------------------------------------------- loading
    def _load(self):
        torch = self.torch
        if self.backend.startswith("onnx"):
            assert self.kind in ("ce", "jina"), "ONNX backends are for the cross-encoders"
            return self._load_onnx()
        if self.kind in ("qwen", "yuanbao"):
            from transformers import AutoModelForCausalLM
            m = AutoModelForCausalLM.from_pretrained(self.repo, revision=self.rev, torch_dtype=getattr(torch, self.dtype))
        else:
            from transformers import AutoModelForSequenceClassification
            kw = dict(trust_remote_code=True, use_flash_attn=False) if self.kind == "jina" else {}
            if self.kind == "jina":   # jina's remote config does hasattr(torch, dtype): load fp32, cast after
                m = AutoModelForSequenceClassification.from_pretrained(self.repo, revision=self.rev, **kw)
                m = m.to(getattr(torch, self.dtype))
            else:
                m = AutoModelForSequenceClassification.from_pretrained(self.repo, revision=self.rev,
                                                                       torch_dtype=getattr(torch, self.dtype))
        m = m.eval()
        if self.backend == "torch_int8":
            assert self.device == "cpu" and self.dtype == "float32"
            m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
        return m.to(self.device)

    def _load_onnx(self):
        from optimum.onnxruntime import ORTModelForSequenceClassification
        base = os.path.join(ONNX_DIR, self.key, "fp32")
        if not os.path.exists(os.path.join(base, "model.onnx")):
            kw = dict(trust_remote_code=True) if self.kind == "jina" else {}
            m = ORTModelForSequenceClassification.from_pretrained(self.repo, revision=self.rev, export=True, **kw)
            m.save_pretrained(base)
        if self.backend == "onnx":
            return ORTModelForSequenceClassification.from_pretrained(base)
        q = os.path.join(ONNX_DIR, self.key, "int8")
        if not os.path.exists(q):
            from optimum.onnxruntime import ORTQuantizer
            from optimum.onnxruntime.configuration import AutoQuantizationConfig
            qz = ORTQuantizer.from_pretrained(base)
            qz.quantize(save_dir=q, quantization_config=AutoQuantizationConfig.avx2(is_static=False, per_channel=True))
        f = [x for x in os.listdir(q) if x.endswith(".onnx")][0]
        return ORTModelForSequenceClassification.from_pretrained(q, file_name=f)

    # ----------------------------------------------------------------- scoring
    def _decoder_ids(self, pairs):
        out = []
        for qy, d in pairs:
            if self.kind == "qwen":                       # Qwen3 card: single newlines, truncate the body
                body = self.tok("<Instruct>: {i}\n<Query>: {q}\n<Document>: {d}".format(i=INSTRUCTION, q=qy, d=d),
                                add_special_tokens=False)["input_ids"]
                lim = self.max_length - len(self.prefix_ids) - len(self.suffix_ids)
                if len(body) > lim:
                    self.truncated += 1
                    body = body[:lim]
                out.append(self.prefix_ids + body + self.suffix_ids)
            else:                                         # Yuanbao card: blank lines, truncate prefix+content
                body = self.tok.encode(QWEN_PREFIX + f"<Instruct>: {INSTRUCTION}\n\n<Query>: {qy}\n\n<Document>: {d}",
                                       add_special_tokens=False)
                if len(body) > self.max_length:
                    self.truncated += 1
                    body = body[:self.max_length]
                out.append(body + self.suffix_ids)
        return out

    def _lengths(self, pairs):
        if self.kind in ("qwen", "yuanbao"):
            return None
        enc = self.tok([p[0] for p in pairs], [p[1] for p in pairs], truncation=False)["input_ids"]
        lens = [len(x) for x in enc]
        self.truncated += sum(n > self.max_length for n in lens)
        return lens

    def score(self, pairs):
        torch = self.torch
        pairs = list(pairs)
        if self.kind in ("qwen", "yuanbao"):
            ids = self._decoder_ids(pairs)
            lens = [len(x) for x in ids]
        else:
            ids, lens = None, self._lengths(pairs)
        order = np.argsort(lens, kind="stable")           # length-sorted batches: little padding
        z = np.zeros(len(pairs), np.float32)
        with torch.inference_mode():
            for s in range(0, len(pairs), self.batch_size):
                sel = order[s:s + self.batch_size]
                if ids is not None:
                    b = self.tok.pad({"input_ids": [ids[j] for j in sel]}, padding=True, return_tensors="pt")
                    b = {k: v.to(self.device) for k, v in b.items()}
                    kw = {}
                    if self.kind == "yuanbao":            # Yuanbao card: explicit positions under padding
                        m = b["attention_mask"]
                        kw["position_ids"] = (m.long().cumsum(-1) - 1).masked_fill(m == 0, 0)
                        kw["use_cache"] = False
                    # left padding: -1 is every pair's last real token; logits_to_keep=1 = LM head only there
                    lg = self.model(**b, logits_to_keep=1, **kw).logits[:, -1, :].float()
                    z[sel] = (lg[:, self.yes] - lg[:, self.no]).cpu().numpy()
                else:
                    b = self.tok([pairs[j][0] for j in sel], [pairs[j][1] for j in sel], padding=True,
                                 truncation=True, max_length=self.max_length, return_tensors="pt")
                    if not self.backend.startswith("onnx"):
                        b = {k: v.to(self.device) for k, v in b.items()}
                    out = self.model(**b).logits
                    out = out if isinstance(out, torch.Tensor) else torch.as_tensor(out)
                    z[sel] = out.float().view(len(sel), -1)[:, 0].cpu().numpy()
        return z


# ------------------------------------------------------------------ disk cache
class MissingPairs(RuntimeError):
    pass


def cache_path(work, key):
    return f"{work}/rr_cache_{key}.npz"


class ZooCache:
    """Scores of ONE model for (question index, chunk_id) pairs of one work
    folder. Same interface as rerank.BenchReranker (.scores, ensure, flush,
    score_of, rerank). It never scores on the laptop: ensure() records missing
    pairs and raises MissingPairs once more than allow_new are missing."""

    def __init__(self, work, chunks, qs, key, allow_new=300):
        self.work, self.chunks, self.qs, self.key, self.allow_new = work, chunks, qs, key, allow_new
        self.path, self.scores, self.missing = cache_path(work, key), {}, set()
        if os.path.exists(self.path):
            z = np.load(self.path)
            if int(z["n_chunks"]) != len(chunks) or int(z["n_questions"]) != len(qs):
                raise ValueError(f"{self.path} was made for different chunks/questions")
            if str(z["repo"]) != MODELS[key][0] or str(z["rev"]) != MODELS[key][1]:
                raise ValueError(f"{self.path} was made with another model/revision")
            self.scores = {(int(a), int(b)): float(s) for a, b, s in zip(z["q"], z["c"], z["s"])}

    def add(self, q, c, s, precision):
        for a, b, v in zip(q, c, s):
            self.scores.setdefault((int(a), int(b)), float(v))
        self.precision = precision

    def save(self):
        keys = sorted(self.scores)
        k = np.array(keys, dtype=np.int64).reshape(-1, 2)
        tmp = self.path + ".tmp.npz"
        np.savez(tmp, q=k[:, 0], c=k[:, 1], s=np.array([self.scores[x] for x in keys], np.float32),
                 n_chunks=len(self.chunks), n_questions=len(self.qs), repo=MODELS[self.key][0],
                 rev=MODELS[self.key][1], precision=getattr(self, "precision", "?"))
        for attempt in range(10):                       # OneDrive may hold the file for a moment
            try:
                return os.replace(tmp, self.path)
            except PermissionError:
                time.sleep(1 + attempt)
        os.replace(tmp, self.path)

    def ensure(self, keys):
        todo = set(keys) - self.scores.keys()
        if todo:
            self.missing |= todo
            if len(self.missing) > self.allow_new:
                raise MissingPairs(f"{self.key}: {len(self.missing):,} pairs missing from {self.path} "
                                   f"(limit {self.allow_new}); export them for Colab")

    def flush(self):
        pass

    def score_of(self, q, chunk_ids):
        return {int(c): self.scores[(q, int(c))] for c in chunk_ids}

    def get(self, q, c, default=-1e9):
        return self.scores.get((q, c), default)

    def rerank(self, q, cands, top=10):
        order = sorted(range(len(cands)), key=lambda j: (-self.scores[(q, cands[j])], cands[j]))
        return order[:top]
