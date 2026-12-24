"""
Colab (T4): an open LLM writes about 5 questions for each stored chunk.
Plan and rule: docs/PLAN_GENERATED_QUESTIONS.md. Reads chunks only; no LoCoMo question is in the bundle.

    python genq.py pilot OUT     # the 60 pilot chunks
"""
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, REV = "Qwen/Qwen3-8B-AWQ", "4da05a8edb55c6046cce958586c33b61da07bb79"
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=300)
TYPES = ("DIRECT", "PARAPHRASE", "INDIRECT")

SYSTEM = """You write practice questions for a memory system. You get one stored message from a chat between two people. Write questions that somebody could ask months later and that THIS message answers.

Write 5 questions, one per line, each starting with its label:
DIRECT: one plain question about the main fact.
PARAPHRASE: two questions about facts in the message, in words the message does not use.
INDIRECT: two questions about a reason, a consequence or a situation that the message answers.

Rules:
- The message itself must contain the answer. The date and the previous message only help you to understand it.
- Each question must make sense alone. Name the person; never write "the message", "the speaker" or "the chat".
- Be specific, so that the question fits this message and not many others.
- Never use a word from the list "Forbidden words", in any form. Say it differently.
- Do not give the answer away in the question.
- Write fewer questions if the message says little. If it is only a greeting, thanks or small talk, write only: NONE
- Write nothing except the labelled lines."""

EXAMPLE_IN = """Date: 9:10 am on 4 March, 2021
Previous message: Ingrid: You look tired. What happened?
Message: Tomas: The boiler broke again, so we slept at my sister's flat across the river.
Forbidden words: boiler, broke, flat, river, sister's, slept"""
EXAMPLE_OUT = """DIRECT: Where did Tomas spend the night when his heating failed?
PARAPHRASE: Which relative let Tomas stay over in March 2021?
PARAPHRASE: What went wrong in Tomas's home, not for the first time?
INDIRECT: Why might Tomas have looked worn out in early March 2021?
INDIRECT: Who can Tomas turn to when his home is too cold to stay in?"""

RETRY = """These questions use forbidden words:
{bad}
Write each of them again with the same label and the same meaning, without the forbidden words. Write only the new lines."""

WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'&\-]*")
LINE = re.compile(r"^[\W\d]*(DIRECT|PARAPHRASE|INDIRECT)\W*\d*\W*[:\-]\s*(.+?)\s*$", re.I)


def ask(x):
    return (f"Date: {x['date']}\nPrevious message: {x['prev'] or '(none)'}\nMessage: {x['text']}\n"
            f"Forbidden words: {', '.join(x['forbidden']) or '(none)'}")


def messages(x):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": EXAMPLE_IN},
            {"role": "assistant", "content": EXAMPLE_OUT}, {"role": "user", "content": ask(x)}]


def parse(out):
    """(labelled questions, number of unreadable lines)"""
    good, bad = [], 0
    for line in filter(None, map(str.strip, out.splitlines())):
        m = LINE.match(line)
        if m and len(m[2].split()) >= 3:
            good.append((m[1].upper(), m[2].strip('"* ')))
        elif line.strip(" .*").upper() != "NONE":
            bad += 1
    return good, bad


def copied(q, x):
    words = {w.lower() for w in WORD.findall(q)}
    words |= {w[:-2] for w in words if w.endswith("'s")}
    return sorted(words & set(x["forbidden"]))


def process(chunks, chat):
    """chat(list of message lists, seed) -> list of texts. One retry for questions with forbidden words."""
    t0, first = time.time(), chat([messages(x) for x in chunks], 1)
    rows, again = [], []
    for x, out in zip(chunks, first):
        qs, bad = parse(out)
        r = {"cid": x["cid"], "raw": out, "unreadable": bad, "none": not qs and "NONE" in out.upper(), "written": len(qs), "rewritten": 0,
             "dropped_copy": 0, "dropped_duplicate": 0, "retry_raw": None, "questions": [], "dropped": []}
        r["_ok"], r["_bad"] = [q for q in qs if not copied(q[1], x)], [q for q in qs if copied(q[1], x)]
        rows.append(r)
        if r["_bad"]:
            again.append((r, x, out))
    if again:
        ms = [messages(x) + [{"role": "assistant", "content": out},
                             {"role": "user", "content": RETRY.format(bad="\n".join(f"{t}: {q}   (forbidden: {', '.join(copied(q, x))})" for t, q in r["_bad"]))}]
              for r, x, out in again]
        for (r, x, _), out in zip(again, chat(ms, 2)):
            new, bad = parse(out)
            new = new[:len(r["_bad"])]
            r["retry_raw"], r["unreadable"] = out, r["unreadable"] + bad
            fixed = [q for q in new if not copied(q[1], x)]
            r["rewritten"], r["dropped_copy"] = len(fixed), len(r["_bad"]) - len(fixed)
            r["dropped"] = [list(q) for q in new if copied(q[1], x)]
            r["_ok"] += fixed
    seen = set()
    for r in rows:
        for t, q in r.pop("_ok"):
            k = " ".join(WORD.findall(q.lower()))
            if k in seen:
                r["dropped_duplicate"] += 1
            else:
                seen.add(k)
                r["questions"].append({"type": t.lower(), "q": q})
        r.pop("_bad")
    return rows, time.time() - t0


def main(cmd, out):
    assert cmd == "pilot"
    man = json.load(open(f"{HERE}/manifest.json"))
    sha = lambda f: hashlib.sha256(open(f"{HERE}/{f}", "rb").read()).hexdigest()
    assert all(sha(f) == h for f, h in man["files"].items()), "a file changed since the export"
    assert not os.path.exists(f"{out}/{cmd}.json"), "this step has a result already"
    os.makedirs(out, exist_ok=True)
    D = json.load(open(f"{HERE}/{cmd}_chunks.json", encoding="utf-8"))
    import torch
    import transformers
    import vllm
    print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__, torch.cuda.get_device_name(0), flush=True)
    t = time.time()
    llm = vllm.LLM(REPO, revision=REV, tokenizer_revision=REV, dtype="float16", max_model_len=2048, gpu_memory_utilization=0.88, max_num_seqs=64, seed=0)
    load, tok, short = time.time() - t, [0, 0], [0]

    def chat(ms, seed):
        res = llm.chat(ms, vllm.SamplingParams(seed=seed, **SAMPLING), chat_template_kwargs={"enable_thinking": False})
        tok[0] += sum(len(r.prompt_token_ids) for r in res)
        tok[1] += sum(len(r.outputs[0].token_ids) for r in res)
        short[0] += sum(r.outputs[0].finish_reason != "stop" for r in res)
        return [r.outputs[0].text for r in res]

    chat([messages({"date": "1 May, 2020", "prev": None, "text": "Ingrid: The ferry was late.", "forbidden": ["ferry"]})] * 2, 0)
    tok[:], short[0] = [0, 0], 0
    rows, sec = process(D, chat)
    n = sum(len(r["questions"]) for r in rows)
    rep = {"model": REPO, "revision": REV, "sampling": SAMPLING, "vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name(0), "load_s": load, "write_s": sec, "prompt_tokens": tok[0], "output_tokens": tok[1], "cut_off_answers": short[0],
           "chunks": len(D), "questions": n, "files": man["files"]}
    json.dump({"report": rep, "rows": rows}, open(f"{out}/{cmd}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
