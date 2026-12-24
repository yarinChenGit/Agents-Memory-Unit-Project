"""
Colab (T4): an open LLM writes up to 5 questions for each stored chunk. Version 2 (genq.py = first pilot, failed).
Plan and rule: docs/PLAN_GENERATED_QUESTIONS.md. Reads chunks only; no LoCoMo question is in the bundle.

    python genq2.py pilot2 OUT     # 60 chunks that were not in the first pilot
"""
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, REV = "Qwen/Qwen3-8B-AWQ", "4da05a8edb55c6046cce958586c33b61da07bb79"
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=450)

SYSTEM = """You write practice questions for a memory system. You get one message from a long chat between two people. Months later, somebody who knows both of them asks a question, and THIS message holds the answer.

First line:
FACT: one sentence with what the message itself newly tells about a person: something that happened, a plan, a possession, a taste, a feeling and its reason.
If the message is only a reaction (praise, thanks, encouragement, agreement, a greeting, a question back) and tells nothing new about its writer, write only: NONE

Then up to 5 questions, one per line, in this form:
LABEL: question | "the exact words of the message that answer it"

Labels:
DIRECT (one question): a plain question about the main fact.
PARAPHRASE (up to two): asks for a detail of the message, in quite different words.
INDIRECT (up to two): asks for a reason, a result or a situation that the message tells: why, what led to it, what came of it.

Rules:
- Copy the quoted words exactly from the message, never from the previous message. No quote, no question.
- Name the person in every question.
- One moment: a reader who knows the whole chat must be able to find the one moment you mean. Add a detail that sets it apart: what it was about, who else was there, the place, or the month and year.
- Never write "the event", "the photo", "the incident" or "the conversation" without saying which one.
- Never use a word from the list "Forbidden words", in any form. Describe the thing in other words that are just as clear.
- The date is when the message was written, not always when the thing happened.
- Do not guess, and do not give the answer away in the question.
- Fewer good questions are better than five weak ones."""

EXAMPLES = [({"date": "9:10 am on 4 March, 2021", "prev": "Ingrid: You look tired. What happened?",
              "text": "Tomas: The boiler broke again, so we slept at my sister's flat across the river.",
              "forbidden": ["boiler", "broke", "flat", "river", "sister's", "slept"]},
             """FACT: Tomas's heating failed again and he spent the night at the home of his sister.
DIRECT: Where did Tomas spend the night when his heating failed in March 2021? | "at my sister's flat across the river"
PARAPHRASE: Which relative took Tomas in when his home had no hot water? | "my sister's flat"
INDIRECT: Why did Tomas have to leave his home overnight in early March 2021? | "The boiler broke again\""""),
            ({"date": "9:10 am on 4 March, 2021", "prev": "Tomas: The boiler broke again, so we slept at my sister's flat across the river.",
              "text": "Ingrid: Oh no, poor you! I hope you get some rest tonight.", "forbidden": ["poor", "rest", "tonight"]}, "NONE"),
            ({"date": "6:45 pm on 2 June, 2021", "prev": "Tomas: How was Lisbon?",
              "text": "Ingrid: Loud! Our hostel was above a fish market, so I woke up at five every day. [shares a photo: a photo of crates of sardines on ice]",
              "forbidden": ["crates", "fish", "five", "hostel", "ice", "loud", "market", "sardines", "woke"]},
             """FACT: In Lisbon Ingrid stayed above a fish market and woke up at five every day.
DIRECT: At what time did Ingrid get up each morning in Lisbon? | "I woke up at five every day"
PARAPHRASE: What was downstairs from the place where Ingrid stayed in Lisbon? | "above a fish market"
PARAPHRASE: What goods are in the picture Ingrid sent after her Lisbon trip? | "crates of sardines on ice"
INDIRECT: Why did Ingrid get so little sleep in Lisbon? | "Our hostel was above a fish market\"""")]

CHECK = """Check your lines and write the final list.
{problems}For each question:
1. Do the quoted words of the message really answer it? If the answer is only in the previous message, delete the question.
2. Does it name the person?
3. Somebody can search hundreds of messages between {a} and {b}. Could they find this one moment from the question alone? If not, add a detail that sets it apart, or delete the question.
4. Does it use a forbidden word in any form, or guess? Then write it again.
If the message is only a reaction, delete all questions.
Write only the final lines, in the same form, without FACT. If no question is left, write only: NONE"""

WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'&\-]*")
LINE = re.compile(r"^[\W\d]*(DIRECT|PARAPHRASE|INDIRECT)\b[^:\n]{0,20}:\s*(.+?)\s*$", re.I)


def words(t):
    return [w.lower().rstrip("'-&") for w in WORD.findall(t.replace("\u2019", "'").replace("\u2018", "'"))]


def light_stem(w):                                      # as in hybrid_memory/bm25.py
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and not w.endswith("ss"):
            return w[: len(w) - len(suf)] + rep
    return w


def forms(ws):
    out = set()
    for w in ws:
        b = w[:-2] if w.endswith("'s") else w
        out |= {w, b, light_stem(b)}
    return out


def ask(x):
    return (f"Date: {x['date']}\nPrevious message: {x['prev'] or '(none)'}\nMessage: {x['text']}\n"
            f"Forbidden words: {', '.join(x['forbidden']) or '(none)'}")


def messages(x):
    m = [{"role": "system", "content": SYSTEM}]
    for e, out in EXAMPLES:
        m += [{"role": "user", "content": ask(e)}, {"role": "assistant", "content": out}]
    return m + [{"role": "user", "content": ask(x)}]


def parse(out):
    """([type, question, quote], number of unreadable lines); FACT and NONE lines are skipped"""
    good, bad = [], 0
    for line in filter(None, map(str.strip, out.splitlines())):
        m = LINE.match(line)
        if m:
            q, _, quote = m[2].partition("|")
            if len(q.split()) >= 3:
                good.append((m[1].lower(), q.strip().strip('"*').strip(), quote.strip()))
                continue
        if not re.match(r"^[\W_]*(FACT\b|NONE\b)", line, re.I):
            bad += 1
    return good, bad


def quoted(quote, x):
    """the quote is in the chunk itself, word for word ('...' may join two parts)"""
    text = " " + " ".join(words(x["text"].split(":", 1)[1])) + " "
    parts = [words(p) for p in re.split(r"\.\.\.|\u2026", quote)]
    parts = [p for p in parts if p]
    return bool(parts) and all(" " + " ".join(p) + " " in text for p in parts) and (sum(map(len, parts)) > 1 or len(parts[0][0]) > 3 or parts[0][0].isdigit())


def problems(q, x):
    """[(kind, explanation)] of one question"""
    out, w = [], words(q[1])
    bad = sorted(f for f in x["forbidden"] if forms([f]) & forms(w))
    if bad:
        out.append(("copy", "uses forbidden words: " + ", ".join(bad)))
    if not {n.lower() for n in x["speakers"]} & forms(w):
        out.append(("name", "does not name the person"))
    if not quoted(q[2], x):
        out.append(("quote", "the quoted words are not in the message"))
    return out


def process(chunks, chat):
    """chat(list of message lists, seed) -> list of texts. Step 1 writes, step 2 corrects or deletes, then the script drops."""
    t0, first = time.time(), chat([messages(x) for x in chunks], 1)
    rows, again = [], []
    for x, out in zip(chunks, first):
        qs, bad = parse(out)
        rows.append({"cid": x["cid"], "raw": out, "raw2": None, "written": len(qs), "unreadable": bad, "kept_by_llm": 0, "dropped": [], "questions": [],
                     "first_problems": dict(Counter(k for q in qs for k, _ in problems(q, x)))})
        if qs:
            again.append((rows[-1], x, qs))
    ms = []
    for r, x, qs in again:
        p = [f"- {q[1]} -> {'; '.join(e for _, e in pr)}" for q in qs for pr in [problems(q, x)] if pr]
        txt = CHECK.format(problems="A script found these problems:\n" + "\n".join(p) + "\n" if p else "", a=x["speakers"][0], b=x["speakers"][1])
        ms.append(messages(x) + [{"role": "assistant", "content": r["raw"]}, {"role": "user", "content": txt}])
    seen = set()
    for (r, x, _), out in zip(again, chat(ms, 2) if ms else []):
        qs, bad = parse(out)
        r["raw2"], r["kept_by_llm"], r["unreadable"] = out, len(qs), r["unreadable"] + bad
        for q in qs:
            pr, k = [k for k, _ in problems(q, x)], " ".join(words(q[1]))
            if k in seen:
                pr.append("duplicate")
            seen.add(k)
            if pr:
                r["dropped"].append({"type": q[0], "q": q[1], "quote": q[2], "why": pr})
            else:
                r["questions"].append({"type": q[0], "q": q[1], "quote": q[2]})
    for r in rows:
        r["status"] = ("has questions" if r["questions"] else "none written" if not r["written"] else
                       "all deleted by the LLM in step 2" if not r["kept_by_llm"] else "all dropped by the script")
    return rows, time.time() - t0


def main(cmd, out):
    assert cmd == "pilot2"
    man = json.load(open(f"{HERE}/manifest2.json"))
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
    llm = vllm.LLM(REPO, revision=REV, tokenizer_revision=REV, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.88, max_num_seqs=64, seed=0)
    load, tok, short = time.time() - t, [0, 0], [0]

    def chat(ms, seed):
        res = llm.chat(ms, vllm.SamplingParams(seed=seed, **SAMPLING), chat_template_kwargs={"enable_thinking": False})
        tok[0] += sum(len(r.prompt_token_ids) for r in res)
        tok[1] += sum(len(r.outputs[0].token_ids) for r in res)
        short[0] += sum(r.outputs[0].finish_reason != "stop" for r in res)
        return [r.outputs[0].text for r in res]

    rows, sec = process(D, chat)
    rep = {"model": REPO, "revision": REV, "sampling": SAMPLING, "vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name(0), "load_s": load, "write_s": sec, "prompt_tokens": tok[0], "output_tokens": tok[1], "cut_off_answers": short[0],
           "chunks": len(D), "questions": sum(len(r["questions"]) for r in rows), "chunk_status": dict(Counter(r["status"] for r in rows)), "files": man["files"]}
    json.dump({"report": rep, "rows": rows}, open(f"{out}/{cmd}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
