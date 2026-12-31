"""
Step 1 of the SNN ideas: an open LLM turns every chunk into short fields (who, event, cause, result, time ...).
Rules: docs/ideas/PRE_1.md. Reads chunks only: no LoCoMo question, answer or label is in this folder.

    python extract.py pilot1|pilot2|full OUT [--prompt prompt.json]

pilot1 = first 60 chunks of order.json, pilot2 = next 60, full = all 1,451 in that order.
Batches of 128 chunks; each finished batch is appended to OUT/<step>.jsonl, so a stopped run continues with
the same command. The raw answers are stored; the fields are checked later, on the laptop.
"""
import argparse
import hashlib
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, REV = "Qwen/Qwen3-8B-AWQ", "4da05a8edb55c6046cce958586c33b61da07bb79"
FIRST = dict(temperature=0.0, max_tokens=500)
SECOND = dict(temperature=0.7, top_p=0.8, top_k=20, seed=1, max_tokens=500)
PLANNED = {"vllm": "0.35.0", "torch": "2.14.0", "transformers": "5.24.1"}
BATCH = 128


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def user_message(x):
    return (f"Date: {x['date']}\nPeople: {x['speakers'][0]} and {x['speakers'][1]}\n"
            f"Previous message: {x['prev'] or '(none)'}\nMessage: {x['text']}")


def messages(x, prompt):
    m = [{"role": "system", "content": prompt["system"]}]
    for e in prompt["examples"]:
        m += [{"role": "user", "content": e["user"]}, {"role": "assistant", "content": e["assistant"]}]
    return m + [{"role": "user", "content": user_message(x)}]


def problem(answer):
    """None if the whole answer is one JSON object that was not cut off (spaces around it do not matter)"""
    if answer["finish"] != "stop":
        return "cut off"
    try:
        return None if isinstance(json.loads(answer["text"]), dict) else "invalid JSON"
    except (ValueError, RecursionError):
        return "invalid JSON"


def do_batch(xs, prompt, chat):
    """chat(list of message lists, sampling) -> list of {text, finish, prompt_tokens, output_tokens}"""
    ms = [messages(x, prompt) for x in xs]
    answers = chat(ms, FIRST)
    assert len(answers) == len(xs)
    rows = [{"id": x["id"], "first": a, "first_problem": problem(a), "second": None, "second_problem": None} for x, a in zip(xs, answers)]
    again = [r for r in rows if r["first_problem"]]
    if again:
        answers = chat([m for m, r in zip(ms, rows) if r["first_problem"]], SECOND)
        assert len(answers) == len(again)
        for r, a in zip(again, answers):
            r.update(second=a, second_problem=problem(a))
    return rows


def lines(*objects):
    return b"".join(json.dumps(o).encode() + b"\n" for o in objects)


def reopen(path, head):
    """-> (rows, finished batches, sessions). An unfinished batch at the end of the file is cut off."""
    if not os.path.exists(path):
        with open(path, "xb") as f:
            f.write(lines({"head": head}))
    data = open(path, "rb").read()
    rows, wait, done, sessions, good, at = [], [], [], [], 0, 0
    for raw in data.splitlines(keepends=True):
        at += len(raw)
        try:
            o = json.loads(raw) if raw.endswith(b"\n") else None
        except ValueError:
            o = None
        if o is None:
            break
        if good == 0:
            if o.get("head") != head:
                raise SystemExit(f"REFUSED: {path} was written with another prompt, bundle or setting")
        elif "batch" in o:
            rows, wait = rows + wait, []
            done.append(o)
        elif "session" in o:
            sessions.append(o["session"])
        else:
            wait.append(o)
            continue
        good = at
    if good == 0:
        raise SystemExit(f"REFUSED: {path} has no readable first line; move it away")
    if good < len(data):
        with open(path, "r+b") as f:
            f.truncate(good)
        print(f"an unfinished batch was cut off, {len(data) - good} bytes", flush=True)
    return rows, done, sessions


def append(path, data):
    with open(path, "ab") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def report(step, out, head, n):
    path = f"{out}/{step}.jsonl"
    rows, done, sessions = reopen(path, head)
    assert len(rows) == n and len({r["id"] for r in rows}) == n
    count = lambda k, v: sum(r[k] == v for r in rows)
    tries = [r[t] for r in rows for t in ("first", "second") if r[t]]
    rep = {**head, "answers_sha256": sha(path), "sessions": sessions, "write_s": sum(d["seconds"] for d in done),
           "seconds_per_batch": [d["seconds"] for d in done], "prompt_tokens": sum(a["prompt_tokens"] for a in tries),
           "output_tokens": sum(a["output_tokens"] for a in tries), "longest_answer": max(a["output_tokens"] for a in tries),
           "first_try": {"cut off": count("first_problem", "cut off"), "invalid JSON": count("first_problem", "invalid JSON")},
           "second_try": {"asked": sum(r["second"] is not None for r in rows), "cut off": count("second_problem", "cut off"),
                          "invalid JSON": count("second_problem", "invalid JSON")}}
    with open(f"{out}/{step}_report.json.tmp", "wb") as f:
        f.write(json.dumps(rep, indent=1).encode() + b"\n")
    os.replace(f"{out}/{step}_report.json.tmp", f"{out}/{step}_report.json")
    print(json.dumps(rep, indent=1))


def run(step, out, prompt_file=None, load=None):
    """load() -> (chat, info); only called when there is something left to write"""
    manifest = json.load(open(f"{HERE}/manifest.json", encoding="utf-8"))
    for f, h in manifest["files"].items():
        if sha(f"{HERE}/{f}") != h:
            raise SystemExit(f"REFUSED: {f} changed since the export")
    prompt_file = prompt_file or f"{HERE}/prompt.json"
    prompt = json.load(open(prompt_file, encoding="utf-8"))
    chunks = {x["id"]: x for x in json.load(open(f"{HERE}/chunks.json", encoding="utf-8"))}
    order = json.load(open(f"{HERE}/order.json"))
    ids = {"pilot1": order[:60], "pilot2": order[60:120], "full": order}[step]
    head = {"step": step, "chunks": len(ids), "manifest_sha256": sha(f"{HERE}/manifest.json"), "prompt_sha256": sha(prompt_file),
            "model": REPO, "revision": REV, "first": FIRST, "second": SECOND, "batch": BATCH}
    print("prompt", head["prompt_sha256"], flush=True)
    os.makedirs(out, exist_ok=True)
    path = f"{out}/{step}.jsonl"
    rows, done, sessions = reopen(path, head)
    batches = [ids[a:a + BATCH] for a in range(0, len(ids), BATCH)]
    assert [r["id"] for r in rows] == sum(batches[:len(done)], []), f"{path}: unexpected chunks"
    if len(done) < len(batches):
        chat, info = (load or load_llm)(sessions)
        append(path, lines({"session": {**info, "started_at_batch": len(done)}}))
        for k in range(len(done), len(batches)):
            t = time.time()
            new = do_batch([chunks[i] for i in batches[k]], prompt, chat)
            append(path, lines(*new, {"batch": k, "seconds": round(time.time() - t, 1)}))
            print(f"batch {k + 1} of {len(batches)}: {len(new)} chunks, {sum(r['second'] is not None for r in new)} asked twice, "
                  f"{time.time() - t:.0f} s", flush=True)
    report(step, out, head, len(ids))
    print("ALL DONE", flush=True)


def load_llm(sessions=()):
    import torch
    import transformers
    import vllm
    info = {"gpu": torch.cuda.get_device_name(0), "gpu_gb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1),
            "vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    info["planned_versions"] = all(info[k].split("+")[0] == v for k, v in PLANNED.items())
    print(json.dumps(info), "" if info["planned_versions"] else f"\nWARNING: planned versions were {PLANNED}", flush=True)
    if sessions and sessions[0]["gpu"] != info["gpu"]:
        raise SystemExit(f"REFUSED: this file was started on a {sessions[0]['gpu']}; one job runs on one machine only")
    t = time.time()
    llm = vllm.LLM(REPO, revision=REV, tokenizer_revision=REV, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.88, max_num_seqs=64, seed=0)
    info["load_s"] = round(time.time() - t, 1)

    def chat(ms, sampling):
        res = llm.chat(ms, vllm.SamplingParams(**sampling), chat_template_kwargs={"enable_thinking": False})
        return [{"text": r.outputs[0].text, "finish": r.outputs[0].finish_reason, "prompt_tokens": len(r.prompt_token_ids),
                 "output_tokens": len(r.outputs[0].token_ids)} for r in res]
    return chat, info


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=("pilot1", "pilot2", "full"))
    a.add_argument("out")
    a.add_argument("--prompt", help="another prompt file (only after a failed first pilot)")
    a = a.parse_args()
    run(a.step, a.out, a.prompt)
