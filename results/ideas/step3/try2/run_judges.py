"""
Step 3, second try: two blind reviewers. Each is a new, empty Claude session (no tools, no project files, no memory,
started in an empty folder) that gets only docs/ideas/JUDGE_3_TRY2.md and its items.

    python results/ideas/step3/try2/run_judges.py EMPTY_FOLDER
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

D, empty = os.path.abspath("results/ideas/step3/try2/judge"), sys.argv[1]
os.makedirs(empty, exist_ok=True)
assert not os.listdir(empty), "the folder must be empty"
rules = open("docs/ideas/JUDGE_3_TRY2.md", encoding="utf-8").read()
CMD = [shutil.which("claude"), "-p", "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence", "--disable-slash-commands",
       "--output-format", "json", "--system-prompt", "You are a careful, independent judge. Use only the rules and the items you are given."]


def ask(job):
    name, task, n = job
    out = f"{D}/{name}_verdict.json"
    assert not os.path.exists(out), "one reviewer only: there is a verdict already"
    items = open(f"{D}/{name}_items.json", encoding="utf-8").read()
    assert len(json.loads(items)) == n
    text = f"{rules}\n\n---\n\nDo task {task} for the {n} items below. Read every item with care. Answer with the JSON object only.\n\n{items}\n"
    r = json.loads(subprocess.run(CMD, input=text.encode(), stdout=subprocess.PIPE, cwd=empty, check=True).stdout)
    t = r["result"]
    got = json.loads(t[t.index("{"):t.rindex("}") + 1])["items"]
    assert [x["n"] for x in got] == list(range(1, n + 1))
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"judge": "a new, empty Claude session", "models": list(r.get("modelUsage", {})), "input_sha256": hashlib.sha256(text.encode()).hexdigest(), "items": got}, f, indent=1, ensure_ascii=False)
    return name, len(got)


with ThreadPoolExecutor(2) as pool:
    print(*pool.map(ask, [("leak", "A", 80), ("meaning", "B", 100)]))
