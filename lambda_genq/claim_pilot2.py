"""
The second pilot may run once in total. Run this right before starting it; only one machine can win.

    python lambda_genq/claim_pilot2.py Colab      # or: Lambda

Exit 0: this machine may start (docs/STATUS.md now says so). Exit 1: do not start.
"""
import os
import sys
import time

machine, now = sys.argv[1], time.strftime("%d %B %Y, %H:%M")
assert machine in ("Colab", "Lambda")
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
status, lock = f"{root}/docs/STATUS.md", f"{root}/lambda_genq/PILOT2_STARTED.txt"
b = open(status, "rb").read()
if b"pilot 2 started on" in b.lower():
    sys.exit("REFUSED: docs/STATUS.md says pilot 2 has started already")
assert b.count(b"## Running") == 1
try:
    with open(lock, "x") as f:                          # fails if the other machine was first
        f.write(f"{machine}, {now}\n")
except FileExistsError:
    sys.exit("REFUSED: " + open(lock).read())
nl = b"\r\n" if b"\r\n" in b else b"\n"
line = f"**pilot 2 started on {machine}, {now}**".encode()
i = b.index(b"## Running") + len(b"## Running")
open(status, "wb").write(b[:i] + nl + line + nl + b[i:])
print("OK:", line.decode())
