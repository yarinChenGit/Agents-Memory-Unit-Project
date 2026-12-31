#!/bin/bash
#SBATCH --job-name=genq_pilot2
#SBATCH --nodelist=lambda4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=%x_%j.log

# Runs the frozen genq2.py once. Stops at the first error, and that frees the GPU.
# Submitted again: a finished result is never replaced; an unfinished run starts its writing again.
set -euo pipefail
trap 'echo "PILOT FAILED at line $LINENO"' ERR
source "$HOME/genq_pilot2/env.sh"
cd "$ROOT"
date; hostname
RESULT="$ROOT/out/pilot2.json"
if [ -e "$RESULT" ]; then echo "There is a result already: $RESULT. Nothing to do."; echo "PILOT DONE"; exit 0; fi
[ -e "$ROOT/SETUP_OK" ] || { echo "STOP: the setup job has not finished"; exit 1; }
check_bundle

echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
read -r total used < <(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ',')
if [ "$total" -lt 11000 ] || [ "$used" -gt 500 ]; then echo "STOP: needs a free 11 GB GPU, found $total MiB with $used MiB in use"; exit 1; fi

export HF_HUB_OFFLINE=1    # the model is on disk; no download while a GPU is held
RUN="$ROOT/runs/$SLURM_JOB_ID"; mkdir -p "$RUN" "$ROOT/out"
echo "== frozen pilot (stopped after 40 minutes at the latest)"
code=0
timeout --kill-after=60 40m "$ROOT/venv/bin/python" "$ROOT/bundle/genq2.py" pilot2 "$RUN" || code=$?
if [ "$code" -ne 0 ]; then
    echo "PILOT FAILED: exit code $code (124 or 137 = stopped or killed; 'out of memory' or 'KV cache' above = does not fit)"; exit "$code"
fi
"$ROOT/venv/bin/python" -c "import json, sys; d = json.load(open(sys.argv[1], encoding='utf-8')); assert len(d['rows']) == 60; print('chunks', len(d['rows']), 'questions', d['report']['questions'])" "$RUN/pilot2.json"
mv "$RUN/pilot2.json" "$RESULT"
sha256sum "$RESULT"
date; echo "PILOT DONE"
