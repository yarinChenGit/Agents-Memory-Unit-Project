#!/bin/bash
#SBATCH --job-name=step3
#SBATCH --nodelist=lambda4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=%x_%j.log

# Step 3 of the SNN ideas (docs/ideas/PRE_3.md, PRE_3_TRY2.md). At most 3 jobs, one at a time.
#   cd ~/genq_pilot2/logs && sbatch ../step3/step3_job2.sh rewrite         job 2: the rewrites of the second try, then the check of gte_mb
#   cd ~/genq_pilot2/logs && sbatch ../step3/step3_job2.sh score FOLDER    job 3: the check, then the pairs in step3/FOLDER
# Submitted again, it continues after the last finished block.
set -euo pipefail
trap 'echo "STEP3 FAILED at line $LINENO"' ERR
STEP="${1:-}"; FOLDER="${2:-}"
case "$STEP" in rewrite) ;; score) [ -n "$FOLDER" ] || { echo "STOP: which folder?"; exit 1; } ;; *) echo "STOP: say rewrite or score"; exit 1 ;; esac
source "$HOME/genq_pilot2/env.sh"
S="$ROOT/step3"; cd "$S"
date; hostname
[ -e "$ROOT/SETUP_OK" ] || { echo "STOP: the setup job has not finished"; exit 1; }
if squeue -h -u "$USER" -n step1,step1b,step3 -t RUNNING -o %A | grep -vqx "$SLURM_JOB_ID"; then echo "STOP: another job of ours is running"; exit 1; fi

echo "== frozen files"
sha256sum -c SUMS2

echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
read -r total used < <(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ',')
if [ "$total" -lt 11000 ] || [ "$used" -gt 500 ]; then echo "STOP: needs a free 11 GB GPU, found $total MiB with $used MiB in use"; exit 1; fi

touch jobs.txt
if [ "$(wc -l < jobs.txt)" -ge 3 ]; then echo "STOP: 3 jobs were started already, no more are allowed"; exit 1; fi
echo "$(date '+%F %T') $SLURM_JOB_ID $STEP $FOLDER" >> jobs.txt

export HF_HUB_OFFLINE=1    # the models are on disk; no download while a GPU is held
PY="$ROOT/venv/bin/python"
if [ "$STEP" = rewrite ]; then
    mkdir -p out2
    echo "== rewrites"
    timeout --kill-after=60 70m "$PY" bundle2/rewrite.py out2
    sha256sum out2/rewrites.jsonl out2/rewrites_report.json
    echo "== gte_mb check"
    timeout --kill-after=60 10m "$PY" gte/score_gte.py check || echo "GTE CHECK NOT OK (exit code $?)"
else
    echo "== scores for $FOLDER"
    timeout --kill-after=60 80m "$PY" gte/score_gte.py score "$FOLDER"
    sha256sum "$FOLDER/scores.npz"
fi
date; echo "STEP3 DONE"
