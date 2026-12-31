#!/bin/bash
#SBATCH --job-name=step1b
#SBATCH --nodelist=lambda4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=%x_%j.log

# Step 1B of the SNN ideas (docs/ideas/PRE_1B.md): one LLM job, then the GPU is free. Same as step1_job.sh otherwise.
#   cd ~/genq_pilot2/logs && sbatch ../step1b/step1b_job.sh pilot     (then: full)
# Needs: SETUP_OK (setup_job.sh) and step1b_bundle.zip unpacked as ~/genq_pilot2/step1b/bundle.
# Submitted again, it continues after the last finished batch. At most 3 jobs, one at a time.
set -euo pipefail
trap 'echo "STEP1 FAILED at line $LINENO"' ERR
STEP="${1:-}"
case "$STEP" in pilot|full) ;; *) echo "STOP: say pilot or full"; exit 1 ;; esac
source "$HOME/genq_pilot2/env.sh"
S="$ROOT/step1b"; cd "$S"
date; hostname
if [ -e "$S/out/${STEP}_report.json" ]; then echo "There is a result already: $S/out/${STEP}_report.json. Nothing to do."; echo "STEP1 DONE"; exit 0; fi
[ -e "$ROOT/SETUP_OK" ] || { echo "STOP: the setup job has not finished"; exit 1; }
if squeue -h -u "$USER" -n step1,step1b -t RUNNING -o %A | grep -vqx "$SLURM_JOB_ID"; then echo "STOP: another step1 or step1b job is running"; exit 1; fi

echo "== frozen files"
(cd "$S/bundle" && sha256sum -c - <<'SUMS'
b1bc81b5870b0ac6fe345d312f2b2cd47b5a0203f7848f4d822971be2eb5677c  chunks.json
6521a09147cd843fb8f157de9fa4d127ae89172780c3d950479a0d989740769b  extract.py
4886ba6fc34209b6a7445a230b857f886ab785312e47185c699702a4e61141e4  order.json
178f4fe35537bfa49a295b9f886d7f04259983896a928c80a87a9de164de242f  prompt.json
96738a3a3f3b848d635e5b2e1ccdab8599cee0dae6d1f9281963a04d7fa8ea1f  manifest.json
SUMS
)

echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
read -r total used < <(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ',')
if [ "$total" -lt 11000 ] || [ "$used" -gt 500 ]; then echo "STOP: needs a free 11 GB GPU, found $total MiB with $used MiB in use"; exit 1; fi

touch "$S/jobs.txt"
if [ "$(wc -l < "$S/jobs.txt")" -ge 3 ]; then echo "STOP: 3 LLM jobs were started already, no more are allowed"; exit 1; fi
echo "$(date '+%F %T') $SLURM_JOB_ID $STEP" >> "$S/jobs.txt"

export HF_HUB_OFFLINE=1    # the model is on disk; no download while a GPU is held
mkdir -p "$S/out"
echo "== $STEP (stopped after 85 minutes at the latest)"
code=0
timeout --kill-after=60 85m "$ROOT/venv/bin/python" "$S/bundle/extract.py" "$STEP" "$S/out" || code=$?
if [ "$code" -ne 0 ]; then
    echo "STEP1 FAILED: exit code $code (124 or 137 = stopped or killed; 'out of memory' or 'KV cache' above = does not fit)"; exit "$code"
fi
sha256sum "$S/out/$STEP.jsonl" "$S/out/${STEP}_report.json"
date; echo "STEP1 DONE"
