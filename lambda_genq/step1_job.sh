#!/bin/bash
#SBATCH --job-name=step1
#SBATCH --nodelist=lambda4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=%x_%j.log

# Step 1 of the SNN ideas (docs/ideas/PRE_1.md): one LLM job, then the GPU is free.
#   cd ~/genq_pilot2 && sbatch step1/step1_job.sh pilot1
#   cd ~/genq_pilot2 && sbatch step1/step1_job.sh pilot2 [prompt2.json its_sha256]     (full: the same)
# Needs: SETUP_OK (setup_job.sh) and step1_bundle.zip unpacked as ~/genq_pilot2/step1/bundle.
# Submitted again, it continues after the last finished batch. At most 3 jobs, one at a time.
set -euo pipefail
trap 'echo "STEP1 FAILED at line $LINENO"' ERR
STEP="${1:-}"; PROMPT="${2:-prompt.json}"; PROMPT_SHA="${3:-}"
case "$STEP" in pilot1|pilot2|full) ;; *) echo "STOP: say pilot1, pilot2 or full"; exit 1 ;; esac
source "$HOME/genq_pilot2/env.sh"
S="$ROOT/step1"; cd "$S"
date; hostname
if [ -e "$S/out/${STEP}_report.json" ]; then echo "There is a result already: $S/out/${STEP}_report.json. Nothing to do."; echo "STEP1 DONE"; exit 0; fi
[ -e "$ROOT/SETUP_OK" ] || { echo "STOP: the setup job has not finished"; exit 1; }
if squeue -h -u "$USER" -n step1 -t RUNNING -o %A | grep -vqx "$SLURM_JOB_ID"; then echo "STOP: another step1 job is running"; exit 1; fi

echo "== frozen files"
(cd "$S/bundle" && sha256sum -c - <<'SUMS'
b1bc81b5870b0ac6fe345d312f2b2cd47b5a0203f7848f4d822971be2eb5677c  chunks.json
d96ad734320ffaacb1c94e5555efb9ab533c43af3f49f2fba5cdfe79d0cc9349  extract.py
4886ba6fc34209b6a7445a230b857f886ab785312e47185c699702a4e61141e4  order.json
0381d422b3925c1ca49708a9f1b7da67ccac6bedd1c30a99909f9ea39799df19  prompt.json
96bff5e7ee3463412a67a1bab644d3eaaa24561ed5353b0a9f214657951e5116  manifest.json
SUMS
)
if [ "$PROMPT" != prompt.json ]; then echo "$PROMPT_SHA  $S/$PROMPT" | sha256sum -c -; PROMPT="$S/$PROMPT"; else PROMPT="$S/bundle/prompt.json"; fi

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
timeout --kill-after=60 85m "$ROOT/venv/bin/python" "$S/bundle/extract.py" "$STEP" "$S/out" --prompt "$PROMPT" || code=$?
if [ "$code" -ne 0 ]; then
    echo "STEP1 FAILED: exit code $code (124 or 137 = stopped or killed; 'out of memory' or 'KV cache' above = does not fit)"; exit "$code"
fi
sha256sum "$S/out/$STEP.jsonl" "$S/out/${STEP}_report.json"
date; echo "STEP1 DONE"
