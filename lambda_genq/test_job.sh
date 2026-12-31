#!/bin/bash
#SBATCH --job-name=genq_test
#SBATCH --nodelist=lambda4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:02:00
#SBATCH --no-requeue
#SBATCH --output=%x_%j.log

# Looks only: installs nothing, keeps nothing, ends by itself.
# A failed check is printed and the next one still runs.
set -u
REV=4da05a8edb55c6046cce958586c33b61da07bb79
HF=https://huggingface.co/Qwen/Qwen3-8B-AWQ

echo "== job"
date; hostname
scontrol show job "$SLURM_JOB_ID" | grep -E "Account|Partition|TimeLimit|TRES|MinMemory" || echo "FAILED: job details"

echo "== GPU"
nvidia-smi || echo "FAILED: nvidia-smi"

echo "== Python and system"
python3 --version || echo "FAILED: no python3"
ldd --version | head -n 1

echo "== free disk space"
df -h "$HOME" /tmp || echo "FAILED: df"

echo "== internet (200 or 206 = reached)"
check() {
    code=$(curl -sSL -m 15 -r 0-1023 -o /dev/null -w '%{http_code}' "$2") || code="$code FAILED"
    echo "$1: $code"
}
check "Hugging Face, pinned model version" "https://huggingface.co/api/models/Qwen/Qwen3-8B-AWQ/revision/$REV"
check "Hugging Face, first 1 KB of the model file" "$HF/resolve/$REV/model-00001-of-00002.safetensors"
check "PyPI (Python packages)" "https://pypi.org/simple/vllm/"

echo "TEST DONE"
