#!/bin/bash
#SBATCH --job-name=genq_setup
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=%x_%j.log

# No GPU. Stops at the first error. Can be submitted again: finished downloads are reused.
set -euo pipefail
trap 'echo "SETUP FAILED at line $LINENO"' ERR
source "$HOME/genq_pilot2/env.sh"
cd "$ROOT"
date; hostname
rm -f "$ROOT/SETUP_OK"

echo "== 1. frozen files"
check_bundle

echo "== 2. uv 0.14.0 (installer), from PyPI, checksum checked"
UVDIR="$ROOT/tools/uv-0.14.0"
if [ ! -x "$UVDIR/uv" ]; then
    mkdir -p "$UVDIR"
    curl -fsSL --retry 3 -o "$UVDIR/uv.whl" "https://files.pythonhosted.org/packages/82/2e/71128f4d8235d7d82560f0c9ab305f26880a2122e4402f464dff7aae14f1/uv-0.14.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
    echo "db600d1278ae358b79cad74f956e1e147a9d234303dbf67c2749bb9f0446bb66  $UVDIR/uv.whl" | sha256sum -c -
    python3 -m zipfile -e "$UVDIR/uv.whl" "$UVDIR/unpacked"
    cp "$UVDIR/unpacked/uv-0.14.0.data/scripts/uv" "$UVDIR/uv.new"
    chmod +x "$UVDIR/uv.new"; mv "$UVDIR/uv.new" "$UVDIR/uv"
fi
UV="$UVDIR/uv"; "$UV" --version

echo "== 3. Python 3.12 and the environment, inside this folder"
"$UV" python install 3.12
[ -x "$ROOT/venv/bin/python" ] || "$UV" venv --python 3.12 "$ROOT/venv"
PY="$ROOT/venv/bin/python"; "$PY" --version

echo "== 4. packages, same main versions as the first pilot"
"$UV" pip install --python "$PY" --exclude-newer 2026-12-24T12:00:00Z vllm==0.35.0 torch==2.14.0 transformers==5.24.1
"$UV" pip freeze --python "$PY" > "$ROOT/installed.txt"
"$PY" -c "import torch, transformers, vllm; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"

echo "== 5. model, pinned revision"
"$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-8B-AWQ', revision='$REV'))"
cd "$HF_HOME/hub/models--Qwen--Qwen3-8B-AWQ/snapshots/$REV"
sha256sum -c - <<'SUMS'
6e112429856bc65e3837a9f38d6f6b71ffdda832cb46299a12f4fa8f6352516e  model-00001-of-00002.safetensors
20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff  model-00002-of-00002.safetensors
aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4  tokenizer.json
SUMS

date > "$ROOT/SETUP_OK"
du -sh "$ROOT"
date; echo "SETUP DONE"
