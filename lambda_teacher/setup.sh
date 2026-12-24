#!/bin/bash
# one-time setup on the Lambda instance
set -e
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 "$HOME/venv"
source "$HOME/venv/bin/activate"
uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), round(torch.cuda.mem_get_info()[1] / 2**30, 1), 'GiB')"
df -h "$HOME" | tail -1
echo SETUP OK
