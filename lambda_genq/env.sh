# Shared by setup_job.sh and pilot_job.sh: everything stays inside ~/genq_pilot2.
ROOT="$HOME/genq_pilot2"
REV=4da05a8edb55c6046cce958586c33b61da07bb79
export UV_CACHE_DIR="$ROOT/cache/uv" UV_PYTHON_INSTALL_DIR="$ROOT/python" UV_PYTHON_INSTALL_BIN=0
export UV_PYTHON_PREFERENCE=only-managed UV_NO_CONFIG=1
export HF_HOME="$ROOT/cache/huggingface" XDG_CACHE_HOME="$ROOT/cache" XDG_CONFIG_HOME="$ROOT/cache/config"
export VLLM_CACHE_ROOT="$ROOT/cache/vllm" TRITON_CACHE_DIR="$ROOT/cache/triton" TORCH_HOME="$ROOT/cache/torch"
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH LD_LIBRARY_PATH
check_bundle() {    # the frozen files, byte for byte (hashes from colab_genq/FROZEN_2.json)
    (cd "$ROOT/bundle" && sha256sum -c - <<'SUMS'
ff8496c7af2e2663592471af367efa055d949d6df033e12e9483d04d069d7eca  genq2.py
27746275de5f84a990dbfa9292f67c565aa4bc7ca68928f500ddc07402271840  pilot2_chunks.json
8aced43401ca40512c19f954bac68fb474bb4fc385b1cf138078dc38bca61845  manifest2.json
SUMS
    )
}
