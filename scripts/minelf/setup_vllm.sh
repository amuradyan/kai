#!/usr/bin/env bash
# Prepare the GPU machine for the round-trip checker.
#
# Creates a SEPARATE venv at ~/vllm-venv, installs vLLM, downloads
# Qwen/Qwen3-32B-FP8 into HF_HOME=$HOME/hf, and runs the 5-row smoke
# test through roundtrip.py.  It never reads or writes ~/kai-venv.
#
# Run this on the GPU machine, from a checkout of kai-ctrl:
#   bash scripts/minelf/setup_vllm.sh
set -euo pipefail

VENV="$HOME/vllm-venv"
export HF_HOME="${HF_HOME:-$HOME/hf}"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
MODEL="Qwen/Qwen3-32B-FP8"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "[1/5] HF_HOME=$HF_HOME  venv=$VENV  repo=$REPO"
mkdir -p "$HF_HOME" "$HUGGINGFACE_HUB_CACHE"
if [ ! -d "$VENV" ]; then
    python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "[2/5] installing vLLM and the Hugging Face CLI"
python -m pip install --upgrade pip
python -m pip install --upgrade vllm huggingface_hub

echo "[3/5] downloading $MODEL"
if command -v hf >/dev/null 2>&1; then
    hf download "$MODEL"
else
    huggingface-cli download "$MODEL"
fi

echo "[4/5] 5-row smoke test (vLLM, thinking off)"
: > "$HOME/vllm-smoke-accepted.jsonl"
: > "$HOME/vllm-smoke-rejected.jsonl"
cd "$REPO"
python scripts/minelf/roundtrip.py \
    --smoke \
    --reader vllm \
    --model "$MODEL" \
    --output "$HOME/vllm-smoke-accepted.jsonl" \
    --rejected "$HOME/vllm-smoke-rejected.jsonl"

echo "[5/5] smoke test done"
echo "accepted: $HOME/vllm-smoke-accepted.jsonl"
echo "rejected: $HOME/vllm-smoke-rejected.jsonl"