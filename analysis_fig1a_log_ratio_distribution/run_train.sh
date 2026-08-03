#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

/data/anhao/miniconda3/bin/python "${SCRIPT_DIR}/analyze_fig1a_log_ratio.py" \
  --split train \
  --data_path /data/anhao/OPD-Reward-Shaping/data/train/deepscaler_conversation.jsonl \
  "$@"
