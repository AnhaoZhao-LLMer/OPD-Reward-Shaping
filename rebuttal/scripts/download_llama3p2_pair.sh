#!/usr/bin/env bash
set -euo pipefail

PYTHON=/data/anhao/miniconda3/bin/python
MODELSCOPE=/data/anhao/miniconda3/bin/modelscope
MODEL_ROOT=/data1/anhaozhao/opd_quant_teacher/base_models
LOG_ROOT=/data/anhao/OPD-Reward-Shaping/rebuttal/logs/model_download

mkdir -p "${MODEL_ROOT}" "${LOG_ROOT}"

echo "Downloading teacher: LLM-Research/Llama-3.2-3B-Instruct"
"${MODELSCOPE}" download \
  LLM-Research/Llama-3.2-3B-Instruct \
  --local_dir "${MODEL_ROOT}/Llama-3.2-3B-Instruct" \
  --exclude "original/*" "*.pth" "*.pth.*" \
  2>&1 | tee "${LOG_ROOT}/llama_3p2_3b_instruct.log"

echo "Downloading student: LLM-Research/Llama-3.2-1B"
"${MODELSCOPE}" download \
  LLM-Research/Llama-3.2-1B \
  --local_dir "${MODEL_ROOT}/Llama-3.2-1B" \
  --exclude "original/*" "*.pth" "*.pth.*" \
  2>&1 | tee "${LOG_ROOT}/llama_3p2_1b_base.log"

echo "Validating downloads"
"${PYTHON}" /data/anhao/OPD-Reward-Shaping/rebuttal/scripts/validate_llama_downloads.py \
  2>&1 | tee "${LOG_ROOT}/validation.log"

echo "DOWNLOAD_AND_VALIDATION_COMPLETE"
