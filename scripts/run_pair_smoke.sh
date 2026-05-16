#!/usr/bin/env bash
set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-/code/opd_stability/training_dynamics}"
export EXPERIMENT_ROOT="${PROJECT_ROOT}/experiments/smoke"
export RUN_TAG="${RUN_TAG:-smoke_$(date +%Y%m%d_%H%M%S)}"
export MAX_STEPS="${MAX_STEPS:-3}"
export EVAL_STEPS="${EVAL_STEPS:-3}"
export EVAL_TEST_SAMPLES="${EVAL_TEST_SAMPLES:-5}"
export EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-512}"
export SAVE_STEPS="${SAVE_STEPS:-3}"
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
export MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-128}"
export MAX_LENGTH="${MAX_LENGTH:-1024}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.25}"
export REPORT_TO="${REPORT_TO:-none}"
export SWANLAB_MODE="${SWANLAB_MODE:-disabled}"

source "${PROJECT_ROOT}/scripts/common.sh"

run_opd_dynamics sampled_log_ratio smoke_log_ratio
run_opd_dynamics sampled_prob_diff smoke_prob_diff

