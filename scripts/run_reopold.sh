#!/usr/bin/env bash
set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-/code/opd_stability/training_dynamics}"
export MAX_STEPS="${MAX_STEPS:-1500}"
export REOPOLD_SWITCH_STEP="${REOPOLD_SWITCH_STEP:-500}"
export REOPOLD_LAMBDA="${REOPOLD_LAMBDA:-0.3}"
export REOPOLD_ENTROPY_TOP_FRACTION="${REOPOLD_ENTROPY_TOP_FRACTION:-0.2}"
TEACHER_MODEL="${TEACHER_MODEL:-/workspace/anhao/OPD-Reward-Shaping/models/Qwen3-4B}"
export REPORT_TO="${REPORT_TO:-swanlab}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-yjDwkiQCvmAWAwT877Tdp}"
export SWANLAB_PROJ_NAME="${SWANLAB_PROJ_NAME:-reward_diff_opd}"

source "${PROJECT_ROOT}/scripts/common.sh"
run_reopold_no_rho reopold_no_rho
