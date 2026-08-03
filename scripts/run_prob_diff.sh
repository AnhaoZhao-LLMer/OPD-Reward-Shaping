#!/usr/bin/env bash
set -euo pipefail

export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-yjDwkiQCvmAWAwT877Tdp}"
export SWANLAB_PROJ_NAME="${SWANLAB_PROJ_NAME:-reward_diff_opd}"
export REPORT_TO="${REPORT_TO:-swanlab}"
export TEACHER_MODEL="${TEACHER_MODEL:-/workspace/anhao/OPD-Reward-Shaping/models/Qwen3-8B}"
export TERMINAL_STOP_TARGET="${TERMINAL_STOP_TARGET:-mask}"
export REWARD_NORMALIZATION="${REWARD_NORMALIZATION:-sign_max_abs}"
export TOKEN_LOSS_NORMALIZATION="${TOKEN_LOSS_NORMALIZATION:-window_token_mean}"

source /code/opd_stability/training_dynamics/scripts/common.sh
run_opd_dynamics sampled_prob_diff prob_diff_reward
