#!/usr/bin/env bash
set -euo pipefail

# Figure 1a density plotting config.
# This script only redraws figures from existing token_log_ratio.parquet files.

# Directory containing train/ and eval/ outputs.
OUTPUTS_DIR="${OUTPUTS_DIR:-/data/anhao/OPD-Reward-Shaping/analysis_fig1a_log_ratio_distribution/outputs}"

# Which splits to draw. Usually "train eval"; set to "train" or "eval" for one figure.
SPLITS="${SPLITS:-train}"

# Histogram bin count. Larger = smoother raw resolution before optional smoothing.
BINS="${BINS:-1700}"

# X-axis range for raw log-ratio reward.
X_MIN="${X_MIN:--50}"
X_MAX="${X_MAX:-5}"

# Neutral region width around zero: [-NEUTRAL_WIDTH, +NEUTRAL_WIDTH].
NEUTRAL_WIDTH="${NEUTRAL_WIDTH:-1.0}"

# Moving-average window applied to the density curve for visual smoothness.
# Set to 1 to disable smoothing.
SMOOTH_WINDOW="${SMOOTH_WINDOW:-20}"

# Y-axis density range. Y_MAX<=0 means auto upper bound.
Y_MIN="${Y_MIN:-1e-5}"
Y_MAX="${Y_MAX:-0.8}"

# Figure size in inches for single-split and compare figures.
FIG_WIDTH="${FIG_WIDTH:-4.15}"
FIG_HEIGHT="${FIG_HEIGHT:-3.10}"
COMPARE_FIG_WIDTH="${COMPARE_FIG_WIDTH:-4.40}"
COMPARE_FIG_HEIGHT="${COMPARE_FIG_HEIGHT:-3.15}"

# Font controls.
FONT_FAMILY="${FONT_FAMILY:-DejaVu Serif}"
BASE_FONT_SIZE="${BASE_FONT_SIZE:-12}"
LABEL_FONT_SIZE="${LABEL_FONT_SIZE:-14}"
TITLE_FONT_SIZE="${TITLE_FONT_SIZE:-12}"
TICK_FONT_SIZE="${TICK_FONT_SIZE:-14}"
LEGEND_FONT_SIZE="${LEGEND_FONT_SIZE:-12}"

# Title controls. Set SHOW_TITLE=True to show titles; False is cleaner for paper panels.
SHOW_TITLE="${SHOW_TITLE:-False}"
SPLIT_TITLE_TEMPLATE="${SPLIT_TITLE_TEMPLATE:-{Split} split}"
COMPARE_TITLE="${COMPARE_TITLE:-Train vs. eval}"

# Axis label text.
X_LABEL="${X_LABEL:-Raw log-ratio reward}"
Y_LABEL="${Y_LABEL:-Density}"

# Pastel region colors for the split figures.
COLOR_NEGATIVE="${COLOR_NEGATIVE:-#F6A6AB}"
COLOR_NEUTRAL="${COLOR_NEUTRAL:-#BCDDF6}"
COLOR_POSITIVE="${COLOR_POSITIVE:-#BFE8BE}"

# Train/eval colors for the comparison figure.
COLOR_TRAIN="${COLOR_TRAIN:-#82B4E6}"
COLOR_EVAL="${COLOR_EVAL:-#E9A3AA}"

# Reference-line colors.
COLOR_ZERO_LINE="${COLOR_ZERO_LINE:-#6B6B6B}"
COLOR_BOUNDARY_LINE="${COLOR_BOUNDARY_LINE:-#A7A7A7}"

# Curve/fill styling.
FILL_ALPHA="${FILL_ALPHA:-0.82}"
REGION_LINE_WIDTH="${REGION_LINE_WIDTH:-2.0}"
COMPARE_LINE_WIDTH="${COMPARE_LINE_WIDTH:-1.25}"

# Legend panel and legend patch styling.
LEGEND_PATCH_EDGE_COLOR="${LEGEND_PATCH_EDGE_COLOR:-#FFFFFF}"
LEGEND_PATCH_EDGE_WIDTH="${LEGEND_PATCH_EDGE_WIDTH:-0.6}"
LEGEND_FRAME_ALPHA="${LEGEND_FRAME_ALPHA:-0.92}"
LEGEND_EDGE_COLOR="${LEGEND_EDGE_COLOR:-#DDDDDD}"
LEGEND_FACE_COLOR="${LEGEND_FACE_COLOR:-white}"

# Output resolution for PNG. PDF is vector and mostly ignores DPI.
DPI="${DPI:-300}"

# Output formats. Keep "pdf" for paper figures; "png" is convenient for quick viewing.
FORMATS="${FORMATS:-png pdf}"

cd /data/anhao/OPD-Reward-Shaping/analysis_fig1a_log_ratio_distribution

/data/anhao/miniconda3/bin/python plot_fig1a_density.py \
  --outputs_dir "${OUTPUTS_DIR}" \
  --splits ${SPLITS} \
  --bins "${BINS}" \
  --x_min "${X_MIN}" \
  --x_max "${X_MAX}" \
  --neutral_width "${NEUTRAL_WIDTH}" \
  --smooth_window "${SMOOTH_WINDOW}" \
  --y_min "${Y_MIN}" \
  --y_max "${Y_MAX}" \
  --fig_width "${FIG_WIDTH}" \
  --fig_height "${FIG_HEIGHT}" \
  --compare_fig_width "${COMPARE_FIG_WIDTH}" \
  --compare_fig_height "${COMPARE_FIG_HEIGHT}" \
  --font_family "${FONT_FAMILY}" \
  --base_font_size "${BASE_FONT_SIZE}" \
  --label_font_size "${LABEL_FONT_SIZE}" \
  --title_font_size "${TITLE_FONT_SIZE}" \
  --tick_font_size "${TICK_FONT_SIZE}" \
  --legend_font_size "${LEGEND_FONT_SIZE}" \
  --show_title "${SHOW_TITLE}" \
  --split_title_template "${SPLIT_TITLE_TEMPLATE}" \
  --compare_title "${COMPARE_TITLE}" \
  --x_label "${X_LABEL}" \
  --y_label "${Y_LABEL}" \
  --color_negative "${COLOR_NEGATIVE}" \
  --color_neutral "${COLOR_NEUTRAL}" \
  --color_positive "${COLOR_POSITIVE}" \
  --color_train "${COLOR_TRAIN}" \
  --color_eval "${COLOR_EVAL}" \
  --color_zero_line "${COLOR_ZERO_LINE}" \
  --color_boundary_line "${COLOR_BOUNDARY_LINE}" \
  --fill_alpha "${FILL_ALPHA}" \
  --region_line_width "${REGION_LINE_WIDTH}" \
  --compare_line_width "${COMPARE_LINE_WIDTH}" \
  --legend_patch_edge_color "${LEGEND_PATCH_EDGE_COLOR}" \
  --legend_patch_edge_width "${LEGEND_PATCH_EDGE_WIDTH}" \
  --legend_frame_alpha "${LEGEND_FRAME_ALPHA}" \
  --legend_edge_color "${LEGEND_EDGE_COLOR}" \
  --legend_face_color "${LEGEND_FACE_COLOR}" \
  --dpi "${DPI}" \
  --formats ${FORMATS}
