# Figure 1a: Raw Log-Ratio Reward Distribution

This isolated analysis collects token-level raw log-ratio rewards for Figure 1a.

Pipeline:

1. Use the base student model to generate completions with vLLM.
2. Score the same `prompt + student completion` sequence with both student and teacher under teacher forcing.
3. Keep only completion tokens and mask the final terminal stop token if it is `<|endoftext|>` or `<|im_end|>`.
4. Plot the distribution of:

```text
log p_teacher(o_t | prompt, o_<t) - log p_student(o_t | prompt, o_<t)
```

## Smoke

```bash
cd /data/anhao/OPD-Reward-Shaping/analysis_fig1a_log_ratio_distribution
CUDA_VISIBLE_DEVICES=0 bash run_train.sh --limit 2 --max_new_tokens 32
CUDA_VISIBLE_DEVICES=0 bash run_eval.sh --limit 2 --max_new_tokens 32
```

## Full Candidate

```bash
cd /data/anhao/OPD-Reward-Shaping/analysis_fig1a_log_ratio_distribution
CUDA_VISIBLE_DEVICES=0 bash run_train.sh --limit 512 --max_new_tokens 1024
CUDA_VISIBLE_DEVICES=0 bash run_eval.sh --limit 512 --max_new_tokens 1024
```

## Redraw Paper-Style Density Figures

The model rollout/scoring step writes `token_log_ratio.parquet`. To redraw the paper-style density figures without rerunning models:

```bash
cd /data/anhao/OPD-Reward-Shaping/analysis_fig1a_log_ratio_distribution
bash plot_fig1a_density.sh
```

Edit `plot_fig1a_density.sh` to adjust:

- data/axis: `SPLITS`, `BINS`, `X_MIN`, `X_MAX`, `NEUTRAL_WIDTH`, `SMOOTH_WINDOW`, `Y_MIN`, `Y_MAX`
- output: `FORMATS`, `DPI`
- size/fonts: `FIG_WIDTH`, `FIG_HEIGHT`, `FONT_FAMILY`, `LABEL_FONT_SIZE`, `TITLE_FONT_SIZE`, `TICK_FONT_SIZE`, `LEGEND_FONT_SIZE`
- titles/labels: `SHOW_TITLE`, `SPLIT_TITLE_TEMPLATE`, `COMPARE_TITLE`, `X_LABEL`, `Y_LABEL`
- colors/style: `COLOR_NEGATIVE`, `COLOR_NEUTRAL`, `COLOR_POSITIVE`, `COLOR_TRAIN`, `COLOR_EVAL`, `FILL_ALPHA`, `REGION_LINE_WIDTH`, `COMPARE_LINE_WIDTH`

Example:

```bash
SHOW_TITLE=True \
TITLE_FONT_SIZE=13 \
LABEL_FONT_SIZE=14 \
COLOR_NEGATIVE="#F4A3A8" \
bash plot_fig1a_density.sh
```

## Outputs

```text
outputs/train/token_log_ratio.parquet
outputs/train/density_bins.csv
outputs/train/reward_density_styled.png
outputs/train/reward_density_styled.pdf

outputs/eval/token_log_ratio.parquet
outputs/eval/density_bins.csv
outputs/eval/reward_density_styled.png
outputs/eval/reward_density_styled.pdf

outputs/fig1a_density_bins_train_eval.csv
outputs/fig1a_train_eval_density_compare.png
outputs/fig1a_train_eval_density_compare.pdf
```

This directory is intentionally self-contained and does not modify the training code, data, or model directories.
