# Rebuttal experiments

This directory contains rebuttal-only evaluation assets and outputs. Model weights remain under
`/data1/anhaozhao/opd_quant_teacher/base_models` and are treated as read-only inputs.

Current smoke experiment:

`experiments/qwen3_4b_non_thinking_code_avg8_maxlen4096`

Run only the smoke test with:

```bash
bash /data/anhao/OPD-Reward-Shaping/rebuttal/experiments/qwen3_4b_non_thinking_code_avg8_maxlen4096/scripts/run_smoke.sh
```

The script is intentionally limited to two tasks per benchmark and never launches a full run.
