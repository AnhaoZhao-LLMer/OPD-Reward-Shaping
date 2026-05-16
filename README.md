# OPD Training Dynamics

This workspace compares sampled-token reward choices for on-policy distillation.

The code uses local copies of the TRL checkout and `factorized_gold` overlay
inside this workspace. Training scripts only need paths under
`/code/opd_stability/training_dynamics`, plus the shared model paths.

## Rewards

- `sampled_log_ratio`: `reward = log p_teacher(o_t) - log p_student(o_t)`
- `sampled_prob_diff`: `reward = p_teacher(o_t) - p_student(o_t)`

Both use the same policy-gradient surrogate:

```text
loss = mean(-detach(reward) * log p_student(o_t))
```

REOPOLD-NoRho is implemented as a separate trainer and entrypoint. It uses:

```text
R_t = log p_teacher(o_t) - log p_student(o_t)
lower_bound = log(lambda / (1 - lambda))
R_hat_t = max(sg(R_t), lower_bound)
loss = sum_t -M_t * detach(R_hat_t) * log p_student(o_t) / max(sum_t M_t, 1)
```

Phase I masks tokens with `R_t >= lower_bound`; phase II keeps the top entropy
fraction across the whole gradient accumulation window.

## Rollout Stop Tokens

vLLM rollout accepts both Qwen stop tokens for student generation:

- `<|endoftext|>` (`151643`)
- `<|im_end|>` (`151645`)

Training rollout and eval rollout both use this stop-token set. During training,
the final generated stop token can be handled with `TERMINAL_STOP_TARGET`:

- `im_end` (default): if the last completion token is `<|endoftext|>` or `<|im_end|>`, gather/loss uses `<|im_end|>` as the target.
- `mask`: the final generated stop token is excluded from reward/loss.
- `raw`: keep the original generated token target.
- `cross_eos`: if the last completion token is `<|endoftext|>`, student/loss use `<|endoftext|>` while teacher uses `<|im_end|>`.

Only the last completion token is eligible for this handling; prompt tokens and
non-stop final tokens are unchanged.

## Reward Position Plots

Training can save token-index diagnostic plots from the same on-policy tokens
used for loss. Set the cadence with `REWARD_POSITION_PLOT_STEPS`; `0` disables
it. When enabled, the first non-empty training step is also saved as an initial
snapshot.

```bash
REWARD_POSITION_PLOT_STEPS=50 bash scripts/run_prob_diff.sh
REWARD_POSITION_PLOT_STEPS=0 bash scripts/run_prob_diff.sh
```

Outputs are written under the run checkpoint directory in `reward_position/`:
per-step folders with `metrics.csv` and signal curves, plus continuously updated
heatmaps rebuilt from all saved step folders. Signals include reward, student
entropy, teacher entropy, student/teacher top-1 probability, and the teacher
top-1 probability gap against the student.

## Smoke

```bash
cd /code/opd_stability/training_dynamics
bash scripts/run_pair_smoke.sh
bash scripts/run_reopold_smoke.sh
```

The pair smoke executes `sampled_log_ratio` and `sampled_prob_diff` for 3 steps
each with 5 eval samples. The REOPOLD smoke runs 3 steps with switch step 2 so
both phases are covered.

## Full Runs

Edit `scripts/common.sh` or override environment variables, then run:

```bash
bash scripts/run_log_ratio.sh
bash scripts/run_prob_diff.sh
bash scripts/run_reopold.sh
```

For terminal-stop ablations, override the target strategy:

```bash
TERMINAL_STOP_TARGET=raw bash scripts/run_prob_diff.sh
TERMINAL_STOP_TARGET=mask bash scripts/run_prob_diff.sh
TERMINAL_STOP_TARGET=im_end bash scripts/run_prob_diff.sh
TERMINAL_STOP_TARGET=cross_eos bash scripts/run_prob_diff.sh
```

REOPOLD defaults use `MAX_STEPS=1500`, `REOPOLD_SWITCH_STEP=500`,
`REOPOLD_LAMBDA=0.3`, and `REOPOLD_ENTROPY_TOP_FRACTION=0.2`.

Defaults use copied data in:

- `data/train/deepscaler_conversation.jsonl`
- `data/eval/math_test.jsonl`
