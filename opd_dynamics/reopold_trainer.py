from __future__ import annotations

import math
from typing import Any

import torch

from factorized_gold.stop_tokens import apply_dual_eos_stop_token_ids
from factorized_gold.trainer import FactorizedGOLDTrainer
from trl.experimental.utils import empty_cache

from .reward_position import RewardPositionCallback, RewardPositionTracker, build_reward_position_signals
from .terminal_stop import apply_cross_eos_terminal_stop_target, apply_terminal_stop_target


class REOPOLDNoRhoTrainer(FactorizedGOLDTrainer):
    """REOPOLD without importance-ratio correction.

    The reward mask and denominator are computed over the whole gradient
    accumulation window to avoid length bias across micro-batches.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reopold_lambda = float(getattr(self.args, "reopold_lambda", 0.3))
        self.reopold_entropy_top_fraction = float(getattr(self.args, "reopold_entropy_top_fraction", 0.2))
        self.reopold_switch_step = int(getattr(self.args, "reopold_switch_step", 500))
        self.terminal_stop_target = getattr(self.args, "terminal_stop_target", "im_end")
        self.reopold_lower_bound = math.log(self.reopold_lambda / (1.0 - self.reopold_lambda))
        apply_dual_eos_stop_token_ids(self)
        self.reward_position_tracker = RewardPositionTracker.from_args(self.args)
        if self.reward_position_tracker.enabled:
            self.add_callback(RewardPositionCallback(self))

    def _record_train_scalar(self, key: str, value: torch.Tensor | float | int) -> None:
        if isinstance(value, torch.Tensor):
            value = float(value.detach().float().cpu().item())
        self._metrics["train"][key].append(float(value))

    def _record_terminal_stop_stats(self, stats: dict[str, int]) -> None:
        for key, value in stats.items():
            self._record_train_scalar(key, value)

    def _summarize_tensor(self, prefix: str, values: torch.Tensor) -> None:
        if values.numel() == 0:
            return
        values = values.detach().float()
        self._record_train_scalar(f"{prefix}_mean", values.mean())
        self._record_train_scalar(f"{prefix}_std", values.std(unbiased=False))
        self._record_train_scalar(f"{prefix}_min", values.min())
        self._record_train_scalar(f"{prefix}_max", values.max())
        self._record_train_scalar(f"{prefix}_p05", torch.quantile(values, 0.05))
        self._record_train_scalar(f"{prefix}_p95", torch.quantile(values, 0.95))

    def _fill_buffer(self, generation_batch: dict[str, torch.Tensor | Any], buffer_steps: int):
        if getattr(self.args, "trajectory_source", "student") != "student":
            raise ValueError("REOPOLDNoRhoTrainer expects trajectory_source='student'.")
        super()._fill_buffer(generation_batch, buffer_steps)
        self._precompute_reopold_window()

    def _compute_window_stats_for_inputs(self, inputs: dict[str, torch.Tensor | Any]):
        outputs_student = self.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            use_cache=False,
        )
        outputs_teacher = self.teacher_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            use_cache=False,
        )

        prompt_length = inputs["prompts"].shape[1]
        shifted_student_logits = outputs_student.logits[:, prompt_length - 1 : -1, :]
        shifted_teacher_logits = outputs_teacher.logits[:, prompt_length - 1 : -1, :]
        shifted_labels = inputs["labels"][:, prompt_length:]
        base_mask = shifted_labels != -100
        if self.terminal_stop_target == "cross_eos":
            terminal = apply_cross_eos_terminal_stop_target(shifted_labels, base_mask, self.processing_class)
            student_labels = terminal.student_labels
            teacher_labels = terminal.teacher_labels
            effective_mask = terminal.mask
        else:
            terminal = apply_terminal_stop_target(
                shifted_labels,
                base_mask,
                self.processing_class,
                self.terminal_stop_target,
            )
            student_labels = terminal.labels
            teacher_labels = terminal.labels
            effective_mask = terminal.mask
        safe_student_labels = student_labels.masked_fill(~effective_mask, 0).long()
        safe_teacher_labels = teacher_labels.masked_fill(~effective_mask, 0).long()

        student_log_probs = torch.log_softmax(shifted_student_logits.float(), dim=-1)
        teacher_log_probs = torch.log_softmax(shifted_teacher_logits.float(), dim=-1)
        student_logp_full = student_log_probs.gather(-1, safe_student_labels.unsqueeze(-1)).squeeze(-1)
        teacher_logp_full = teacher_log_probs.gather(-1, safe_teacher_labels.unsqueeze(-1)).squeeze(-1)
        entropy_full = -(student_log_probs.exp() * student_log_probs).sum(dim=-1)

        log_ratio_full = teacher_logp_full - student_logp_full
        prob_diff_full = teacher_logp_full.exp() - student_logp_full.exp()
        position_signals = None
        if self.reward_position_tracker.enabled:
            position_signals = build_reward_position_signals(log_ratio_full, student_log_probs, teacher_log_probs)
        return effective_mask, terminal.stats, student_logp_full, log_ratio_full, prob_diff_full, entropy_full, position_signals

    def _empty_reopold_records(self, records: list[tuple[int, dict[str, torch.Tensor | Any], torch.Tensor]]) -> None:
        for idx, inputs, mask in records:
            updated_inputs = dict(inputs)
            updated_inputs["reopold_reward"] = torch.zeros_like(mask, dtype=torch.float32)
            updated_inputs["reopold_mask"] = torch.zeros_like(mask, dtype=torch.bool)
            updated_inputs["reopold_global_selected_count"] = torch.tensor(1.0, dtype=torch.float32, device=mask.device)
            self._buffered_inputs[idx] = updated_inputs

    def _precompute_reopold_window(self) -> None:
        records = []
        flat_log_ratio = []
        flat_prob_diff = []
        flat_entropy = []
        flat_student_prob = []
        terminal_totals = {
            "terminal_stop_endoftext_count": 0,
            "terminal_stop_im_end_count": 0,
            "terminal_stop_missing_count": 0,
            "terminal_stop_canonicalized_count": 0,
            "terminal_stop_masked_count": 0,
            "terminal_stop_cross_eos_count": 0,
        }

        model_was_training = self.model.training
        self.model.eval()
        self.teacher_model.eval()
        try:
            with torch.no_grad():
                for idx, inputs in enumerate(getattr(self, "_buffered_inputs", [])):
                    if inputs is None or "labels" not in inputs:
                        continue
                    (
                        mask,
                        terminal_stats,
                        student_logp_full,
                        log_ratio_full,
                        prob_diff_full,
                        entropy_full,
                        position_signals,
                    ) = (
                        self._compute_window_stats_for_inputs(inputs)
                    )
                    for key, value in terminal_stats.items():
                        terminal_totals[key] += int(value)
                    records.append((idx, inputs, mask, log_ratio_full, prob_diff_full, entropy_full, position_signals))
                    if not mask.any():
                        continue
                    flat_log_ratio.append(log_ratio_full[mask].detach())
                    flat_prob_diff.append(prob_diff_full[mask].detach())
                    flat_entropy.append(entropy_full[mask].detach())
                    flat_student_prob.append(student_logp_full[mask].exp().detach())
        finally:
            self.model.train(model_was_training)

        self._record_terminal_stop_stats(terminal_totals)

        if not flat_log_ratio:
            self._empty_reopold_records([(idx, inputs, mask) for idx, inputs, mask, *_ in records])
            empty_cache()
            return

        all_log_ratio = torch.cat(flat_log_ratio)
        all_prob_diff = torch.cat(flat_prob_diff)
        all_entropy = torch.cat(flat_entropy)
        all_student_prob = torch.cat(flat_student_prob)
        lower_bound = torch.tensor(self.reopold_lower_bound, dtype=all_log_ratio.dtype, device=all_log_ratio.device)
        all_clipped_reward = torch.maximum(all_log_ratio, lower_bound)

        phase = 0 if int(self.state.global_step) < self.reopold_switch_step else 1
        entropy_threshold = None
        if phase == 0:
            global_selected = all_log_ratio >= lower_bound
        else:
            quantile = 1.0 - self.reopold_entropy_top_fraction
            entropy_threshold = torch.quantile(all_entropy.detach().float(), quantile)
            global_selected = all_entropy >= entropy_threshold

        selected_count = int(global_selected.sum().detach().cpu().item())
        normalizer_value = float(max(selected_count, 1))
        selected_reward = all_clipped_reward[global_selected]

        self._record_train_scalar("train_reopold_phase", phase)
        self._record_train_scalar("train_reopold_lower_bound", lower_bound)
        if entropy_threshold is not None:
            self._record_train_scalar("train_reopold_entropy_threshold", entropy_threshold)
        self._record_train_scalar("train_reopold_selected_token_count", selected_count)
        self._record_train_scalar("train_reopold_total_token_count", all_log_ratio.numel())
        self._record_train_scalar("train_reopold_mask_fraction", global_selected.float().mean())
        self._summarize_tensor("train_reward", selected_reward)
        self._summarize_tensor("train_raw_reward", all_log_ratio)
        self._summarize_tensor("train_clipped_reward", all_clipped_reward)
        self._summarize_tensor("train_log_ratio", all_log_ratio)
        self._summarize_tensor("train_prob_diff", all_prob_diff)
        self._record_train_scalar("train_policy_entropy", all_entropy.mean())
        self._record_train_scalar("train_student_sampled_prob_mean", all_student_prob.mean())
        self._record_train_scalar("train_abs_prob_diff_gt_0.01", (all_prob_diff.abs() > 0.01).float().mean())
        self._record_train_scalar("train_abs_log_ratio_gt_0.1", (all_log_ratio.abs() > 0.1).float().mean())

        for idx, inputs, mask, log_ratio_full, _prob_diff_full, entropy_full, position_signals in records:
            record_lower_bound = torch.tensor(
                self.reopold_lower_bound,
                dtype=log_ratio_full.dtype,
                device=log_ratio_full.device,
            )
            reward_full = torch.maximum(log_ratio_full, record_lower_bound).detach()
            if phase == 0:
                selected_full = mask & (log_ratio_full >= record_lower_bound)
            else:
                assert entropy_threshold is not None
                selected_full = mask & (entropy_full >= entropy_threshold.to(entropy_full.device))

            updated_inputs = dict(inputs)
            updated_inputs["reopold_reward"] = reward_full
            updated_inputs["reopold_mask"] = selected_full.detach()
            updated_inputs["reopold_global_selected_count"] = torch.tensor(
                normalizer_value,
                dtype=torch.float32,
                device=log_ratio_full.device,
            )
            self._buffered_inputs[idx] = updated_inputs
            if self.reward_position_tracker.enabled:
                assert position_signals is not None
                position_signals = dict(position_signals)
                position_signals["reward"] = reward_full
                self.reward_position_tracker.record(position_signals, selected_full)

        empty_cache()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.use_uld_loss:
            raise ValueError("REOPOLDNoRhoTrainer does not support use_uld_loss=True.")
        for key in ("reopold_reward", "reopold_mask", "reopold_global_selected_count"):
            if key not in inputs:
                raise ValueError(f"Missing {key}; REOPOLD window precompute did not run.")

        outputs_student = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            use_cache=False,
        )

        prompt_length = inputs["prompts"].shape[1]
        shifted_student_logits = outputs_student.logits[:, prompt_length - 1 : -1, :]
        shifted_labels = inputs["labels"][:, prompt_length:]
        base_mask = shifted_labels != -100
        if self.terminal_stop_target == "cross_eos":
            terminal = apply_cross_eos_terminal_stop_target(shifted_labels, base_mask, self.processing_class)
            loss_labels = terminal.loss_labels
            effective_mask = terminal.mask
        else:
            terminal = apply_terminal_stop_target(
                shifted_labels,
                base_mask,
                self.processing_class,
                self.terminal_stop_target,
            )
            loss_labels = terminal.labels
            effective_mask = terminal.mask
        safe_loss_labels = loss_labels.masked_fill(~effective_mask, 0).long()

        student_log_probs = torch.log_softmax(shifted_student_logits.float(), dim=-1)
        student_logp_full = student_log_probs.gather(-1, safe_loss_labels.unsqueeze(-1)).squeeze(-1)

        selected_mask = inputs["reopold_mask"].to(student_logp_full.device).bool() & effective_mask
        reward = inputs["reopold_reward"].to(student_logp_full.device).detach()
        normalizer = inputs["reopold_global_selected_count"].to(student_logp_full.device).float().clamp_min(1.0)

        if selected_mask.any():
            loss = -(reward[selected_mask] * student_logp_full[selected_mask]).sum() / normalizer
        else:
            loss = outputs_student.logits.sum() * 0.0

        ga_steps = float(getattr(self, "current_gradient_accumulation_steps", self.args.gradient_accumulation_steps))
        loss = loss * ga_steps
        empty_cache()
        return (loss, outputs_student) if return_outputs else loss
