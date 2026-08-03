from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams


DEFAULT_ROOT = "/data/anhao/OPD-Reward-Shaping"
DEFAULT_STUDENT = f"{DEFAULT_ROOT}/models/Qwen3-0.6B-Base"
DEFAULT_TEACHER = f"{DEFAULT_ROOT}/models/Qwen3-4B"
DEFAULT_TRAIN = f"{DEFAULT_ROOT}/data/train/deepscaler_conversation.jsonl"
DEFAULT_EVAL = f"{DEFAULT_ROOT}/data/eval/math_test.jsonl"
DEFAULT_OUTPUT_ROOT = f"{DEFAULT_ROOT}/analysis_fig1a_log_ratio_distribution/outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Figure 1a raw log-ratio reward distribution.")
    parser.add_argument("--split", choices=["train", "eval"], required=True)
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--student_model_path", default=DEFAULT_STUDENT)
    parser.add_argument("--teacher_model_path", default=DEFAULT_TEACHER)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--score_batch_size", type=int, default=2)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.3)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--max_model_len", type=int, default=6144)
    parser.add_argument("--hist_min", type=float, default=-50.0)
    parser.add_argument("--hist_max", type=float, default=20.0)
    parser.add_argument("--hist_bins", type=int, default=200)
    return parser.parse_args()


def load_jsonl(path: str, split: str, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if split == "train":
                messages = obj.get("messages") or []
                prompt = ""
                for msg in messages:
                    if msg.get("role") == "user":
                        prompt = msg.get("content", "")
                        break
                if not prompt and messages:
                    prompt = messages[0].get("content", "")
                uid = f"train_{len(rows)}"
            else:
                prompt = obj.get("problem") or obj.get("question") or obj.get("prompt") or ""
                uid = obj.get("unique_id") or f"eval_{len(rows)}"
            rows.append(
                {
                    "sample_idx": len(rows),
                    "unique_id": uid,
                    "prompt": prompt,
                    "answer": obj.get("answer", ""),
                    "subject": obj.get("subject", ""),
                    "level": obj.get("level", ""),
                }
            )
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def render_prompt(tokenizer: AutoTokenizer, user_prompt: str) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def resolve_stop_ids(tokenizer: AutoTokenizer) -> list[int]:
    stop_ids: list[int] = []
    for token in ("<|endoftext|>", "<|im_end|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != tokenizer.unk_token_id and token_id not in stop_ids:
            stop_ids.append(int(token_id))
    return stop_ids


def run_student_rollout(args: argparse.Namespace, tokenizer: AutoTokenizer, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prompts = [render_prompt(tokenizer, ex["prompt"]) for ex in examples]
    stop_ids = resolve_stop_ids(tokenizer)
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_new_tokens,
        stop_token_ids=stop_ids,
    )
    llm = LLM(
        model=args.student_model_path,
        tokenizer=args.student_model_path,
        dtype=args.dtype,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    outputs = llm.generate(prompts, sampling_params)
    rollouts: list[dict[str, Any]] = []
    for ex, rendered_prompt, output in zip(examples, prompts, outputs):
        item = output.outputs[0]
        token_ids = [int(t) for t in item.token_ids]
        rollouts.append(
            {
                **ex,
                "rendered_prompt": rendered_prompt,
                "prompt_token_ids": tokenizer(rendered_prompt, add_special_tokens=False).input_ids,
                "completion_token_ids": token_ids,
                "completion_text": item.text,
                "finish_reason": str(item.finish_reason),
            }
        )
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return rollouts


def load_model(path: str, dtype: str) -> AutoModelForCausalLM:
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype]
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.to("cuda")
    return model


def make_batch(rollouts: list[dict[str, Any]], pad_id: int, stop_ids: set[int]) -> dict[str, Any]:
    sequences: list[list[int]] = []
    meta: list[dict[str, Any]] = []
    max_len = 0
    for rollout in rollouts:
        prompt_ids = list(rollout["prompt_token_ids"])
        completion_ids = list(rollout["completion_token_ids"])
        keep_positions = list(range(len(completion_ids)))
        masked_terminal_stop = False
        if completion_ids and completion_ids[-1] in stop_ids:
            keep_positions = keep_positions[:-1]
            masked_terminal_stop = True
        sequence = prompt_ids + completion_ids
        if not completion_ids or not keep_positions:
            continue
        sequences.append(sequence)
        max_len = max(max_len, len(sequence))
        meta.append(
            {
                "rollout": rollout,
                "prompt_len": len(prompt_ids),
                "completion_ids": completion_ids,
                "keep_positions": keep_positions,
                "masked_terminal_stop": masked_terminal_stop,
            }
        )
    input_ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.long)
    for i, sequence in enumerate(sequences):
        length = len(sequence)
        input_ids[i, :length] = torch.tensor(sequence, dtype=torch.long)
        attention_mask[i, :length] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask, "meta": meta}


@torch.no_grad()
def score_model(model: AutoModelForCausalLM, input_ids: torch.Tensor, attention_mask: torch.Tensor, meta: list[dict[str, Any]]) -> torch.Tensor:
    input_ids = input_ids.to("cuda")
    attention_mask = attention_mask.to("cuda")
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    batch_indices: list[int] = []
    logit_positions: list[int] = []
    targets: list[int] = []
    for row_idx, item in enumerate(meta):
        prompt_len = item["prompt_len"]
        completion_ids = item["completion_ids"]
        for token_pos in item["keep_positions"]:
            batch_indices.append(row_idx)
            logit_positions.append(prompt_len + token_pos - 1)
            targets.append(completion_ids[token_pos])
    logits = outputs.logits[
        torch.tensor(batch_indices, device=outputs.logits.device),
        torch.tensor(logit_positions, device=outputs.logits.device),
    ].float()
    target_tensor = torch.tensor(targets, device=logits.device, dtype=torch.long)
    target_logits = logits.gather(-1, target_tensor.unsqueeze(-1)).squeeze(-1)
    log_probs = target_logits - torch.logsumexp(logits, dim=-1)
    del outputs, logits
    return log_probs.detach().cpu()


def score_rollouts(args: argparse.Namespace, tokenizer: AutoTokenizer, rollouts: list[dict[str, Any]]) -> pd.DataFrame:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    stop_ids = set(resolve_stop_ids(tokenizer))
    student = load_model(args.student_model_path, args.dtype)
    teacher = load_model(args.teacher_model_path, args.dtype)

    rows: list[dict[str, Any]] = []
    for start in tqdm(range(0, len(rollouts), args.score_batch_size), desc="Scoring"):
        batch_rollouts = rollouts[start : start + args.score_batch_size]
        batch = make_batch(batch_rollouts, int(pad_id), stop_ids)
        if not batch["meta"]:
            continue
        student_logp = score_model(student, batch["input_ids"], batch["attention_mask"], batch["meta"])
        teacher_logp = score_model(teacher, batch["input_ids"], batch["attention_mask"], batch["meta"])
        cursor = 0
        for item in batch["meta"]:
            rollout = item["rollout"]
            completion_ids = item["completion_ids"]
            seq_len = len(completion_ids)
            for token_pos in item["keep_positions"]:
                s_logp = float(student_logp[cursor].item())
                t_logp = float(teacher_logp[cursor].item())
                token_id = int(completion_ids[token_pos])
                rows.append(
                    {
                        "sample_idx": int(rollout["sample_idx"]),
                        "unique_id": rollout["unique_id"],
                        "subject": rollout.get("subject", ""),
                        "level": rollout.get("level", ""),
                        "token_position": int(token_pos),
                        "sequence_length": int(seq_len),
                        "relative_position": float(token_pos / max(seq_len - 1, 1)),
                        "token_id": token_id,
                        "token_text": tokenizer.decode([token_id], skip_special_tokens=False),
                        "student_logprob": s_logp,
                        "teacher_logprob": t_logp,
                        "log_ratio": t_logp - s_logp,
                        "finish_reason": rollout["finish_reason"],
                        "masked_terminal_stop": bool(item["masked_terminal_stop"]),
                    }
                )
                cursor += 1

    del student, teacher
    gc.collect()
    torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def save_rollouts(path: Path, rollouts: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rollout in rollouts:
            record = {
                "sample_idx": rollout["sample_idx"],
                "unique_id": rollout["unique_id"],
                "prompt": rollout["prompt"],
                "answer": rollout.get("answer", ""),
                "completion_text": rollout["completion_text"],
                "completion_len": len(rollout["completion_token_ids"]),
                "finish_reason": rollout["finish_reason"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def summarize(values: np.ndarray) -> dict[str, Any]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"num_tokens": 0}
    percentiles = np.percentile(finite, [0.1, 1, 5, 50, 95, 99, 99.9])
    return {
        "num_tokens": int(finite.size),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "p0.1": float(percentiles[0]),
        "p1": float(percentiles[1]),
        "p5": float(percentiles[2]),
        "p50": float(percentiles[3]),
        "p95": float(percentiles[4]),
        "p99": float(percentiles[5]),
        "p99.9": float(percentiles[6]),
        "frac_lt_-5": float(np.mean(finite < -5)),
        "frac_lt_-10": float(np.mean(finite < -10)),
        "frac_lt_-20": float(np.mean(finite < -20)),
        "frac_lt_-40": float(np.mean(finite < -40)),
        "frac_gt_5": float(np.mean(finite > 5)),
        "frac_gt_10": float(np.mean(finite > 10)),
    }


def plot_histogram(values: np.ndarray, summary: dict[str, Any], out_path: Path, title: str, args: argparse.Namespace) -> None:
    finite = values[np.isfinite(values)]
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=200)
    ax.hist(finite, bins=args.hist_bins, range=(args.hist_min, args.hist_max), color="#4C78A8", alpha=0.85)
    for key, color in [("p1", "#E45756"), ("p50", "#222222"), ("p99", "#54A24B")]:
        if key in summary and math.isfinite(summary[key]):
            ax.axvline(summary[key], color=color, linestyle="--", linewidth=1.2, label=key)
    ax.set_yscale("log")
    ax.set_xlabel("Raw log-ratio reward")
    ax.set_ylabel("Token frequency")
    ax.set_title(title)
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def maybe_plot_compare(output_root: Path, args: argparse.Namespace) -> None:
    paths = {
        "train": output_root / "train" / "token_log_ratio.parquet",
        "eval": output_root / "eval" / "token_log_ratio.parquet",
    }
    if not all(path.exists() for path in paths.values()):
        return
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=200)
    for split, path in paths.items():
        values = pd.read_parquet(path)["log_ratio"].to_numpy()
        values = values[np.isfinite(values)]
        ax.hist(
            values,
            bins=args.hist_bins,
            range=(args.hist_min, args.hist_max),
            histtype="step",
            linewidth=1.6,
            label=f"{split} (n={values.size})",
        )
    ax.set_yscale("log")
    ax.set_xlabel("Raw log-ratio reward")
    ax.set_ylabel("Token frequency")
    ax.set_title("Figure 1a candidate: train vs eval")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_root / "fig1a_train_eval_compare.png")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_path = args.data_path or (DEFAULT_TRAIN if args.split == "train" else DEFAULT_EVAL)
    output_root = Path(args.output_root)
    split_dir = output_root / args.split
    split_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.student_model_path, trust_remote_code=True)
    examples = load_jsonl(data_path, args.split, args.limit)
    print(f"Loaded {len(examples)} {args.split} examples from {data_path}")
    rollouts = run_student_rollout(args, tokenizer, examples)
    save_rollouts(split_dir / "rollouts.jsonl", rollouts)
    df = score_rollouts(args, tokenizer, rollouts)
    parquet_path = split_dir / "token_log_ratio.parquet"
    df.to_parquet(parquet_path, index=False)

    values = df["log_ratio"].to_numpy() if len(df) else np.array([])
    summary = summarize(values)
    summary.update(
        {
            "split": args.split,
            "num_prompts": len(examples),
            "num_rollouts": len(rollouts),
            "data_path": data_path,
            "student_model_path": args.student_model_path,
            "teacher_model_path": args.teacher_model_path,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "terminal_stop_masked_count": int(df.groupby("sample_idx")["masked_terminal_stop"].first().sum()) if len(df) else 0,
        }
    )
    with (split_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    plot_histogram(values, summary, split_dir / "reward_histogram.png", f"{args.split}: raw log-ratio reward", args)
    maybe_plot_compare(output_root, args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote outputs to {split_dir}")


if __name__ == "__main__":
    main()
