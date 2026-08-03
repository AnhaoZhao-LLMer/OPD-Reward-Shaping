#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "train" / "deepscaler_conversation.jsonl"
DEFAULT_STUDENT = str(PROJECT_ROOT / "models" / "Qwen3-0.6B-Base")
DEFAULT_TEACHER = "Qwen/Qwen3-4B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare BF16 vs INT4 teacher scoring on student rollouts.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--student-model", default=DEFAULT_STUDENT)
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--power-alpha", type=float, default=0.4)
    parser.add_argument("--rollout-backend", choices=["vllm", "transformers"], default="vllm")
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use only local model files/cache. Disable this explicitly if you want Hugging Face downloads.",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def cuda_peak_gib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1024**3


def cuda_allocated_gib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / 1024**3


def cleanup_model(model=None) -> None:
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def load_prompt_messages(dataset_path: Path, num_samples: int, seed: int) -> list[list[dict[str, str]]]:
    rows: list[list[dict[str, str]]] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            prompt_messages = []
            for message in payload["messages"]:
                if message.get("role") == "assistant":
                    break
                prompt_messages.append({"role": message["role"], "content": message["content"]})
            if prompt_messages:
                rows.append(prompt_messages)
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:num_samples]


def apply_prompt_template(tokenizer, messages: list[dict[str, str]]) -> str:
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def generate_with_vllm(args: argparse.Namespace, tokenizer, prompts: list[str]) -> list[str]:
    from vllm import LLM, SamplingParams

    sampling_params = SamplingParams(
        n=1,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
    )
    llm = LLM(
        model=str(args.student_model),
        trust_remote_code=args.trust_remote_code,
        max_model_len=min(6144, tokenizer.model_max_length if tokenizer.model_max_length < 100000 else 6144),
        gpu_memory_utilization=0.25,
        disable_log_stats=True,
    )
    try:
        outputs = llm.generate(prompts, sampling_params)
        return [item.outputs[0].text for item in outputs]
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel

            destroy_model_parallel()
        except Exception:
            pass


def generate_with_transformers(args: argparse.Namespace, tokenizer, prompts: list[str]) -> list[str]:
    model = AutoModelForCausalLM.from_pretrained(
        args.student_model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.eval()
    outputs: list[str] = []
    try:
        for prompt in prompts:
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_new_tokens=args.max_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            completion_ids = generated[0, encoded["input_ids"].shape[1] :]
            outputs.append(tokenizer.decode(completion_ids, skip_special_tokens=True))
    finally:
        cleanup_model(model)
    return outputs


def build_rollouts(args: argparse.Namespace, tokenizer) -> list[dict[str, str]]:
    messages = load_prompt_messages(args.dataset, args.num_samples, args.seed)
    prompt_texts = [apply_prompt_template(tokenizer, item) for item in messages]
    if args.rollout_backend == "vllm":
        completions = generate_with_vllm(args, tokenizer, prompt_texts)
    else:
        completions = generate_with_transformers(args, tokenizer, prompt_texts)
    return [
        {"prompt": prompt, "completion": completion, "full_text": prompt + completion}
        for prompt, completion in zip(prompt_texts, completions, strict=True)
    ]


def score_logps(model, tokenizer, rollouts: list[dict[str, str]]) -> tuple[torch.Tensor, torch.Tensor]:
    all_logps: list[torch.Tensor] = []
    all_top1: list[torch.Tensor] = []
    for rollout in rollouts:
        prompt_ids = tokenizer(rollout["prompt"], add_special_tokens=False)["input_ids"]
        full = tokenizer(rollout["full_text"], return_tensors="pt", add_special_tokens=False)
        input_ids = full["input_ids"].to(model.device)
        attention_mask = full["attention_mask"].to(model.device)
        prompt_len = len(prompt_ids)
        if input_ids.shape[1] <= prompt_len:
            continue
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        shifted_logits = logits[:, prompt_len - 1 : -1, :].float()
        labels = input_ids[:, prompt_len:].long()
        log_probs = torch.log_softmax(shifted_logits, dim=-1)
        token_logps = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1).detach().cpu()
        top1 = shifted_logits.argmax(dim=-1).detach().cpu()
        all_logps.append(token_logps.reshape(-1))
        all_top1.append(top1.reshape(-1))
    return torch.cat(all_logps), torch.cat(all_top1)


def load_scorer(model_path: str, trust_remote_code: bool, local_files_only: bool, quantized: bool):
    kwargs = dict(trust_remote_code=trust_remote_code, local_files_only=local_files_only, device_map={"": 0})
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.eval()
    return model


def main() -> int:
    args = parse_args()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(
        args.student_model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[rollout] backend={args.rollout_backend} samples={args.num_samples}")
    rollouts = build_rollouts(args, tokenizer)
    rollout_lengths = [len(tokenizer(item["completion"], add_special_tokens=False)["input_ids"]) for item in rollouts]
    print(f"[rollout] completions={len(rollouts)} avg_tokens={sum(rollout_lengths) / max(len(rollout_lengths), 1):.1f}")

    cleanup_model()
    print("[score] loading student scorer")
    student = load_scorer(args.student_model, args.trust_remote_code, args.local_files_only, quantized=False)
    student_logps, _student_top1 = score_logps(student, tokenizer, rollouts)
    student_current = cuda_allocated_gib()
    student_peak = cuda_peak_gib()
    del student
    cleanup_model()

    print("[score] loading BF16 teacher")
    bf16_teacher = load_scorer(args.teacher_model, args.trust_remote_code, args.local_files_only, quantized=False)
    bf16_logps, bf16_top1 = score_logps(bf16_teacher, tokenizer, rollouts)
    bf16_current = cuda_allocated_gib()
    bf16_peak = cuda_peak_gib()
    del bf16_teacher
    cleanup_model()

    print("[score] loading INT4 teacher")
    int4_teacher = load_scorer(args.teacher_model, args.trust_remote_code, args.local_files_only, quantized=True)
    int4_logps, int4_top1 = score_logps(int4_teacher, tokenizer, rollouts)
    int4_current = cuda_allocated_gib()
    int4_peak = cuda_peak_gib()
    del int4_teacher
    cleanup_model()

    token_count = min(len(student_logps), len(bf16_logps), len(int4_logps))
    student_logps = student_logps[:token_count]
    bf16_logps = bf16_logps[:token_count]
    int4_logps = int4_logps[:token_count]
    bf16_top1 = bf16_top1[:token_count]
    int4_top1 = int4_top1[:token_count]

    logp_abs = (bf16_logps - int4_logps).abs()
    bf16_reward = torch.exp(args.power_alpha * bf16_logps) - torch.exp(args.power_alpha * student_logps)
    int4_reward = torch.exp(args.power_alpha * int4_logps) - torch.exp(args.power_alpha * student_logps)
    reward_abs = (bf16_reward - int4_reward).abs()

    metrics = {
        "num_samples": len(rollouts),
        "completion_tokens": int(token_count),
        "avg_completion_tokens": sum(rollout_lengths) / max(len(rollout_lengths), 1),
        "teacher_logp_mae": float(logp_abs.mean().item()),
        "teacher_logp_max_error": float(logp_abs.max().item()),
        "reward_mae": float(reward_abs.mean().item()),
        "reward_max_error": float(reward_abs.max().item()),
        "reward_sign_agreement": float((bf16_reward.sign() == int4_reward.sign()).float().mean().item()),
        "top1_agreement": float((bf16_top1 == int4_top1).float().mean().item()),
        "student_bf16_gpu_memory_gib": student_current,
        "student_bf16_gpu_memory_peak_gib": student_peak,
        "bf16_teacher_gpu_memory_gib": bf16_current,
        "bf16_teacher_gpu_memory_peak_gib": bf16_peak,
        "int4_teacher_gpu_memory_gib": int4_current,
        "int4_teacher_gpu_memory_peak_gib": int4_peak,
        "power_alpha": args.power_alpha,
    }
    print(json.dumps(metrics, indent=2, sort_keys=True))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[done] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
