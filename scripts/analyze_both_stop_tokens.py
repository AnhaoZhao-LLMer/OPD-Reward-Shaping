#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze which EOS token stops vLLM rollouts.")
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--eval_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.4)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    return parser.parse_args()


def read_rows(path: Path, limit: int | None):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and len(rows) >= limit:
                break
            item = json.loads(line)
            question = item.get("question") or item.get("problem") or item.get("prompt")
            if not question:
                continue
            rows.append(
                {
                    "row_idx": i,
                    "sample_idx": item.get("sample_idx", i),
                    "question": question,
                    "gold_answer": item.get("gold_answer") or item.get("answer"),
                }
            )
    return rows


def build_prompt(tokenizer, question: str) -> str:
    messages = [{"role": "user", "content": question}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def token_id(tokenizer, token: str) -> int | None:
    value = tokenizer.convert_tokens_to_ids(token)
    return value if isinstance(value, int) and value >= 0 else None


def label_last_token(last_id: int | None, endoftext_id: int | None, im_end_id: int | None) -> str:
    if last_id is None:
        return "none"
    if endoftext_id is not None and last_id == endoftext_id:
        return "endoftext"
    if im_end_id is not None and last_id == im_end_id:
        return "im_end"
    return "other"


def marker(label: str) -> str:
    return {
        "endoftext": "[STOP_TOKEN=<|endoftext|>]",
        "im_end": "[STOP_TOKEN=<|im_end|>]",
        "none": "[NO_TOKENS]",
    }.get(label, "[LAST_TOKEN=other]")


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint_path)
    eval_jsonl = Path(args.eval_jsonl)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), trust_remote_code=True)
    endoftext_id = token_id(tokenizer, "<|endoftext|>")
    im_end_id = token_id(tokenizer, "<|im_end|>")
    stop_token_ids = [x for x in [endoftext_id, im_end_id] if x is not None]
    if not stop_token_ids:
        raise ValueError("Could not resolve <|endoftext|> or <|im_end|> from tokenizer.")

    rows = read_rows(eval_jsonl, args.limit)
    prompts = [build_prompt(tokenizer, row["question"]) for row in rows]

    llm = LLM(
        model=str(checkpoint),
        tokenizer=str(checkpoint),
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        stop_token_ids=stop_token_ids,
    )
    outputs = llm.generate(prompts, sampling_params=sampling_params)

    details = []
    counts = Counter()
    for row, output in zip(rows, outputs, strict=True):
        candidate = output.outputs[0]
        ids = list(candidate.token_ids)
        last_id = ids[-1] if ids else None
        label = label_last_token(last_id, endoftext_id, im_end_id)
        finish_reason = str(candidate.finish_reason)
        hit_max = finish_reason == "length" or len(ids) >= args.max_tokens
        counts[label] += 1
        counts[f"finish_{finish_reason}"] += 1
        if hit_max:
            counts["hit_max"] += 1

        tail = candidate.text[-500:]
        details.append(
            {
                "sample_idx": row["sample_idx"],
                "finish_reason": finish_reason,
                "token_len": len(ids),
                "last_token_id": last_id,
                "last_token_label": label,
                "hit_max_tokens": hit_max,
                "tail_text_with_stop_marker": tail + "\n" + marker(label),
                "question": row["question"],
                "gold_answer": row["gold_answer"],
            }
        )

    summary = {
        "checkpoint_path": str(checkpoint),
        "eval_jsonl": str(eval_jsonl),
        "num_samples": len(details),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "endoftext_id": endoftext_id,
        "im_end_id": im_end_id,
        "stop_token_ids": stop_token_ids,
        "counts": dict(counts),
        "avg_token_len": sum(x["token_len"] for x in details) / max(len(details), 1),
    }

    with (output_dir / "details.jsonl").open("w", encoding="utf-8") as f:
        for row in details:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with (output_dir / "tails.md").open("w", encoding="utf-8") as f:
        f.write("# Both-Stop Token Tails\n\n")
        f.write(f"stop_token_ids = {stop_token_ids}\n\n")
        for row in details:
            f.write(f"## sample_idx={row['sample_idx']} label={row['last_token_label']} finish={row['finish_reason']} len={row['token_len']}\n\n")
            f.write("```text\n")
            f.write(row["tail_text_with_stop_marker"])
            f.write("\n```\n\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
