#!/usr/bin/env python3
"""Upload final OPD reward-shaping checkpoints to public Hugging Face repos."""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError


DEFAULT_ROOT = Path(
    "/workspace/anhao/OPD-Reward-Shaping/experiments/"
    "power_diff_reward_sampled_power_diff_studentQwen3-0.6B-Base_teacherQwen3-4B/"
    "non_thinking/maxlen1024/terminal_mask"
)
DEFAULT_CHECKPOINT = "checkpoint-1500"
DEFAULT_REPO_PREFIX = "opd-power-diff-student-qwen3-0.6b-teacher-qwen3-4b"
INFERENCE_ALLOW_PATTERNS = [
    "model*.safetensors",
    "*.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
]

STUDENT_MODEL = "Qwen3-0.6B-Base"
TEACHER_MODEL = "Qwen3-4B"
REWARD_MODE = "sampled_power_diff"
TERMINAL_STOP_TARGET = "mask"
MAX_COMPLETION_LENGTH = 1024


@dataclass(frozen=True)
class UploadItem:
    exp_dir: Path
    run_dir: Path
    checkpoint_dir: Path
    alpha_tag: str
    alpha_value: str
    repo_name: str
    size_bytes: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create public Hugging Face repos and upload checkpoint-1500 for each OPD alpha run."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Root directory containing alpha experiment dirs.")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Checkpoint directory name to upload.")
    parser.add_argument("--namespace", help="Hugging Face user or org namespace. Defaults to token owner.")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Hugging Face token. Defaults to HF_TOKEN.")
    parser.add_argument("--repo-prefix", default=DEFAULT_REPO_PREFIX, help="Prefix for generated repo names.")
    parser.add_argument("--limit", type=int, help="Upload only the first N discovered checkpoints.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned uploads without creating repos or uploading.")
    parser.add_argument(
        "--full-checkpoint",
        action="store_true",
        help="Upload the full training checkpoint, including optimizer/scheduler/RNG state. By default, only inference files are uploaded.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue uploading remaining checkpoints if one repo fails.",
    )
    return parser.parse_args()


def repo_safe(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9._-]+", "-", value)
    value = re.sub(r"-{2,}", "-", value)
    return value.strip(".-")


def alpha_from_exp_name(name: str) -> tuple[str, str]:
    raw = name.split("_", 1)[0]
    if not raw.startswith("alpha"):
        raise ValueError(f"Cannot parse alpha tag from experiment directory: {name}")
    alpha_encoded = raw.removeprefix("alpha")
    alpha_value = alpha_encoded.replace("p", ".")
    return repo_safe(raw), alpha_value


def matches_any_pattern(path: Path, patterns: list[str]) -> bool:
    return any(path.match(pattern) for pattern in patterns)


def directory_size(path: Path, allow_patterns: list[str] | None = None) -> int:
    total = 0
    for item in path.rglob("*"):
        if item.is_file() and (allow_patterns is None or matches_any_pattern(item.relative_to(path), allow_patterns)):
            total += item.stat().st_size
    return total


def discover_uploads(
    root: Path,
    checkpoint_name: str,
    repo_prefix: str,
    allow_patterns: list[str] | None = None,
) -> list[UploadItem]:
    if not root.is_dir():
        raise FileNotFoundError(f"Root directory does not exist: {root}")

    uploads: list[UploadItem] = []
    for exp_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        alpha_tag, alpha_value = alpha_from_exp_name(exp_dir.name)
        candidates = sorted(exp_dir.glob(f"*/checkpoints/{checkpoint_name}"))
        candidates = [path for path in candidates if path.is_dir()]
        if not candidates:
            print(f"[skip] {exp_dir.name}: missing {checkpoint_name}", file=sys.stderr)
            continue

        checkpoint_dir = candidates[-1]
        if len(candidates) > 1:
            print(
                f"[warn] {exp_dir.name}: found {len(candidates)} {checkpoint_name} dirs; "
                f"using latest run {checkpoint_dir.parents[1].name}",
                file=sys.stderr,
            )

        missing_expected = [
            name
            for name in ("config.json", "model.safetensors", "tokenizer.json", "trainer_state.json")
            if not (checkpoint_dir / name).exists()
        ]
        if missing_expected:
            print(
                f"[warn] {checkpoint_dir}: missing expected files: {', '.join(missing_expected)}",
                file=sys.stderr,
            )

        uploads.append(
            UploadItem(
                exp_dir=exp_dir,
                run_dir=checkpoint_dir.parents[1],
                checkpoint_dir=checkpoint_dir,
                alpha_tag=alpha_tag,
                alpha_value=alpha_value,
                repo_name=repo_safe(f"{repo_prefix}-{alpha_tag}-{checkpoint_name}"),
                size_bytes=directory_size(checkpoint_dir, allow_patterns=allow_patterns),
            )
        )
    return uploads


def format_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"


def make_readme(item: UploadItem, repo_id: str, full_checkpoint: bool) -> str:
    contents = (
        "This repository contains the full training checkpoint directory, including model weights, tokenizer files, "
        "trainer state, optimizer state, scheduler state, RNG state, and training arguments."
        if full_checkpoint
        else "This repository contains the inference-ready model files only: model weights, config, tokenizer files, "
        "and chat template. Training-state artifacts such as optimizer, scheduler, RNG, and trainer state are omitted."
    )
    return f"""---
library_name: transformers
base_model: {STUDENT_MODEL}
tags:
- opd-reward-shaping
- power-diff
- qwen3
- checkpoint
---

# {repo_id}

Final checkpoint from an OPD Reward Shaping run.

## Run Metadata

- Student model: `{STUDENT_MODEL}`
- Teacher model: `{TEACHER_MODEL}`
- Reward mode: `{REWARD_MODE}`
- Power reward alpha: `{item.alpha_value}`
- Terminal stop target: `{TERMINAL_STOP_TARGET}`
- Max completion length: `{MAX_COMPLETION_LENGTH}`
- Checkpoint: `{item.checkpoint_dir.name}`
- Run tag: `{item.run_dir.name}`
- Source checkpoint path: `{item.checkpoint_dir}`

## Contents

{contents}
"""


def resolve_namespace(api: HfApi, namespace: str | None, token: str | None, dry_run: bool) -> str:
    if namespace:
        return namespace
    if dry_run and not token:
        return "<namespace>"
    if not token:
        raise ValueError("Missing Hugging Face token. Set HF_TOKEN or pass --token, or pass --namespace for dry-run.")
    whoami = api.whoami(token=token)
    name = whoami.get("name")
    if not name:
        raise RuntimeError(f"Could not resolve Hugging Face namespace from whoami() response: {whoami}")
    return name


def upload_item(api: HfApi, item: UploadItem, repo_id: str, token: str, full_checkpoint: bool) -> None:
    print(f"[create] {repo_id} public model repo")
    try:
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True, token=token)
    except HfHubHTTPError as exc:
        if getattr(exc.response, "status_code", None) == 403:
            namespace = repo_id.split("/", 1)[0]
            raise RuntimeError(
                f"Hugging Face returned 403 while creating {repo_id}. "
                f"The token cannot create public model repos under namespace '{namespace}'. "
                "Use a token with write permission, or pass --namespace for a user/org that the token can write to."
            ) from exc
        raise

    with tempfile.TemporaryDirectory(prefix="opd_hf_readme_") as tmpdir:
        readme_path = Path(tmpdir) / "README.md"
        readme_path.write_text(make_readme(item, repo_id, full_checkpoint=full_checkpoint), encoding="utf-8")
        print(f"[upload] {repo_id}: README.md")
        api.upload_file(
            repo_id=repo_id,
            repo_type="model",
            token=token,
            path_or_fileobj=readme_path,
            path_in_repo="README.md",
            commit_message=f"Add model card for {item.alpha_tag} {item.checkpoint_dir.name}",
        )

    if full_checkpoint:
        allow_patterns = None
        upload_mode = "full checkpoint"
    else:
        allow_patterns = INFERENCE_ALLOW_PATTERNS
        upload_mode = "inference files"

    print(f"[upload] {repo_id}: {upload_mode} from {item.checkpoint_dir} ({format_size(item.size_bytes)})")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        token=token,
        folder_path=item.checkpoint_dir,
        allow_patterns=allow_patterns,
        delete_patterns=None if full_checkpoint else ["optimizer.pt", "scheduler.pt", "rng_state*.pth", "trainer_state.json", "training_args.bin"],
        commit_message=f"Upload {item.alpha_tag} {item.checkpoint_dir.name}",
    )


def main() -> int:
    args = parse_args()
    allow_patterns = None if args.full_checkpoint else INFERENCE_ALLOW_PATTERNS
    uploads = discover_uploads(args.root, args.checkpoint, args.repo_prefix, allow_patterns=allow_patterns)
    if args.limit is not None:
        if args.limit < 0:
            raise ValueError("--limit must be non-negative")
        uploads = uploads[: args.limit]

    api = HfApi()
    namespace = resolve_namespace(api, args.namespace, args.token, args.dry_run)

    if not uploads:
        print("[done] No checkpoints found.")
        return 0

    print(f"[plan] root: {args.root}")
    print(f"[plan] checkpoint: {args.checkpoint}")
    print(f"[plan] mode: {'full checkpoint' if args.full_checkpoint else 'inference files only'}")
    print(f"[plan] namespace: {namespace}")
    print(f"[plan] uploads: {len(uploads)}")
    for item in uploads:
        repo_id = f"{namespace}/{item.repo_name}"
        print(f"  - {repo_id}")
        print(f"    alpha={item.alpha_value} run={item.run_dir.name} upload_size={format_size(item.size_bytes)}")
        print(f"    path={item.checkpoint_dir}")

    if args.dry_run:
        print("[dry-run] No repos created and no files uploaded.")
        return 0

    if not args.token:
        raise ValueError("Missing Hugging Face token. Set HF_TOKEN or pass --token.")

    failures: list[tuple[str, Exception]] = []
    for item in uploads:
        repo_id = f"{namespace}/{item.repo_name}"
        try:
            upload_item(api, item, repo_id, args.token, full_checkpoint=args.full_checkpoint)
        except Exception as exc:
            failures.append((repo_id, exc))
            print(f"[error] {repo_id}: {exc}", file=sys.stderr)
            if not args.continue_on_error:
                raise

    if failures:
        print("[done] Completed with failures:", file=sys.stderr)
        for repo_id, exc in failures:
            print(f"  - {repo_id}: {exc}", file=sys.stderr)
        return 1

    print("[done] All uploads completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
