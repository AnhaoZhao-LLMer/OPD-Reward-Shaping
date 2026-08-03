#!/usr/bin/env python3
"""Download OPD checkpoints from ModelScope into the local experiment layout."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

from modelscope import snapshot_download
from safetensors import safe_open


DEFAULT_ROOT = Path("/data/anhao/OPD-Reward-Shaping/experiments")
DEFAULT_CACHE_DIR = Path("/data/anhao/.cache/modelscope")
DEFAULT_REPO_IDS = [
    "anhaozhaopolyu/opd-lograw-s0p6b-t4b-l1024-s1500",
    "anhaozhaopolyu/opd-logclip-s0p6b-t4b-l1024-s1500",
    "anhaozhaopolyu/opd-logzscore-s0p6b-t4b-l1024-s1500",
    "anhaozhaopolyu/opd-logtanh-s0p6b-t4b-l1024-s1500",
    "anhaozhaopolyu/opd-powerdiff-a10-s1p7b-t4b-l1024-s1500",
    "anhaozhaopolyu/opd-powerdiff-a0p1-s1p7b-t8b-l1024-s1500",
    "anhaozhaopolyu/opd-fullvocab-kl-s0p6b-t4b-l1024-s1500",
    "anhaozhaopolyu/opd-fullvocab-kl-s0p6b-t8b-l1024-s1500",
    "anhaozhaopolyu/opd-fullvocab-kl-s1p7b-t4b-l1024-s1500",
    "anhaozhaopolyu/opd-fullvocab-kl-s1p7b-t8b-l1024-s1500",
]
TRAINING_STATE_PATTERNS = [
    "optimizer.pt",
    "scheduler.pt",
    "rng_state*.pth",
    "trainer_state.json",
    "training_args.bin",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ModelScope OPD checkpoints into /experiments using the local OPD directory layout."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--repo-id", action="append", dest="repo_ids", help="ModelScope repo id. Repeatable.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned target directories without downloading.")
    parser.add_argument("--force", action="store_true", help="Replace an existing target checkpoint directory.")
    parser.add_argument("--token", default=os.environ.get("MODELSCOPE_API_TOKEN"), help="ModelScope token.")
    parser.add_argument("--continue-on-error", action="store_true", help="Try remaining repos if one download fails.")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum parallel file downloads used by ModelScope snapshot_download.",
    )
    parser.add_argument(
        "--full-checkpoint",
        action="store_true",
        help="Download training-state files too. By default optimizer/scheduler/RNG state is ignored.",
    )
    return parser.parse_args()


def qwen_student(size: str) -> str:
    return f"Qwen3-{size.replace('p', '.').replace('b', 'B')}-Base"


def qwen_teacher(size: str) -> str:
    return f"Qwen3-{size.replace('p', '.').replace('b', 'B')}"


def parse_repo_id(repo_id: str) -> dict[str, str]:
    repo_name = repo_id.rstrip("/").split("/")[-1]
    legacy_powerdiff = re.fullmatch(
        r"opd-powerdiff-qwen3-(?P<student>\d+p?\d*b)-t(?P<teacher>\d+p?\d*b)-"
        r"a(?P<alpha>\d+p?\d*)-l(?P<maxlen>\d+)-s(?P<step>\d+)",
        repo_name,
    )
    if legacy_powerdiff:
        payload = legacy_powerdiff.groupdict()
        payload.update(
            {
                "repo_name": repo_name,
                "kind": "powerdiff",
                "student_model": qwen_student(payload["student"]),
                "teacher_model": qwen_teacher(payload["teacher"]),
                "checkpoint": f"checkpoint-{payload['step']}",
            }
        )
        return payload

    powerdiff = re.fullmatch(
        r"opd-powerdiff-a(?P<alpha>\d+p?\d*)-s(?P<student>\d+p?\d*b)-"
        r"t(?P<teacher>\d+p?\d*b)-l(?P<maxlen>\d+)-s(?P<step>\d+)",
        repo_name,
    )
    if powerdiff:
        payload = powerdiff.groupdict()
        payload.update(
            {
                "repo_name": repo_name,
                "kind": "powerdiff",
                "student_model": qwen_student(payload["student"]),
                "teacher_model": qwen_teacher(payload["teacher"]),
                "checkpoint": f"checkpoint-{payload['step']}",
            }
        )
        return payload

    log_variant = re.fullmatch(
        r"opd-(?P<kind>lograw|logclip|logzscore|logtanh)-s(?P<student>\d+p?\d*b)-"
        r"t(?P<teacher>\d+p?\d*b)-l(?P<maxlen>\d+)-s(?P<step>\d+)",
        repo_name,
    )
    if log_variant:
        payload = log_variant.groupdict()
        payload.update(
            {
                "repo_name": repo_name,
                "student_model": qwen_student(payload["student"]),
                "teacher_model": qwen_teacher(payload["teacher"]),
                "checkpoint": f"checkpoint-{payload['step']}",
            }
        )
        return payload

    fullvocab_kl = re.fullmatch(
        r"opd-fullvocab-kl-s(?P<student>\d+p?\d*b)-t(?P<teacher>\d+p?\d*b)-"
        r"l(?P<maxlen>\d+)-s(?P<step>\d+)",
        repo_name,
    )
    if fullvocab_kl:
        payload = fullvocab_kl.groupdict()
        payload.update(
            {
                "repo_name": repo_name,
                "kind": "fullvocab_kl",
                "student_model": qwen_student(payload["student"]),
                "teacher_model": qwen_teacher(payload["teacher"]),
                "checkpoint": f"checkpoint-{payload['step']}",
            }
        )
        return payload

    raise ValueError(f"Cannot parse repo id: {repo_id}")


def target_dir(root: Path, meta: dict[str, str]) -> Path:
    if meta["kind"] == "powerdiff":
        group = f"power_diff_reward_sampled_power_diff_student{meta['student_model']}_teacher{meta['teacher_model']}"
        param = f"alpha{meta['alpha']}_loss_window_token_mean_reward_none"
    elif meta["kind"] == "lograw":
        group = f"log_ratio_reward_sampled_log_ratio_student{meta['student_model']}_teacher{meta['teacher_model']}"
        param = "loss_window_token_mean_reward_none"
    elif meta["kind"] == "logzscore":
        group = f"log_ratio_reward_sampled_log_ratio_student{meta['student_model']}_teacher{meta['teacher_model']}"
        param = "loss_window_token_mean_reward_zscore"
    elif meta["kind"] == "logclip":
        group = f"log_clip_reward_sampled_log_clip_student{meta['student_model']}_teacher{meta['teacher_model']}"
        param = "clipm5p0_5p0_loss_window_token_mean_reward_none"
    elif meta["kind"] == "logtanh":
        group = f"log_tanh_reward_sampled_log_tanh_student{meta['student_model']}_teacher{meta['teacher_model']}"
        param = "tanhT5p0_loss_window_token_mean_reward_none"
    elif meta["kind"] == "fullvocab_kl":
        group = f"fullvocab_kl_reward_fullvocab_kl_student{meta['student_model']}_teacher{meta['teacher_model']}"
        param = "loss_fullvocab_kl_reward_none"
    else:
        raise ValueError(f"Unsupported checkpoint kind: {meta['kind']}")

    return (
        root
        / group
        / "non_thinking"
        / f"maxlen{meta['maxlen']}"
        / "terminal_mask"
        / param
        / f"modelscope_{meta['repo_name']}"
        / "checkpoints"
        / meta["checkpoint"]
    )


def valid_safetensors(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            return bool(handle.keys())
    except Exception:
        return False


def valid_json(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        json.loads(path.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def valid_weight_files(path: Path) -> bool:
    index_path = path / "model.safetensors.index.json"
    if index_path.exists():
        if not valid_json(index_path):
            return False
        try:
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        except Exception:
            return False
        shard_names = sorted(set(weight_map.values()))
        return bool(shard_names) and all(valid_safetensors(path / shard_name) for shard_name in shard_names)

    safetensors_files = sorted(path.glob("model*.safetensors"))
    if safetensors_files:
        return all(valid_safetensors(item) for item in safetensors_files)

    bin_files = sorted(path.glob("pytorch_model*.bin"))
    return bool(bin_files) and all(item.is_file() and item.stat().st_size > 1024 * 1024 for item in bin_files)


def has_model_weights(path: Path) -> bool:
    return valid_weight_files(path)


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def format_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"


def copy_snapshot(source: Path, destination: Path, force: bool) -> None:
    if destination.exists():
        if not force:
            raise FileExistsError(f"Target already exists: {destination}")
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns(".git", ".cache", "__pycache__"),
        symlinks=True,
    )


def validate_checkpoint(path: Path) -> list[str]:
    missing: list[str] = []
    if not valid_json(path / "config.json"):
        missing.append("valid config.json")
    if not valid_weight_files(path):
        missing.append("valid model*.safetensors or pytorch_model*.bin")
    tokenizer_json = path / "tokenizer.json"
    tokenizer_model = path / "tokenizer.model"
    if not (
        (tokenizer_json.is_file() and tokenizer_json.stat().st_size > 0)
        or (tokenizer_model.is_file() and tokenizer_model.stat().st_size > 0)
    ):
        missing.append("non-empty tokenizer.json or tokenizer.model")
    return missing


def main() -> int:
    args = parse_args()
    repo_ids = args.repo_ids or DEFAULT_REPO_IDS
    if len(repo_ids) != len(set(repo_ids)):
        raise ValueError("Duplicate repo ids were provided.")

    plans: list[tuple[str, dict[str, str], Path]] = []
    for repo_id in repo_ids:
        meta = parse_repo_id(repo_id)
        plans.append((repo_id, meta, target_dir(args.root, meta)))

    print(f"[plan] root={args.root}")
    print(f"[plan] cache_dir={args.cache_dir}")
    print(f"[plan] repos={len(plans)}")
    for repo_id, _meta, target in plans:
        if not target.exists():
            status = "missing"
        else:
            missing = validate_checkpoint(target)
            status = "complete" if not missing else f"incomplete: {', '.join(missing)}"
        print(f"  - {repo_id}")
        print(f"    -> {target} [{status}]")

    if args.dry_run:
        return 0

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    ignore_patterns = None if args.full_checkpoint else TRAINING_STATE_PATTERNS

    failures: list[tuple[str, str]] = []
    for repo_id, _meta, target in plans:
        try:
            target_missing = validate_checkpoint(target) if target.exists() else ["target dir"]
            if not target_missing and not args.force:
                print(f"[skip] {repo_id}: target checkpoint is complete: {target}")
                continue

            print(f"[download] {repo_id}")
            model_dir = Path(
                snapshot_download(
                    repo_id,
                    cache_dir=str(args.cache_dir),
                    ignore_patterns=ignore_patterns,
                    max_workers=args.max_workers,
                    token=args.token,
                )
            )
            if target.exists() and not args.force:
                print(f"[replace-incomplete] {repo_id}: {target}")
                shutil.rmtree(target)
            print(f"[copy] {model_dir} -> {target}")
            copy_snapshot(model_dir, target, force=args.force)

            missing = validate_checkpoint(target)
            copied_size = directory_size(target)
            if missing:
                print(f"[warn] {target}: missing expected files: {', '.join(missing)}")
            print(f"[done] {repo_id}: {format_size(copied_size)}")
        except Exception as exc:
            failures.append((repo_id, f"{type(exc).__name__}: {exc}"))
            print(f"[error] {repo_id}: {type(exc).__name__}: {exc}")
            if not args.continue_on_error:
                raise

    if failures:
        print("[failures]")
        for repo_id, message in failures:
            print(f"  - {repo_id}: {message}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
