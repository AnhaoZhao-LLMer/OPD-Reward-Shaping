#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

BASE = Path("/data1/anhaozhao/opd_quant_teacher/base_models")
MODELS = {
    "student": BASE / "Llama-3.2-1B",
    "teacher": BASE / "Llama-3.2-3B-Instruct",
}
REQUIRED = ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(role: str, path: Path) -> dict:
    if not path.is_dir():
        raise FileNotFoundError(f"Missing {role} directory: {path}")
    missing = [name for name in REQUIRED if not (path / name).is_file()]
    if missing:
        raise RuntimeError(f"{role}: missing required files: {missing}")
    shards = sorted(path.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"{role}: no safetensors files")
    unfinished = [p for p in path.rglob("*") if "._____temp" in p.parts or p.name.endswith(".incomplete")]
    if unfinished:
        raise RuntimeError(f"{role}: unfinished files remain: {unfinished[:10]}")

    index_path = path / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        referenced = sorted(set(index.get("weight_map", {}).values()))
        missing_shards = [name for name in referenced if not (path / name).is_file()]
        if missing_shards:
            raise RuntimeError(f"{role}: index references missing shards: {missing_shards}")

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if config.model_type != "llama":
        raise RuntimeError(f"{role}: expected model_type=llama, got {config.model_type}")
    if len(tokenizer) != 128256:
        raise RuntimeError(f"{role}: expected tokenizer size 128256, got {len(tokenizer)}")
    if role == "student" and "instruct" in path.name.lower():
        raise RuntimeError("Student path unexpectedly identifies an Instruct model")
    if role == "teacher" and "instruct" not in path.name.lower():
        raise RuntimeError("Teacher path does not identify an Instruct model")

    return {
        "path": str(path),
        "model_type": config.model_type,
        "architectures": getattr(config, "architectures", None),
        "hidden_size": getattr(config, "hidden_size", None),
        "num_hidden_layers": getattr(config, "num_hidden_layers", None),
        "tokenizer_size": len(tokenizer),
        "tokenizer_sha256": sha256(path / "tokenizer.json"),
        "safetensors": [{"name": p.name, "bytes": p.stat().st_size} for p in shards],
    }


def main() -> None:
    report = {role: validate(role, path) for role, path in MODELS.items()}
    student_hash = report["student"]["tokenizer_sha256"]
    teacher_hash = report["teacher"]["tokenizer_sha256"]
    if student_hash != teacher_hash:
        raise RuntimeError(f"Tokenizer SHA256 mismatch: student={student_hash}, teacher={teacher_hash}")
    report["shared_tokenizer"] = True
    output = Path("/data/anhao/OPD-Reward-Shaping/rebuttal/logs/model_download/validation_report.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
