import hashlib
import json
import logging
import random
import re
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch

from caloreye.artifacts import publish_file, sha256_file
from caloreye.contracts import RUN_SCHEMA_VERSION
from caloreye.paths import REPO_ROOT_DIR, get_data_root_dir, get_runs_dir

RUN_NAME_PATTERN = r"[^a-zA-Z0-9_-]+"
RUN_ID_TIME_FORMAT = "%Y%m%dT%H%M%SZ"
RUN_ID_SUFFIX_LENGTH = 8
RUN_RECORD_FILENAME = "run.json"
MANIFEST_RELATIVE_PATH = Path("work") / "manifest.parquet"
UV_LOCK_RELATIVE_PATH = Path("ml") / "uv.lock"
GIT_STATUS_COMMAND = ("git", "status", "--porcelain")
GIT_REVISION_COMMAND = ("git", "rev-parse", "HEAD")
GIT_DIFF_COMMAND = ("git", "diff", "HEAD")
GIT_UNTRACKED_COMMAND = ("git", "ls-files", "-z", "--others", "--exclude-standard", "ml")
UV_VERSION_COMMAND = ("uv", "--version")
CUDA_SEED_WARNING = "Seed %d set; CUDA kernels are not fully deterministic"
DATA_HASH_KEYS = (
    "store_sha256",
    "instance_labels_sha256",
    "splits_sha256",
    "frozen_sets_sha256",
    "class_map_sha256"
)
NUL_SEPARATOR = b"\0"
DIFF_FIELD_SEPARATOR = "\0"
JSON_INDENT = 2

@dataclass(frozen=True)
class RunDir:
    run_dir: Path

@dataclass(frozen=True)
class RunOptions:
    command: str | None = None
    inputs: dict | None = None
    parents: list | None = None
    data_hashes: dict | None = None
    allow_dirty: bool = False

def hash_file(file_path: Path) -> str | None:
    if not file_path.is_file():
        return None

    return sha256_file(file_path)

def run_command(*arguments: str) -> str | None:
    try:
        completed = subprocess.run(
            arguments,
            cwd=REPO_ROOT_DIR,
            capture_output=True,
            text=True,
            check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return completed.stdout.strip()

def run_command_bytes(*arguments: str) -> bytes | None:
    try:
        completed = subprocess.run(
            arguments,
            cwd=REPO_ROOT_DIR,
            capture_output=True,
            check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return completed.stdout

def compute_worktree_diff_sha256() -> str | None:
    diff_bytes = run_command_bytes(*GIT_DIFF_COMMAND)
    untracked_bytes = run_command_bytes(*GIT_UNTRACKED_COMMAND)

    if diff_bytes is None or untracked_bytes is None:
        return None

    digest = hashlib.sha256()
    digest.update(diff_bytes)
    untracked_names = []

    for raw_name in untracked_bytes.split(NUL_SEPARATOR):
        if raw_name:
            untracked_names.append(raw_name.decode("utf-8", errors="replace"))

    for relative_name in sorted(untracked_names):
        file_hash = hash_file(REPO_ROOT_DIR / relative_name)
        entry = f"{relative_name}{DIFF_FIELD_SEPARATOR}{file_hash}\n"
        digest.update(entry.encode("utf-8"))

    return digest.hexdigest()

def read_package_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    logging.warning(CUDA_SEED_WARNING, seed)

def create_run_id(run_name: str) -> str:
    safe_name = re.sub(RUN_NAME_PATTERN, "-", run_name).strip("-")

    if not safe_name:
        raise ValueError("Run name must contain a letter or digit")

    started_at = datetime.now(UTC).strftime(RUN_ID_TIME_FORMAT)
    unique_suffix = uuid.uuid4().hex[:RUN_ID_SUFFIX_LENGTH]

    return f"{started_at}-{safe_name}-{unique_suffix}"

def read_git_dirty_status() -> bool | None:
    status = run_command(*GIT_STATUS_COMMAND)

    if status is None:
        return None

    return bool(status)

def collect_run_versions() -> dict[str, str | None]:
    return {
        "torch": torch.__version__,
        "ultralytics": read_package_version("ultralytics"),
        "executorch": read_package_version("executorch"),
        "timm": read_package_version("timm")
    }

def resolve_hashes(entries: dict | None) -> dict[str, str | None]:
    resolved = {}

    if entries is None:
        return resolved

    for name, entry in entries.items():
        if isinstance(entry, Path):
            resolved[name] = hash_file(entry)
            continue

        resolved[name] = entry

    return resolved

def resolve_data_hashes(data_hashes: dict | None) -> dict[str, str | None]:
    supplied = {}

    if data_hashes is not None:
        supplied = dict(data_hashes)

    unknown_keys = sorted(set(supplied) - set(DATA_HASH_KEYS))

    if unknown_keys:
        raise ValueError(f"expected data hash keys from {DATA_HASH_KEYS}, found {unknown_keys}")

    resolved = {}

    for key in DATA_HASH_KEYS:
        resolved[key] = supplied.get(key)

    return resolved

def build_run_record(run_id: str, run_name: str, config: dict, options: RunOptions) -> dict:
    git_dirty = read_git_dirty_status()
    resolved_hashes = resolve_data_hashes(options.data_hashes)
    recorded_command = options.command

    if recorded_command is None:
        recorded_command = " ".join(sys.argv)

    record = {
        "schema_version": RUN_SCHEMA_VERSION,
        "run_id": run_id,
        "name": run_name,
        "command": recorded_command,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "seed": config.get("seed"),
        "git_sha": run_command(*GIT_REVISION_COMMAND),
        "git_dirty": git_dirty,
        "worktree_diff_sha256": compute_worktree_diff_sha256(),
        "allow_dirty": options.allow_dirty,
        "gate_eligible": git_dirty is False,
        "uv_version": run_command(*UV_VERSION_COMMAND),
        "versions": collect_run_versions(),
        "manifest_sha256": hash_file(get_data_root_dir() / MANIFEST_RELATIVE_PATH),
        "uv_lock_sha256": hash_file(REPO_ROOT_DIR / UV_LOCK_RELATIVE_PATH),
        "data_hashes": resolved_hashes,
        "inputs": resolve_hashes(options.inputs),
        "outputs": {},
        "parent_runs": list(options.parents or [])
    }
    record.update(resolved_hashes)

    return record

def start_run(name: str, config: dict, **options) -> RunDir:
    run_options = RunOptions(**options)
    run_id = create_run_id(name)
    run_dir = get_runs_dir(create=True) / run_id
    run_dir.mkdir()

    record = build_run_record(run_id, name, config, run_options)
    record_json = json.dumps(record, indent=JSON_INDENT) + "\n"
    record_path = run_dir / RUN_RECORD_FILENAME
    record_path.write_text(record_json, encoding="utf-8")

    return RunDir(run_dir)

def resolve_run_dir(run_dir: Path | RunDir) -> Path:
    if isinstance(run_dir, RunDir):
        return run_dir.run_dir

    return run_dir

def finish_run(run_dir: Path | RunDir, outputs: dict[str, Path]) -> dict:
    record_path = resolve_run_dir(run_dir) / RUN_RECORD_FILENAME
    record = json.loads(record_path.read_text(encoding="utf-8"))
    recorded_outputs = dict(record.get("outputs", {}))

    for name, output_path in outputs.items():
        recorded_outputs[name] = sha256_file(output_path)

    record["outputs"] = recorded_outputs
    record_path.write_text(json.dumps(record, indent=JSON_INDENT) + "\n", encoding="utf-8")

    return record

publishweights = publish_file
