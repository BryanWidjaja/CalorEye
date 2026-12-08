import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from caloreye.contracts import FROZEN_REGISTRY_PATH, FROZEN_SET_NAMES, frozen_dir
from caloreye.paths import get_data_root_dir
from caloreye.runs import hash_file

PARQUET_SUFFIX = ".parquet"
TEXT_SUFFIX = ".txt"
SUPPORTED_SUFFIXES = (PARQUET_SUFFIX, TEXT_SUFFIX)
JSON_INDENT = 2

def read_registry(registry_path: Path) -> dict:
    if not registry_path.is_file():
        return {}

    return json.loads(registry_path.read_text(encoding="utf-8"))

def write_registry(registry_path: Path, registry: dict) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(registry, indent=JSON_INDENT, sort_keys=True) + "\n"
    registry_path.write_text(text, encoding="utf-8")

def read_text_lines(text_path: Path) -> list[str]:
    lines = []

    for line in text_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()

        if stripped:
            lines.append(stripped)

    return lines

def count_rows(file_path: Path) -> int:
    if file_path.suffix == PARQUET_SUFFIX:
        return pl.scan_parquet(file_path).select(pl.len()).collect().item()

    return len(read_text_lines(file_path))

def check_freeze_request(name: str, source_path: Path) -> str:
    if name not in FROZEN_SET_NAMES:
        raise ValueError(f"expected a name in {FROZEN_SET_NAMES}, found {name}")

    if source_path.suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"expected a suffix in {SUPPORTED_SUFFIXES}, found {source_path.suffix}")

    source_hash = hash_file(source_path)

    if source_hash is None:
        raise FileNotFoundError(f"expected a source file at {source_path}, found none")

    return source_hash

def freeze_file(
        data_root: Path,
        name: str,
        source_path: Path,
        registry_path: Path = FROZEN_REGISTRY_PATH
    ) -> dict:
    source_hash = check_freeze_request(name, source_path)
    registry = read_registry(registry_path)
    existing = registry.get(name)

    if existing is not None and existing["sha256"] == source_hash:
        return existing

    if existing is not None:
        raise ValueError(
            f"expected {name} to stay frozen at sha256 {existing['sha256']}, found {source_hash}"
        )

    resolved_root = data_root.resolve()
    target_path = frozen_dir(resolved_root) / f"{name}{source_path.suffix}"
    target_hash = hash_file(target_path)

    if target_hash is not None and target_hash != source_hash:
        raise FileExistsError(
            f"expected no frozen file or sha256 {source_hash} at {target_path}, found {target_hash}"
        )

    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_hash is None:
        shutil.copyfile(source_path, target_path)

    entry = {
        "path": target_path.relative_to(resolved_root).as_posix(),
        "rows": count_rows(target_path),
        "sha256": source_hash,
        "created_utc": datetime.now(UTC).isoformat()
    }
    registry[name] = entry
    write_registry(registry_path, registry)

    return entry

def frozen_path(
        data_root: Path,
        name: str,
        registry_path: Path = FROZEN_REGISTRY_PATH
    ) -> Path:
    registry = read_registry(registry_path)

    if name not in registry:
        raise KeyError(f"expected {name} in {registry_path}, found {sorted(registry)}")

    return data_root.resolve() / registry[name]["path"]

def load_frozen(
        data_root: Path,
        name: str,
        registry_path: Path = FROZEN_REGISTRY_PATH
    ) -> pl.DataFrame | list[str]:
    target_path = frozen_path(data_root, name, registry_path)

    if target_path.suffix == PARQUET_SUFFIX:
        return pl.read_parquet(target_path)

    return read_text_lines(target_path)

def verify_frozen(data_root: Path, registry_path: Path = FROZEN_REGISTRY_PATH) -> list[str]:
    registry = read_registry(registry_path)
    problems = []

    for name in sorted(registry):
        target_path = data_root.resolve() / registry[name]["path"]
        target_hash = hash_file(target_path)

        if target_hash is None:
            problems.append(f"{name}: missing file {target_path}")
            continue

        if target_hash != registry[name]["sha256"]:
            problems.append(
                f"{name}: sha256 expected {registry[name]['sha256']}, found {target_hash}"
            )

    return problems

def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(prog="caloreye data freeze")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    parser.add_argument("--registry", type=Path, default=FROZEN_REGISTRY_PATH)
    parser.add_argument("--name", choices=FROZEN_SET_NAMES)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--verify", action="store_true")
    arguments = parser.parse_args(argv)

    if arguments.verify:
        problems = verify_frozen(arguments.data_root, arguments.registry)

        if problems:
            raise ValueError(f"expected every frozen set to match its registry, found {problems}")

        verified = len(read_registry(arguments.registry))

        return [f"verified {verified} frozen sets"]

    if arguments.name is None or arguments.source is None:
        parser.error("expected --verify, or both --name and --source")

    entry = freeze_file(arguments.data_root, arguments.name, arguments.source, arguments.registry)

    rows = entry["rows"]

    return [f"froze {arguments.name}: {rows} rows, sha256 {entry['sha256']}, at {entry['path']}"]
