import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from caloreye.runs import hash_file

SHARD_DIR_NAME = "sam3_shards"
OVERLAY_DIR_NAME = "sam3_shards_cap16_relabel"
SHARD_PATTERN = "shard-*.json"
IMAGE_ID_KEY = "image_id"
RELABELLED_KEY = "is_relabelled"

@dataclass
class StoreImage:
    record: dict
    instances: list[dict]
    negatives: list[dict]
    is_relabelled: bool

def list_shard_paths(shard_dir: Path) -> list[Path]:
    if not shard_dir.is_dir():
        return []

    return sorted(shard_dir.glob(SHARD_PATTERN))

def read_shard(shard_path: Path) -> dict:
    return json.loads(shard_path.read_text(encoding="utf-8"))

def group_by_image(items: list[dict]) -> dict[str, list[dict]]:
    grouped = {}

    for item in items:
        grouped.setdefault(item[IMAGE_ID_KEY], []).append(item)

    return grouped

def read_overlay_ids(overlay_dir: Path) -> set[str]:
    overlay_ids = set()

    for shard_path in list_shard_paths(overlay_dir):
        shard = read_shard(shard_path)

        for record in shard["images"]:
            overlay_ids.add(record[IMAGE_ID_KEY])

    return overlay_ids

def iter_shard_images(
        shard_path: Path,
        is_relabelled: bool,
        skip_ids: set[str],
        image_ids: set[str] | None
    ) -> Iterator[StoreImage]:
    shard = read_shard(shard_path)
    instances = group_by_image(shard["instances"])
    negatives = group_by_image(shard["negatives"])

    for record in shard["images"]:
        image_id = record[IMAGE_ID_KEY]

        if image_id in skip_ids:
            continue

        if image_ids is not None and image_id not in image_ids:
            continue

        yield StoreImage(
            record,
            instances.get(image_id, []),
            negatives.get(image_id, []),
            is_relabelled
        )

def iter_store_images(store_dir: Path, image_ids: set[str] | None = None) -> Iterator[StoreImage]:
    overlay_dir = store_dir / OVERLAY_DIR_NAME
    overlay_ids = read_overlay_ids(overlay_dir)

    for shard_path in list_shard_paths(store_dir / SHARD_DIR_NAME):
        yield from iter_shard_images(shard_path, False, overlay_ids, image_ids)

    for shard_path in list_shard_paths(overlay_dir):
        yield from iter_shard_images(shard_path, True, set(), image_ids)

def load_image_records(store_dir: Path) -> list[dict]:
    records = []

    for image in iter_store_images(store_dir):
        records.append({**image.record, RELABELLED_KEY: image.is_relabelled})

    return records

def store_hash(store_dir: Path) -> str:
    shard_paths = list_shard_paths(store_dir / SHARD_DIR_NAME)
    shard_paths.extend(list_shard_paths(store_dir / OVERLAY_DIR_NAME))
    pairs = []

    for shard_path in shard_paths:
        relative_path = shard_path.relative_to(store_dir).as_posix()
        pairs.append((relative_path, hash_file(shard_path)))

    digest = hashlib.sha256()

    for relative_path, file_hash in sorted(pairs):
        digest.update(f"{relative_path}:{file_hash}\n".encode())

    return digest.hexdigest()
