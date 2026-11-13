import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from caloreye.data.dedupe import cluster_by_hash
from caloreye.data.manifest import read_image_facts

NONFOOD_DIR_NAME = "acquisition_nonfood"
NONFOOD_CANDIDATES_NAME = "candidates.jsonl"
NONFOOD_REVIEW_NAME = "review.csv"
NONFOOD_IMAGES_PART = "images/NF"
ACQUISITION_RELATIVE_ROOT = "../acquisition_nonfood"
IMPORTED_ROUTE = "coco"
IMPORTED_SOURCE_ID = "NFC"
SCRAPED_SOURCE_ID = "NFW"
KEEP_DECISION = "keep"
MIN_SIDE_PIXELS = 256
VAL_SPLIT_NAME = "val_real"
TRAIN_SPLIT_NAME = "train"
VAL_PERCENT = 15
SPLIT_SEED = 0
HASH_SPACE = 100
IMAGE_ID_PREFIX = "nf-"

def load_review_decisions(nonfood_dir: Path) -> dict[str, str]:
    review_path = nonfood_dir / NONFOOD_REVIEW_NAME
    decisions = {}

    if not review_path.is_file():
        return decisions

    with review_path.open(encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            decisions[record["image_id"]] = record["decision"]

    return decisions

def read_candidates(nonfood_dir: Path) -> list[dict]:
    candidates_path = nonfood_dir / NONFOOD_CANDIDATES_NAME
    records = []

    with candidates_path.open(encoding="utf-8") as handle:
        for line in handle:
            records.append(json.loads(line))

    return records

def select_usable(nonfood_dir: Path) -> list[dict]:
    decisions = load_review_decisions(nonfood_dir)
    usable = []

    for record in sorted(read_candidates(nonfood_dir), key=lambda item: item["candidate_id"]):
        file_name = f"{record['candidate_id']}{Path(record['local_path']).suffix}"
        image_path = nonfood_dir / NONFOOD_IMAGES_PART / file_name
        is_imported = record["discovery_route"] == IMPORTED_ROUTE
        is_reviewed_keep = decisions.get(record["candidate_id"]) == KEEP_DECISION
        is_large = min(record["width"], record["height"]) >= MIN_SIDE_PIXELS

        if not image_path.is_file() or not is_large:
            continue

        if not is_imported and not is_reviewed_keep:
            continue

        usable.append(
            {
                "candidate_id": record["candidate_id"],
                "image_path": image_path,
                "file_name": file_name,
                "is_imported": is_imported
            }
        )

    return usable

def assign_split(group_key: int) -> str:
    digest = hashlib.sha256(f"{SPLIT_SEED}:{group_key}".encode("ascii")).hexdigest()

    if int(digest, 16) % HASH_SPACE < VAL_PERCENT:
        return VAL_SPLIT_NAME

    return TRAIN_SPLIT_NAME

def build_nonfood_records(data_root: Path) -> list[dict]:
    nonfood_dir = data_root / NONFOOD_DIR_NAME

    if not (nonfood_dir / NONFOOD_CANDIDATES_NAME).is_file():
        return []

    usable = select_usable(nonfood_dir)
    image_ids = [f"{IMAGE_ID_PREFIX}{item['candidate_id']}" for item in usable]
    hashes = np.array(
        [read_image_facts(item["image_path"]).phash for item in usable],
        dtype=np.uint64
    )
    clusters = cluster_by_hash(image_ids, hashes).cluster_ids
    cluster_keys = {}

    for image_id, cluster_id in zip(image_ids, clusters.tolist(), strict=True):
        cluster_keys.setdefault(cluster_id, image_id)

    records = []

    for image_id, item, cluster_id in zip(image_ids, usable, clusters.tolist(), strict=True):
        source_id = SCRAPED_SOURCE_ID

        if item["is_imported"]:
            source_id = IMPORTED_SOURCE_ID

        group_key = int(hashlib.sha256(cluster_keys[cluster_id].encode("ascii")).hexdigest(), 16)
        relative_path = f"{ACQUISITION_RELATIVE_ROOT}/{NONFOOD_IMAGES_PART}/{item['file_name']}"
        records.append(
            {
                "image_id": image_id,
                "path": relative_path,
                "absolute_path": item["image_path"],
                "source_id": source_id,
                "split": assign_split(group_key)
            }
        )

    return records
