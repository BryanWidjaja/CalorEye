import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from pycocotools import mask as mask_utils
from ultralytics.data.converter import merge_multi_segment

from caloreye.contracts import (
    FROZEN_REGISTRY_PATH,
    FROZEN_SPLITS,
    SPLIT_CALIB,
    SPLIT_TEST_WEB,
    SPLIT_TRAIN,
    SPLIT_VAL,
)
from caloreye.data.frozen import load_frozen, read_registry
from caloreye.data.manifest import ACQUISITION_DIR_NAME, WORK_DIR_NAME
from caloreye.data.nonfood import TRAIN_SPLIT_NAME, VAL_SPLIT_NAME, build_nonfood_records
from caloreye.data.sam3_label import INSTANCES_NAME, STORE_DIR_NAME
from caloreye.data.store import StoreImage, iter_store_images, store_hash
from caloreye.paths import get_data_root_dir
from caloreye.runs import start_run

DATASETS_DIR_NAME = "datasets"
STAGE_ONE_DIR_NAME = "stage1"
LABELS_DIR_NAME = "labels"
IMAGES_PART = "/images/"
LABELS_PART = "/labels/"
MIN_PART_AREA_FRACTION = 0.001
MIN_POLYGON_POINTS = 3
COORDINATE_FORMAT = "{:.6f}"
CLASS_INDEX = 0
CLASS_NAME = "food"
SPLIT_NAMES = ("train", "val")
YAML_NAME = "data.yaml"
SPLITS_GLOB = "splits-*.parquet"
NONFOOD_LIST_NAME = "val_nonfood"
STAGE_ONE_V3_DIR_NAME = "stage1-v3"
IMAGES_DIR_NAME = "images"
NONFOOD_FOLDER_NAME = "nonfood"
REPORT_NAME = "export_report.json"
JSON_INDENT = 2
FOOD101_HOST = "ethz.ch"
FOOD101_MAX_PERCENT = 50
NONFOOD_MAX_PERCENT = 10
PERCENT_TOTAL = 100
V3_SPLIT_NAMES = (SPLIT_TRAIN, SPLIT_VAL, SPLIT_CALIB, SPLIT_TEST_WEB)
NONFOOD_CALIB_LIST = "nonfood_calib"
NONFOOD_TEST_LIST = "nonfood_test"
V3_LIST_NAMES = (*V3_SPLIT_NAMES, NONFOOD_CALIB_LIST, NONFOOD_TEST_LIST)
ROW_COLUMNS = ("image_id", "source_id", "host", "split")
NONFOOD_TRAIN_AVAILABLE = "nonfood_train_available"
NONFOOD_TRAIN_USED = "nonfood_train_used"

def find_latest_splits(work_dir: Path) -> Path:
    candidates = sorted(work_dir.glob(SPLITS_GLOB))

    if not candidates:
        raise FileNotFoundError(f"expected a splits file in {work_dir}, found none")

    return candidates[-1]

def load_split_lookup(data_root: Path) -> dict[str, str]:
    frame = pl.read_parquet(find_latest_splits(data_root / WORK_DIR_NAME))
    lookup = {}

    image_ids = frame["image_id"].to_list()
    split_names = frame["split"].to_list()

    for image_id, split_name in zip(image_ids, split_names, strict=True):
        lookup[image_id] = split_name

    return lookup

def load_instances(data_root: Path) -> dict:
    instances_path = data_root / STORE_DIR_NAME / INSTANCES_NAME

    return json.loads(instances_path.read_text(encoding="utf-8"))

def decode_annotation_mask(annotation: dict) -> np.ndarray:
    segmentation = annotation["segmentation"]
    encoded = {"size": segmentation["size"], "counts": segmentation["counts"].encode("ascii")}

    return mask_utils.decode(encoded).astype(bool)

def extract_parts(mask: np.ndarray) -> list[np.ndarray]:
    height, width = mask.shape
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    parts = []

    for contour in contours:
        area_fraction = cv2.contourArea(contour) / (height * width)

        if area_fraction < MIN_PART_AREA_FRACTION or len(contour) < MIN_POLYGON_POINTS:
            continue

        parts.append(contour.reshape(-1, 2).astype(np.float64))

    return parts

def mask_to_label_line(mask: np.ndarray) -> str | None:
    parts = extract_parts(mask)

    if not parts:
        return None

    height, width = mask.shape

    if len(parts) == 1:
        points = parts[0]
    else:
        points = np.concatenate(merge_multi_segment(parts), axis=0)

    normalized = points / np.array([width, height])
    values = [COORDINATE_FORMAT.format(value) for value in normalized.reshape(-1)]

    return f"{CLASS_INDEX} " + " ".join(values)

def label_path_for(image_path: str) -> str:
    rooted = f"/{image_path}"
    position = rooted.rfind(IMAGES_PART)
    replaced = rooted[:position] + LABELS_PART + rooted[position + len(IMAGES_PART):]

    return Path(replaced).with_suffix(".txt").as_posix().lstrip("/")

def write_label_file(label_path: Path, lines: list[str]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def group_annotations(payload: dict) -> dict[str, list[dict]]:
    grouped = {}

    for annotation in payload["annotations"]:
        grouped.setdefault(annotation["image_id"], []).append(annotation)

    return grouped

def export_stage_one(data_root: Path) -> list[str]:
    payload = load_instances(data_root)
    grouped = group_annotations(payload)
    splits = load_split_lookup(data_root)
    acquisition_dir = data_root / ACQUISITION_DIR_NAME
    dataset_dir = data_root / DATASETS_DIR_NAME / STAGE_ONE_DIR_NAME
    dataset_dir.mkdir(parents=True, exist_ok=True)
    image_lists = {name: [] for name in SPLIT_NAMES}
    counts = Counter()

    for record in payload["images"]:
        split_name = splits.get(record["image_id"])

        if record["no_food_found"] or split_name is None:
            counts["skipped_images"] += 1
            continue

        lines = []

        for annotation in grouped.get(record["image_id"], []):
            line = mask_to_label_line(decode_annotation_mask(annotation))

            if line is None:
                counts["dropped_instances"] += 1
                continue

            lines.append(line)

        if not lines:
            counts["skipped_images"] += 1
            continue

        write_label_file(acquisition_dir / label_path_for(record["path"]), lines)
        image_lists[split_name].append((acquisition_dir / record["path"]).as_posix())
        counts[f"{split_name}_images"] += 1
        counts[f"{split_name}_instances"] += len(lines)

    add_nonfood_negatives(data_root, image_lists, counts)

    return write_dataset_files(dataset_dir, image_lists, counts)

def add_nonfood_negatives(data_root: Path, image_lists: dict, counts: Counter) -> None:
    targets = {TRAIN_SPLIT_NAME: "train", VAL_SPLIT_NAME: NONFOOD_LIST_NAME}

    for record in build_nonfood_records(data_root):
        list_name = targets[record["split"]]
        image_path = record["absolute_path"].as_posix()
        label_path = Path(label_path_for(image_path))

        if not label_path.is_file():
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("", encoding="utf-8")

        image_lists.setdefault(list_name, []).append(image_path)
        counts[f"{list_name}_negative_images"] += 1

def write_dataset_files(dataset_dir: Path, image_lists: dict, counts: Counter) -> list[str]:
    for split_name, image_paths in image_lists.items():
        list_path = dataset_dir / f"{split_name}.txt"
        list_path.write_text("\n".join(sorted(image_paths)) + "\n", encoding="utf-8")

    yaml_text = "\n".join(
        [
            f"path: {dataset_dir.as_posix()}",
            "train: train.txt",
            "val: val.txt",
            "nc: 1",
            "names:",
            f"  {CLASS_INDEX}: {CLASS_NAME}"
        ]
    )
    yaml_path = dataset_dir / YAML_NAME
    yaml_path.write_text(yaml_text + "\n", encoding="utf-8")

    lines = []

    for key, value in sorted(counts.items()):
        lines.append(f"{key} {value}")

    return lines + [f"wrote {yaml_path}"]

@dataclass
class ExportTally:
    output_dir: Path
    acquisition_dir: Path
    image_lists: dict = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)
    per_source: dict = field(default_factory=dict)
    food101_dropped_by_source: Counter = field(default_factory=Counter)

def hash_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def capped_count(base_count: int, max_percent: int) -> int:
    return base_count * max_percent // (PERCENT_TOTAL - max_percent)

def link_image(source_path: Path, target_path: Path, counts: Counter) -> None:
    if target_path.exists():
        return

    target_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        os.link(source_path, target_path)
    except OSError:
        shutil.copy2(source_path, target_path)
        counts["copy_fallbacks"] += 1

def label_path_for_image(output_dir: Path, image_path: Path) -> Path:
    relative_path = image_path.relative_to(output_dir / IMAGES_DIR_NAME)

    return (output_dir / LABELS_DIR_NAME / relative_path).with_suffix(".txt")

def build_label_lines(instances: list[dict], counts: Counter) -> list[str]:
    lines = []

    for annotation in instances:
        line = mask_to_label_line(decode_annotation_mask(annotation))

        if line is None:
            counts["dropped_instances"] += 1
            continue

        lines.append(line)

    return lines

def read_universe(data_root: Path, registry_path: Path) -> list[dict]:
    frame = load_frozen(data_root, FROZEN_SPLITS, registry_path)
    selected = frame.filter(
        pl.col("split").is_in(list(V3_SPLIT_NAMES)),
        ~pl.col("is_cross_dish"),
        pl.col("is_labelled")
    )

    return selected.select(ROW_COLUMNS).to_dicts()

def pick_food101_drops(source_rows: list[dict]) -> list[str]:
    food_rows = []
    web_count = 0

    for row in source_rows:
        if row["host"] == FOOD101_HOST:
            food_rows.append(row)
            continue

        web_count += 1

    limit = capped_count(web_count, FOOD101_MAX_PERCENT)
    ordered = sorted(food_rows, key=lambda row: hash_key(row["image_id"]))
    dropped_ids = []

    for row in ordered[limit:]:
        dropped_ids.append(row["image_id"])

    return dropped_ids

def apply_food101_cap(rows: list[dict], tally: ExportTally) -> list[dict]:
    train_by_source = {}

    for row in rows:
        if row["split"] == SPLIT_TRAIN:
            train_by_source.setdefault(row["source_id"], []).append(row)

    dropped_ids = set()

    for source_id in sorted(train_by_source):
        for image_id in pick_food101_drops(train_by_source[source_id]):
            dropped_ids.add(image_id)
            tally.food101_dropped_by_source[source_id] += 1

    kept_rows = []

    for row in rows:
        if row["image_id"] not in dropped_ids:
            kept_rows.append(row)

    return kept_rows

def record_image(
        tally: ExportTally,
        *,
        split_name: str,
        source_id: str,
        image_path: Path,
        instance_count: int
    ) -> None:
    tally.image_lists.setdefault(split_name, []).append(image_path.as_posix())
    tally.counts[f"{split_name}_images"] += 1
    tally.counts[f"{split_name}_instances"] += instance_count
    source_counts = tally.per_source.setdefault(split_name, {})
    entry = source_counts.setdefault(source_id, {"images": 0, "instances": 0})
    entry["images"] += 1
    entry["instances"] += instance_count

def export_food_image(image: StoreImage, row: dict, tally: ExportTally) -> None:
    tally.counts["seen_in_store"] += 1

    if image.record["no_food_found"]:
        tally.counts["no_food_found"] += 1
        return

    lines = build_label_lines(image.instances, tally.counts)

    if not lines:
        tally.counts["no_valid_label"] += 1
        return

    source_path = tally.acquisition_dir / image.record["path"]

    if not source_path.is_file():
        tally.counts["missing_image_file"] += 1
        return

    image_path = tally.output_dir / IMAGES_DIR_NAME / row["source_id"] / source_path.name
    link_image(source_path, image_path, tally.counts)
    write_label_file(label_path_for_image(tally.output_dir, image_path), lines)
    record_image(
        tally,
        split_name=row["split"],
        source_id=row["source_id"],
        image_path=image_path,
        instance_count=len(lines)
    )

    if image.is_relabelled:
        tally.counts["relabelled_images"] += 1

def export_food_images(data_root: Path, rows: list[dict], tally: ExportTally) -> None:
    rows_by_id = {}

    for row in rows:
        rows_by_id[row["image_id"]] = row

    for image in iter_store_images(data_root / STORE_DIR_NAME, set(rows_by_id)):
        export_food_image(image, rows_by_id[image.record["image_id"]], tally)

def place_nonfood(record: dict, tally: ExportTally) -> Path:
    source_path = record["absolute_path"]
    image_path = tally.output_dir / IMAGES_DIR_NAME / NONFOOD_FOLDER_NAME / source_path.name
    link_image(source_path, image_path, tally.counts)
    label_path = label_path_for_image(tally.output_dir, image_path)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("", encoding="utf-8")

    return image_path

def choose_nonfood_val_list(image_id: str) -> str:
    if int(hash_key(image_id), 16) % 2 == 0:
        return NONFOOD_CALIB_LIST

    return NONFOOD_TEST_LIST

def export_nonfood(data_root: Path, tally: ExportTally) -> None:
    train_records = []
    val_records = []

    for record in build_nonfood_records(data_root):
        if record["split"] == TRAIN_SPLIT_NAME:
            train_records.append(record)

        if record["split"] == VAL_SPLIT_NAME:
            val_records.append(record)

    food_train_count = len(tally.image_lists.get(SPLIT_TRAIN, []))
    limit = capped_count(food_train_count, NONFOOD_MAX_PERCENT)
    ordered = sorted(train_records, key=lambda record: hash_key(record["image_id"]))
    tally.counts[NONFOOD_TRAIN_AVAILABLE] = len(train_records)

    for record in ordered[:limit]:
        image_path = place_nonfood(record, tally)
        tally.image_lists.setdefault(SPLIT_TRAIN, []).append(image_path.as_posix())
        tally.counts[NONFOOD_TRAIN_USED] += 1

    for record in val_records:
        list_name = choose_nonfood_val_list(record["image_id"])
        image_path = place_nonfood(record, tally)
        tally.image_lists.setdefault(list_name, []).append(image_path.as_posix())
        tally.counts[list_name] += 1

def build_report(tally: ExportTally, planned_count: int) -> dict:
    counts = tally.counts
    splits = {}

    for split_name in V3_SPLIT_NAMES:
        splits[split_name] = {
            "images": counts[f"{split_name}_images"],
            "instances": counts[f"{split_name}_instances"]
        }

    return {
        "splits": splits,
        "per_source": tally.per_source,
        "food101_dropped": sum(tally.food101_dropped_by_source.values()),
        "food101_dropped_by_source": dict(tally.food101_dropped_by_source),
        "nonfood": {
            "train_available": counts[NONFOOD_TRAIN_AVAILABLE],
            "train_used": counts[NONFOOD_TRAIN_USED],
            "calib": counts[NONFOOD_CALIB_LIST],
            "test": counts[NONFOOD_TEST_LIST]
        },
        "skipped": {
            "missing_from_store": planned_count - counts["seen_in_store"],
            "no_food_found": counts["no_food_found"],
            "no_valid_label": counts["no_valid_label"],
            "missing_image_file": counts["missing_image_file"],
            "dropped_instances": counts["dropped_instances"]
        },
        "copy_fallbacks": counts["copy_fallbacks"],
        "relabelled_images": counts["relabelled_images"]
    }

def write_list_file(list_path: Path, image_paths: list[str]) -> None:
    text = "\n".join(sorted(image_paths))

    if text:
        text += "\n"

    list_path.write_text(text, encoding="utf-8")

def write_v3_files(output_dir: Path, tally: ExportTally, report: dict) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    for list_name in V3_LIST_NAMES:
        write_list_file(output_dir / f"{list_name}.txt", tally.image_lists.get(list_name, []))

    report_text = json.dumps(report, indent=JSON_INDENT, sort_keys=True)
    (output_dir / REPORT_NAME).write_text(report_text + "\n", encoding="utf-8")
    yaml_lines = [
        f"path: {output_dir.as_posix()}",
        "train: train.txt",
        "val: val.txt",
        "nc: 1",
        "names:",
        f"  {CLASS_INDEX}: {CLASS_NAME}"
    ]
    yaml_path = output_dir / YAML_NAME
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    return yaml_path

def summarize_report(report: dict, yaml_path: Path) -> list[str]:
    lines = []

    for split_name, split_counts in report["splits"].items():
        images = split_counts["images"]
        lines.append(f"{split_name} images {images} instances {split_counts['instances']}")

    lines.append(f"food101 dropped {report['food101_dropped']}")
    lines.append(f"nonfood {json.dumps(report['nonfood'], sort_keys=True)}")
    lines.append(f"skipped {json.dumps(report['skipped'], sort_keys=True)}")
    lines.append(f"copy fallbacks {report['copy_fallbacks']}")
    lines.append(f"relabelled images {report['relabelled_images']}")

    return lines + [f"wrote {yaml_path}"]

def export_stage_one_v3(
        data_root: Path,
        output_dir: Path,
        registry_path: Path = FROZEN_REGISTRY_PATH
    ) -> list[str]:
    resolved_dir = output_dir.resolve()
    yaml_path = resolved_dir / YAML_NAME

    if yaml_path.exists():
        raise FileExistsError(f"expected no {YAML_NAME} in {resolved_dir}, found an existing one")

    tally = ExportTally(resolved_dir, data_root / ACQUISITION_DIR_NAME)
    rows = apply_food101_cap(read_universe(data_root, registry_path), tally)
    export_food_images(data_root, rows, tally)
    export_nonfood(data_root, tally)
    report = build_report(tally, len(rows))
    report["store_sha256"] = store_hash(data_root / STORE_DIR_NAME)
    report["splits_v2_sha256"] = read_registry(registry_path)[FROZEN_SPLITS]["sha256"]
    written_path = write_v3_files(resolved_dir, tally, report)

    return summarize_report(report, written_path)

def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(prog="caloreye data export-s1")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    parser.add_argument("--v3", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    arguments = parser.parse_args(argv)
    config = {"data_root": str(arguments.data_root)}

    if not arguments.v3:
        start_run("export-s1", config)

        return export_stage_one(arguments.data_root)

    output_dir = arguments.output_dir
    default_dir = arguments.data_root / DATASETS_DIR_NAME / STAGE_ONE_V3_DIR_NAME

    if output_dir is None:
        output_dir = default_dir

    start_run("export-s1-v3", {**config, "output_dir": str(output_dir)})

    return export_stage_one_v3(arguments.data_root, output_dir)
