import argparse
import heapq
import json
import random
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import polars as pl

from caloreye.contracts import (
    CLASS_NOT_FOOD,
    CLASS_UNUSABLE,
    FROZEN_REGISTRY_PATH,
    FROZEN_SPLITS,
    ORIGIN_GT_BOX,
    ORIGIN_NOT_FOOD,
    ORIGIN_PRED_BOX,
    ORIGIN_PRED_UNMATCHED,
    ORIGIN_REAL_NONFOOD,
    ORIGIN_WHOLE,
    PRED_MATCH_IOU,
    PRED_UNMATCHED_MAX_OVERLAP,
    SPLIT_CALIB,
    SPLIT_TEST_WEB,
    SPLIT_TRAIN,
    SPLIT_VAL,
    UNSEEN_HOLDOUT_PATH,
    LabelSpace,
)
from caloreye.data.export_s1 import (
    DATASETS_DIR_NAME,
    NONFOOD_CALIB_LIST,
    capped_count,
    choose_nonfood_val_list,
    decode_annotation_mask,
    hash_key,
)
from caloreye.data.export_s2 import (
    MAX_NEGATIVE_FOOD_OVERLAP,
    PATCH_SEED,
    build_negative_rows,
    build_patch_rows,
    normalize_bbox,
)
from caloreye.data.frozen import load_frozen, read_registry
from caloreye.data.manifest import ACQUISITION_DIR_NAME
from caloreye.data.nonfood import TRAIN_SPLIT_NAME, build_nonfood_records
from caloreye.data.sam3_label import STORE_DIR_NAME
from caloreye.data.store import StoreImage, iter_store_images, store_hash
from caloreye.evalx.match import mask_iou_matrix
from caloreye.labelspace import UNSEEN_CLASS_ID, build_wide_label_space, class_id_for_source
from caloreye.paths import get_data_root_dir
from caloreye.runs import hash_file, start_run
from caloreye.stage1.predict import load_stage_one_runner, low_threshold_settings, predict_images
from caloreye.taxonomy import CLASS_MAP_PATH, read_class_map

CROPS_V2_DIR_NAME = "stage2-v3"
CROPS_NAME = "crops.parquet"
REPORT_NAME = "crops_report.json"
PREDICTIONS_DIR_NAME = "s1_predictions"
PART_NAME_FORMAT = "part-{index:05d}.parquet"
PART_PATTERN = "part-*.parquet"
PART_PREFIX = "part-"
INSTANCE_LABELS_NAME = "instance_labels.parquet"
JSON_INDENT = 2
DEFAULT_TRAIN_FRACTION = 0.4
FRACTION_BUCKETS = 10000
FRACTION_HEX_DIGITS = 8
DEFAULT_SCORE_THRESHOLD = 0.25
DEFAULT_DEVICE = "cuda"
PREDICTION_BATCH_SIZE = 4
PREDICTION_CHUNK_IMAGES = 200
MATCH_MAX_SIDE = 256
MIN_LABEL_CONF = 0.5
FOOD101_HOST = "ethz.ch"
LEGACY_MAX_PERCENT = 25
PATCH_POOL_SIZE = 8000
FLUSH_ROWS = 20000
GROUP_ID_HEX_DIGITS = 15
HEX_BASE = 16
NO_CLASS_INDEX = -1
FULL_BOX = (0.0, 0.0, 1.0, 1.0)
ROW_SOURCE_RULE = "rule"
SPLIT_UNSEEN = "unseen"
ORIGIN_PRED_AMBIGUOUS = "pred_ambiguous"
ORIGIN_PRED_SKIPPED = "pred_skipped"
ORIGIN_PRED_EMPTY = "pred_empty"
ORIGIN_PRED_MISSING = "pred_missing_file"
MARKER_ORIGINS = (
    ORIGIN_PRED_AMBIGUOUS,
    ORIGIN_PRED_SKIPPED,
    ORIGIN_PRED_EMPTY,
    ORIGIN_PRED_MISSING
)
MARKER_DROP_NAMES = {
    ORIGIN_PRED_AMBIGUOUS: "prediction_ambiguous",
    ORIGIN_PRED_SKIPPED: "prediction_calib_unmatched_skipped",
    ORIGIN_PRED_EMPTY: "prediction_empty_images",
    ORIGIN_PRED_MISSING: "prediction_missing_file"
}
CROP_SPLITS = (SPLIT_TRAIN, SPLIT_VAL, SPLIT_CALIB, SPLIT_TEST_WEB)
EVAL_SPLITS = (SPLIT_VAL, SPLIT_CALIB, SPLIT_TEST_WEB)
PREDICTION_SPLITS = (SPLIT_TRAIN, SPLIT_CALIB)
GT_WHOLE_ORIGINS = (ORIGIN_GT_BOX, ORIGIN_WHOLE)
UNIVERSE_COLUMNS = ("image_id", "path", "source_id", "host", "group_id", "split")
LABEL_COLUMNS = ("annotation_id", "class_id", "label_source", "label_conf", "cl_flag")
SCHEMA = {
    "row_id": pl.String,
    "image_id": pl.String,
    "annotation_id": pl.String,
    "path": pl.String,
    "source_id": pl.String,
    "class_id": pl.String,
    "s2_index": pl.Int32,
    "x0": pl.Float32,
    "y0": pl.Float32,
    "x1": pl.Float32,
    "y1": pl.Float32,
    "origin": pl.String,
    "split": pl.String,
    "label_source": pl.String,
    "label_conf": pl.Float32,
    "s1_score": pl.Float32,
    "group_id": pl.Int64,
    "host": pl.String,
    "is_food101": pl.Boolean,
    "source_class": pl.String,
    "sample_weight": pl.Float32,
    "matched_iou": pl.Float32,
    "unseen_role": pl.String,
    "label_mode": pl.String,
    "cl_flag": pl.Boolean
}

@dataclass(frozen=True)
class CropsConfig:
    data_root: Path
    output_dir: Path
    label_space: LabelSpace
    unseen_roles: dict
    registry_path: Path
    instance_labels_path: Path
    train_fraction: float = DEFAULT_TRAIN_FRACTION
    score_threshold: float = DEFAULT_SCORE_THRESHOLD

@dataclass
class BuildContext:
    label_space: LabelSpace
    labels: dict
    class_indices: dict
    unseen_roles: dict
    drops: Counter = field(default_factory=Counter)

@dataclass
class LegacyPool:
    heap: list = field(default_factory=list)
    negatives: list = field(default_factory=list)
    records: dict = field(default_factory=dict)

class RowSink:
    def __init__(self) -> None:
        self.frames = []
        self.buffer = []

    def add(self, row: dict) -> None:
        self.buffer.append(row)

        if len(self.buffer) >= FLUSH_ROWS:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return

        self.frames.append(pl.DataFrame(self.buffer, schema=SCHEMA))
        self.buffer = []

    def frame(self) -> pl.DataFrame:
        self.flush()

        if not self.frames:
            return pl.DataFrame(schema=SCHEMA)

        return pl.concat(self.frames)

def read_unseen_roles(holdout_path: Path = UNSEEN_HOLDOUT_PATH) -> dict[str, str]:
    holdout = pl.read_csv(holdout_path, infer_schema=False)
    source_ids = holdout.get_column("source_id").to_list()
    role_names = holdout.get_column("role").to_list()
    roles = {}

    for source_id, role_name in zip(source_ids, role_names, strict=True):
        roles[source_id] = role_name

    return roles

def load_label_space(holdout_path: Path = UNSEEN_HOLDOUT_PATH) -> LabelSpace:
    class_rows = read_class_map(CLASS_MAP_PATH)
    class_map_sha256 = hash_file(CLASS_MAP_PATH)
    heldout = tuple(read_unseen_roles(holdout_path))

    return build_wide_label_space(class_rows, {}, class_map_sha256, heldout)

def read_instance_labels(labels_path: Path) -> dict[str, dict]:
    frame = pl.read_parquet(labels_path, columns=list(LABEL_COLUMNS))
    labels = {}

    for record in frame.iter_rows(named=True):
        labels[record["annotation_id"]] = record

    return labels

def make_context(config: CropsConfig) -> BuildContext:
    class_indices = {}

    for label_class in config.label_space.classes:
        class_indices[label_class.class_id] = label_class.s2_index

    labels = read_instance_labels(config.instance_labels_path)

    return BuildContext(config.label_space, labels, class_indices, config.unseen_roles)

def read_universe(config: CropsConfig) -> dict[str, dict]:
    frame = load_frozen(config.data_root, FROZEN_SPLITS, config.registry_path)
    selected = frame.filter(
        pl.col("split").is_in(list(CROP_SPLITS)),
        ~pl.col("is_cross_dish"),
        pl.col("is_labelled")
    )
    universe = {}

    for row in selected.select(list(UNIVERSE_COLUMNS)).iter_rows(named=True):
        universe[row["image_id"]] = row

    return universe

def blank_row(label_mode: str) -> dict:
    return {
        "row_id": "",
        "image_id": "",
        "annotation_id": None,
        "path": "",
        "source_id": "",
        "class_id": "",
        "s2_index": NO_CLASS_INDEX,
        "x0": FULL_BOX[0],
        "y0": FULL_BOX[1],
        "x1": FULL_BOX[2],
        "y1": FULL_BOX[3],
        "origin": "",
        "split": "",
        "label_source": ROW_SOURCE_RULE,
        "label_conf": 1.0,
        "s1_score": None,
        "group_id": 0,
        "host": "",
        "is_food101": False,
        "source_class": None,
        "sample_weight": 1.0,
        "matched_iou": None,
        "unseen_role": None,
        "label_mode": label_mode,
        "cl_flag": False
    }

def make_base_row(context: BuildContext, image_row: dict) -> dict:
    base = blank_row(context.label_space.mode)
    source_id = image_row["source_id"]
    host = image_row["host"] or ""
    base.update(
        {
            "image_id": image_row["image_id"],
            "path": image_row["path"],
            "source_id": source_id,
            "split": image_row["split"],
            "group_id": image_row["group_id"],
            "host": host,
            "is_food101": host == FOOD101_HOST,
            "source_class": class_id_for_source(context.label_space, source_id)
        }
    )

    if source_id in context.unseen_roles:
        base["split"] = SPLIT_UNSEEN
        base["unseen_role"] = context.unseen_roles[source_id]

    return base

def training_weight(split_name: str, label_conf: float, cl_flag: bool) -> float:
    if split_name != SPLIT_TRAIN:
        return 1.0

    if label_conf < MIN_LABEL_CONF or cl_flag:
        return 0.0

    return 1.0

def make_instance_row(base: dict, instance: dict, origin: str, box: tuple) -> dict:
    weight = training_weight(base["split"], instance["label_conf"], instance["cl_flag"])
    row = dict(base)
    row.update(
        {
            "row_id": f"{base['image_id']}:{origin}:{instance['annotation_id']}",
            "annotation_id": instance["annotation_id"],
            "class_id": instance["class_id"],
            "s2_index": instance["s2_index"],
            "x0": box[0],
            "y0": box[1],
            "x1": box[2],
            "y1": box[3],
            "origin": origin,
            "label_source": instance["label_source"],
            "label_conf": instance["label_conf"],
            "cl_flag": instance["cl_flag"],
            "sample_weight": weight
        }
    )

    return row

def make_rule_row(
        base: dict,
        origin: str,
        box: tuple,
        tag: str,
        not_food_index: int
    ) -> dict:
    row = dict(base)
    row.update(
        {
            "row_id": f"{base['image_id']}:{origin}:{tag}",
            "class_id": CLASS_NOT_FOOD,
            "s2_index": not_food_index,
            "x0": box[0],
            "y0": box[1],
            "x1": box[2],
            "y1": box[3],
            "origin": origin
        }
    )

    return row

def make_marker_row(base: dict, origin: str, tag: str) -> dict:
    row = dict(base)
    row.update(
        {
            "row_id": f"{base['image_id']}:{origin}:{tag}",
            "origin": origin,
            "sample_weight": 0.0
        }
    )

    return row

def resolve_class_id(context: BuildContext, image_row: dict, class_id: str) -> str:
    if image_row["source_id"] not in context.unseen_roles:
        return class_id

    if class_id in context.class_indices and class_id != CLASS_NOT_FOOD:
        return class_id

    return UNSEEN_CLASS_ID

def make_instance(
        context: BuildContext,
        image_row: dict,
        annotation: dict,
        label: dict,
        record: dict
    ) -> dict:
    class_id = resolve_class_id(context, image_row, label["class_id"])

    return {
        "annotation_id": annotation["id"],
        "class_id": class_id,
        "s2_index": context.class_indices.get(class_id, NO_CLASS_INDEX),
        "label_source": label["label_source"],
        "label_conf": float(label["label_conf"]),
        "cl_flag": bool(label["cl_flag"]),
        "box": normalize_bbox(annotation["bbox"], record),
        "segmentation": annotation["segmentation"]
    }

def resolve_instances(
        context: BuildContext,
        image_row: dict,
        store_image: StoreImage,
        drops: Counter
    ) -> tuple[list[dict], list[dict]]:
    instances = []
    blockers = []

    for annotation in store_image.instances:
        label = context.labels.get(annotation["id"])

        if label is None:
            drops["missing_instance_label"] += 1
            blockers.append(annotation["segmentation"])
            continue

        if label["class_id"] == CLASS_UNUSABLE:
            drops["unusable_instance"] += 1
            blockers.append(annotation["segmentation"])
            continue

        if label["class_id"] == CLASS_NOT_FOOD:
            drops["not_food_instance"] += 1
            continue

        instances.append(make_instance(context, image_row, annotation, label, store_image.record))

    return instances, blockers

def build_image_rows(
        context: BuildContext,
        image_row: dict,
        store_image: StoreImage
    ) -> list[dict]:
    if store_image.record["no_food_found"] or not store_image.instances:
        context.drops["no_food_instances"] += 1

        return []

    instances, blockers = resolve_instances(context, image_row, store_image, context.drops)
    base = make_base_row(context, image_row)
    rows = []

    for instance in instances:
        rows.append(make_instance_row(base, instance, ORIGIN_GT_BOX, instance["box"]))

    is_single = len(instances) == 1 and not blockers

    if is_single and image_row["source_id"] not in context.unseen_roles:
        rows.append(make_instance_row(base, instances[0], ORIGIN_WHOLE, FULL_BOX))

    return rows

def hash_number(text: str) -> int:
    return int(hash_key(text), HEX_BASE)

def reduce_record(image_row: dict, record: dict) -> dict:
    return {
        "image_id": record["image_id"],
        "path": image_row["path"],
        "source_id": image_row["source_id"],
        "width": record["width"],
        "height": record["height"],
        "no_food_found": False
    }

def add_negative_candidates(pool: LegacyPool, reduced_record: dict, store_image: StoreImage) -> None:
    image_id = reduced_record["image_id"]

    for annotation in store_image.negatives:
        if annotation["food_overlap"] > MAX_NEGATIVE_FOOD_OVERLAP:
            continue

        pool.negatives.append(
            {
                "image_id": image_id,
                "bbox": annotation["bbox"],
                "food_overlap": annotation["food_overlap"]
            }
        )
        pool.records[image_id] = reduced_record

def add_patch_candidate(pool: LegacyPool, reduced_record: dict, store_image: StoreImage) -> None:
    image_id = reduced_record["image_id"]
    reduced_annotations = []

    for annotation in store_image.instances:
        reduced_annotations.append(
            {
                "image_id": image_id,
                "bbox": annotation["bbox"],
                "area": annotation["area"],
                "segmentation": annotation["segmentation"]
            }
        )

    entry = (-hash_number(image_id), image_id, reduced_record, reduced_annotations)
    heapq.heappush(pool.heap, entry)

    if len(pool.heap) > PATCH_POOL_SIZE:
        heapq.heappop(pool.heap)

def add_legacy_candidates(pool: LegacyPool, image_row: dict, store_image: StoreImage) -> None:
    reduced_record = reduce_record(image_row, store_image.record)
    add_negative_candidates(pool, reduced_record, store_image)

    if store_image.record["no_food_found"] or not store_image.instances:
        return

    add_patch_candidate(pool, reduced_record, store_image)

def collect_rows(
        context: BuildContext,
        universe: dict[str, dict],
        store_dir: Path
    ) -> tuple[pl.DataFrame, LegacyPool]:
    sink = RowSink()
    pool = LegacyPool()
    seen_count = 0

    for store_image in iter_store_images(store_dir, set(universe)):
        image_row = universe[store_image.record["image_id"]]
        seen_count += 1

        for row in build_image_rows(context, image_row, store_image):
            sink.add(row)

        is_unseen = image_row["source_id"] in context.unseen_roles

        if image_row["split"] == SPLIT_TRAIN and not is_unseen:
            add_legacy_candidates(pool, image_row, store_image)

    context.drops["missing_from_store"] = len(universe) - seen_count

    return sink.frame(), pool

def pick_food101_drops(images: list[tuple[str, int]], limit: int) -> list[str]:
    ordered = sorted(images, key=lambda item: hash_key(item[0]))
    kept_rows = 0
    dropped_ids = []

    for image_id, row_count in ordered:
        if kept_rows + row_count <= limit:
            kept_rows += row_count
            continue

        dropped_ids.append(image_id)

    return dropped_ids

def find_food101_train_drops(frame: pl.DataFrame) -> set[str]:
    counted = frame.filter(
        pl.col("split") == SPLIT_TRAIN,
        pl.col("origin").is_in(list(GT_WHOLE_ORIGINS))
    )
    web_counts = {}
    web_frame = counted.filter(~pl.col("is_food101")).group_by("source_class").len()

    for record in web_frame.iter_rows(named=True):
        web_counts[record["source_class"]] = record["len"]

    ethz_by_class = {}
    ethz_frame = counted.filter(pl.col("is_food101")).group_by(["source_class", "image_id"]).len()

    for record in ethz_frame.iter_rows(named=True):
        ethz_by_class.setdefault(record["source_class"], []).append(
            (record["image_id"], record["len"])
        )

    dropped_ids = set()

    for class_id, images in ethz_by_class.items():
        dropped_ids.update(pick_food101_drops(images, web_counts.get(class_id, 0)))

    return dropped_ids

def apply_food101_cap(frame: pl.DataFrame, drops: Counter) -> pl.DataFrame:
    train_ids = find_food101_train_drops(frame)
    eval_frame = frame.filter(pl.col("is_food101"), pl.col("split").is_in(list(EVAL_SPLITS)))
    eval_ids = set(eval_frame.get_column("image_id").to_list())
    train_rows = frame.filter(pl.col("image_id").is_in(list(train_ids)))
    drops["food101_train_cap"] = train_rows.height
    drops["food101_eval"] = eval_frame.height
    dropped_ids = list(train_ids | eval_ids)

    return frame.filter(~pl.col("image_id").is_in(dropped_ids))

def is_in_train_fraction(image_id: str, train_fraction: float) -> bool:
    bucket = int(hash_key(image_id)[:FRACTION_HEX_DIGITS], HEX_BASE) % FRACTION_BUCKETS

    return bucket < round(train_fraction * FRACTION_BUCKETS)

def select_prediction_ids(frame: pl.DataFrame, train_fraction: float) -> list[str]:
    candidates = frame.filter(
        pl.col("origin") == ORIGIN_GT_BOX,
        pl.col("split").is_in(list(PREDICTION_SPLITS))
    ).select(["image_id", "split", "sample_weight"])
    chosen = set()

    for record in candidates.iter_rows(named=True):
        image_id = record["image_id"]

        if record["split"] == SPLIT_CALIB:
            chosen.add(image_id)
            continue

        if record["sample_weight"] > 0 and is_in_train_fraction(image_id, train_fraction):
            chosen.add(image_id)

    return sorted(chosen)

def build_prediction_items(
        context: BuildContext,
        universe: dict[str, dict],
        store_dir: Path,
        image_ids: list[str]
    ) -> Iterator[dict]:
    discarded = Counter()

    for store_image in iter_store_images(store_dir, set(image_ids)):
        image_row = universe[store_image.record["image_id"]]
        instances, blockers = resolve_instances(context, image_row, store_image, discarded)

        if not instances:
            continue

        yield {
            "base": make_base_row(context, image_row),
            "width": store_image.record["width"],
            "height": store_image.record["height"],
            "not_food_index": context.label_space.not_food_index,
            "instances": instances,
            "blockers": blockers
        }

def match_size(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, MATCH_MAX_SIDE / max(width, height))

    return max(1, round(width * scale)), max(1, round(height * scale))

def resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    resized = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)

    return resized.astype(bool)

def stack_masks(masks: list[np.ndarray], size: tuple[int, int]) -> np.ndarray:
    if not masks:
        return np.zeros((0, size[1], size[0]), dtype=bool)

    return np.stack(masks)

def decode_segmentations(segmentations: list[dict], size: tuple[int, int]) -> np.ndarray:
    masks = []

    for segmentation in segmentations:
        mask = decode_annotation_mask({"segmentation": segmentation})
        masks.append(resize_mask(mask, size))

    return stack_masks(masks, size)

def normalise_detection_box(detection) -> tuple[float, float, float, float]:
    height, width = detection.mask.shape[:2]
    left, top, right, bottom = detection.box_xyxy
    scaled = (left / width, top / height, right / width, bottom / height)

    return tuple(min(max(float(value), 0.0), 1.0) for value in scaled)

def classify_prediction(overlap: float, best_iou: float) -> str:
    if best_iou >= PRED_MATCH_IOU:
        return ORIGIN_PRED_BOX

    if overlap < PRED_UNMATCHED_MAX_OVERLAP:
        return ORIGIN_PRED_UNMATCHED

    return ORIGIN_PRED_AMBIGUOUS

def make_prediction_row(item: dict, detection, detection_index: int, scores: tuple) -> dict:
    base = item["base"]
    tag = str(detection_index)
    origin, best_position, best_iou = scores
    box = normalise_detection_box(detection)

    if origin == ORIGIN_PRED_BOX:
        row = make_instance_row(base, item["instances"][best_position], origin, box)
        row["row_id"] = f"{base['image_id']}:{origin}:{tag}"
        row["s1_score"] = float(detection.score)
        row["matched_iou"] = best_iou

        return row

    if origin == ORIGIN_PRED_UNMATCHED and base["split"] == SPLIT_TRAIN:
        row = make_rule_row(base, origin, box, tag, item["not_food_index"])
        row["s1_score"] = float(detection.score)

        return row

    if origin == ORIGIN_PRED_UNMATCHED:
        return make_marker_row(base, ORIGIN_PRED_SKIPPED, tag)

    return make_marker_row(base, ORIGIN_PRED_AMBIGUOUS, tag)

def make_prediction_rows(item: dict, detections: list) -> list[dict]:
    base = item["base"]

    if not detections:
        return [make_marker_row(base, ORIGIN_PRED_EMPTY, "0")]

    size = match_size(item["width"], item["height"])
    truth = decode_segmentations([entry["segmentation"] for entry in item["instances"]], size)
    blocked = decode_segmentations(item["blockers"], size)
    union = truth.any(axis=0) | blocked.any(axis=0)
    prediction_masks = stack_masks([resize_mask(entry.mask, size) for entry in detections], size)
    ious = mask_iou_matrix(prediction_masks, truth)
    rows = []

    for index, detection in enumerate(detections):
        prediction = prediction_masks[index]
        overlap = int((prediction & union).sum()) / max(int(prediction.sum()), 1)
        best_position = int(np.argmax(ious[index]))
        best_iou = float(ious[index][best_position])
        origin = classify_prediction(overlap, best_iou)
        scores = (origin, best_position, best_iou)
        rows.append(make_prediction_row(item, detection, index, scores))

    return rows

def predict_rows(
        data_root: Path,
        runner,
        image_rows: list[dict],
        *,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD
    ) -> list[dict]:
    items_by_path = {}
    rows = []

    for item in image_rows:
        image_path = data_root / ACQUISITION_DIR_NAME / item["base"]["path"]

        if image_path.is_file():
            items_by_path[image_path] = item
            continue

        rows.append(make_marker_row(item["base"], ORIGIN_PRED_MISSING, "0"))

    settings = low_threshold_settings(score_threshold)

    for image_path, detections in predict_images(
        runner,
        list(items_by_path),
        settings,
        PREDICTION_BATCH_SIZE
    ):
        rows.extend(make_prediction_rows(items_by_path[image_path], detections))

    return rows

def list_part_paths(predictions_dir: Path) -> list[Path]:
    if not predictions_dir.is_dir():
        return []

    return sorted(predictions_dir.glob(PART_PATTERN))

def read_done_ids(predictions_dir: Path) -> set[str]:
    done_ids = set()

    for part_path in list_part_paths(predictions_dir):
        frame = pl.read_parquet(part_path, columns=["image_id"])
        done_ids.update(frame.get_column("image_id").to_list())

    return done_ids

def next_part_index(predictions_dir: Path) -> int:
    part_paths = list_part_paths(predictions_dir)

    if not part_paths:
        return 0

    return int(part_paths[-1].stem.removeprefix(PART_PREFIX)) + 1

def write_part(predictions_dir: Path, part_index: int, rows: list[dict]) -> None:
    predictions_dir.mkdir(parents=True, exist_ok=True)
    part_path = predictions_dir / PART_NAME_FORMAT.format(index=part_index)
    temporary_path = part_path.with_suffix(".tmp")
    pl.DataFrame(rows, schema=SCHEMA).write_parquet(temporary_path)
    temporary_path.replace(part_path)

def run_predictions(
        config: CropsConfig,
        runner,
        items: Iterator[dict],
        predictions_dir: Path
    ) -> int:
    part_index = next_part_index(predictions_dir)
    image_count = 0

    for chunk in batched(items, PREDICTION_CHUNK_IMAGES):
        rows = predict_rows(
            config.data_root,
            runner,
            list(chunk),
            score_threshold=config.score_threshold
        )
        write_part(predictions_dir, part_index, rows)
        part_index += 1
        image_count += len(chunk)

    return image_count

def read_prediction_rows(predictions_dir: Path, image_ids: list[str]) -> pl.DataFrame:
    part_paths = list_part_paths(predictions_dir)

    if not part_paths or not image_ids:
        return pl.DataFrame(schema=SCHEMA)

    frames = []

    for part_path in part_paths:
        frames.append(pl.read_parquet(part_path))

    return pl.concat(frames).filter(pl.col("image_id").is_in(image_ids))

def collect_prediction_rows(
        config: CropsConfig,
        context: BuildContext,
        universe: dict[str, dict],
        runner,
        image_ids: list[str]
    ) -> pl.DataFrame:
    predictions_dir = config.output_dir / PREDICTIONS_DIR_NAME
    done_ids = read_done_ids(predictions_dir)
    pending_ids = []

    for image_id in image_ids:
        if image_id not in done_ids:
            pending_ids.append(image_id)

    if pending_ids:
        store_dir = config.data_root / STORE_DIR_NAME
        items = build_prediction_items(context, universe, store_dir, pending_ids)
        run_predictions(config, runner, items, predictions_dir)

    return read_prediction_rows(predictions_dir, image_ids)

def split_prediction_rows(
        frame: pl.DataFrame,
        drops: Counter
    ) -> tuple[pl.DataFrame, dict[str, int]]:
    markers = frame.filter(pl.col("origin").is_in(list(MARKER_ORIGINS)))
    marker_counts = markers.group_by("origin").len()

    for record in marker_counts.iter_rows(named=True):
        drops[MARKER_DROP_NAMES[record["origin"]]] = record["len"]

    predicted = {}

    for split_name in PREDICTION_SPLITS:
        split_frame = frame.filter(pl.col("split") == split_name)
        predicted[split_name] = split_frame.get_column("image_id").n_unique()

    kept = frame.filter(~pl.col("origin").is_in(list(MARKER_ORIGINS)))

    return kept, predicted

def nonfood_split_name(record: dict) -> str:
    if record["split"] == TRAIN_SPLIT_NAME:
        return SPLIT_TRAIN

    if choose_nonfood_val_list(record["image_id"]) == NONFOOD_CALIB_LIST:
        return SPLIT_CALIB

    return SPLIT_TEST_WEB

def make_nonfood_base(context: BuildContext, record: dict) -> dict:
    base = blank_row(context.label_space.mode)
    group_key = hash_key(record["image_id"])[:GROUP_ID_HEX_DIGITS]
    base.update(
        {
            "image_id": record["image_id"],
            "path": record["path"],
            "source_id": record["source_id"],
            "split": nonfood_split_name(record),
            "group_id": int(group_key, HEX_BASE)
        }
    )

    return base

def make_nonfood_frame(context: BuildContext, data_root: Path) -> pl.DataFrame:
    sink = RowSink()
    not_food_index = context.label_space.not_food_index

    for record in build_nonfood_records(data_root):
        base = make_nonfood_base(context, record)
        sink.add(make_rule_row(base, ORIGIN_REAL_NONFOOD, FULL_BOX, "0", not_food_index))

    return sink.frame()

def make_legacy_frame(
        context: BuildContext,
        universe: dict[str, dict],
        legacy_rows: list[dict]
    ) -> pl.DataFrame:
    sink = RowSink()
    not_food_index = context.label_space.not_food_index

    for position, legacy_row in enumerate(legacy_rows):
        base = make_base_row(context, universe[legacy_row["image_id"]])
        box = (legacy_row["x0"], legacy_row["y0"], legacy_row["x1"], legacy_row["y1"])
        sink.add(make_rule_row(base, ORIGIN_NOT_FOOD, box, str(position), not_food_index))

    return sink.frame()

def build_legacy_rows(pool: LegacyPool, surviving_ids: set[str], limit: int) -> list[dict]:
    splits = {}

    for image_id in surviving_ids:
        splits[image_id] = SPLIT_TRAIN

    images = []
    grouped = {}

    for _, image_id, record, annotations in pool.heap:
        if image_id in splits:
            images.append(record)
            grouped[image_id] = annotations

    rng = random.Random(PATCH_SEED)
    negative_rows = build_negative_rows(pool.negatives, pool.records, splits, limit, rng)
    patch_limit = limit - len(negative_rows)
    patch_rows = build_patch_rows({"images": images}, grouped, splits, patch_limit, rng)

    return negative_rows + patch_rows

def count_not_food_train_rows(frame: pl.DataFrame) -> int:
    train_frame = frame.filter(pl.col("split") == SPLIT_TRAIN)
    origins = [ORIGIN_PRED_UNMATCHED, ORIGIN_REAL_NONFOOD]

    return train_frame.filter(pl.col("origin").is_in(origins)).height

def mean_matched_iou(frame: pl.DataFrame, split_name: str) -> float | None:
    values = frame.filter(
        pl.col("origin") == ORIGIN_PRED_BOX,
        pl.col("split") == split_name
    ).get_column("matched_iou").drop_nulls()

    if values.len() == 0:
        return None

    return float(values.mean())

def count_rows_by_split(frame: pl.DataFrame) -> dict:
    counts = {}

    for record in frame.group_by(["split", "origin"]).len().iter_rows(named=True):
        counts.setdefault(record["split"], {})[record["origin"]] = record["len"]

    return counts

def count_train_classes(frame: pl.DataFrame) -> dict[str, int]:
    train_frame = frame.filter(pl.col("split") == SPLIT_TRAIN)
    counts = {}

    for record in train_frame.group_by("class_id").len().iter_rows(named=True):
        counts[record["class_id"]] = record["len"]

    return counts

def build_report(
        frame: pl.DataFrame,
        config: CropsConfig,
        extras: dict
    ) -> dict:
    train_mean = mean_matched_iou(frame, SPLIT_TRAIN)
    calib_mean = mean_matched_iou(frame, SPLIT_CALIB)
    gap = None

    if train_mean is not None and calib_mean is not None:
        gap = train_mean - calib_mean

    zero_weight = frame.filter(pl.col("split") == SPLIT_TRAIN, pl.col("sample_weight") <= 0)
    report = {
        "rows": count_rows_by_split(frame),
        "total_rows": frame.height,
        "train_rows_per_class": count_train_classes(frame),
        "train_zero_weight_rows": zero_weight.height,
        "matched_iou_mean_train": train_mean,
        "matched_iou_mean_calib": calib_mean,
        "matched_iou_gap": gap,
        "label_mode": config.label_space.mode,
        "train_fraction": config.train_fraction
    }
    report.update(extras)

    return report

def summarize_report(report: dict, crops_path: Path) -> list[str]:
    lines = []

    for split_name in sorted(report["rows"]):
        for origin, count in sorted(report["rows"][split_name].items()):
            lines.append(f"{split_name} {origin} {count}")

    lines.append(f"drops {json.dumps(report['drops'], sort_keys=True)}")
    lines.append(f"predicted images {json.dumps(report['predicted_images'], sort_keys=True)}")
    lines.append(f"matched iou gap {report['matched_iou_gap']}")

    return lines + [f"wrote {crops_path}"]

def check_output_is_free(output_dir: Path) -> None:
    crops_path = output_dir / CROPS_NAME

    if crops_path.exists():
        raise FileExistsError(f"expected no {CROPS_NAME} in {output_dir}, found an existing one")

def build_frames(
        config: CropsConfig,
        runner,
        context: BuildContext,
        universe: dict[str, dict]
    ) -> tuple[pl.DataFrame, dict]:
    store_dir = config.data_root / STORE_DIR_NAME
    frame, pool = collect_rows(context, universe, store_dir)
    frame = apply_food101_cap(frame, context.drops)
    image_ids = select_prediction_ids(frame, config.train_fraction)
    prediction_frame = collect_prediction_rows(config, context, universe, runner, image_ids)
    kept_predictions, predicted = split_prediction_rows(prediction_frame, context.drops)
    nonfood_frame = make_nonfood_frame(context, config.data_root)
    base_frame = pl.concat([frame, kept_predictions, nonfood_frame])
    limit = capped_count(count_not_food_train_rows(base_frame), LEGACY_MAX_PERCENT)
    train_ids = set(frame.filter(pl.col("split") == SPLIT_TRAIN).get_column("image_id").to_list())
    legacy_rows = build_legacy_rows(pool, train_ids, limit)
    legacy_frame = make_legacy_frame(context, universe, legacy_rows)
    extras = {
        "drops": dict(context.drops),
        "predicted_images": predicted,
        "legacy_not_food": {"limit": limit, "rows": legacy_frame.height}
    }

    return pl.concat([base_frame, legacy_frame]).sort("row_id"), extras

def write_outputs(config: CropsConfig, frame: pl.DataFrame, extras: dict) -> list[str]:
    store_dir = config.data_root / STORE_DIR_NAME
    extras["store_sha256"] = store_hash(store_dir)
    extras["splits_v2_sha256"] = read_registry(config.registry_path)[FROZEN_SPLITS]["sha256"]
    report = build_report(frame, config, extras)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    crops_path = config.output_dir / CROPS_NAME
    frame.write_parquet(crops_path)
    report_text = json.dumps(report, indent=JSON_INDENT, sort_keys=True)
    (config.output_dir / REPORT_NAME).write_text(report_text + "\n", encoding="utf-8")

    return summarize_report(report, crops_path)

def build_crops_v2(config: CropsConfig, runner) -> list[str]:
    check_output_is_free(config.output_dir)
    context = make_context(config)
    universe = read_universe(config)
    frame, extras = build_frames(config, runner, context, universe)

    return write_outputs(config, frame, extras)

def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="caloreye data crops-v2")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    parser.add_argument("--registry", type=Path, default=FROZEN_REGISTRY_PATH)
    parser.add_argument("--stage1-weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--train-fraction", type=float, default=DEFAULT_TRAIN_FRACTION)
    parser.add_argument("--instance-labels", type=Path)
    parser.add_argument("--device", default=DEFAULT_DEVICE)

    return parser

def make_config(arguments: argparse.Namespace) -> CropsConfig:
    data_root = arguments.data_root
    output_dir = arguments.output_dir
    labels_path = arguments.instance_labels

    if output_dir is None:
        output_dir = data_root / DATASETS_DIR_NAME / CROPS_V2_DIR_NAME

    if labels_path is None:
        labels_path = data_root / STORE_DIR_NAME / INSTANCE_LABELS_NAME

    check_output_is_free(output_dir)

    return CropsConfig(
        data_root=data_root,
        output_dir=output_dir,
        label_space=load_label_space(),
        unseen_roles=read_unseen_roles(),
        registry_path=arguments.registry,
        instance_labels_path=labels_path,
        train_fraction=arguments.train_fraction
    )

def main(argv: list[str] | None = None) -> list[str]:
    arguments = make_parser().parse_args(argv)
    config = make_config(arguments)
    start_run(
        "crops-v2",
        {
            "data_root": str(config.data_root),
            "output_dir": str(config.output_dir),
            "train_fraction": config.train_fraction,
            "stage1_weights": str(arguments.stage1_weights)
        }
    )
    runner = load_stage_one_runner(arguments.stage1_weights, arguments.device)

    return build_crops_v2(config, runner)
