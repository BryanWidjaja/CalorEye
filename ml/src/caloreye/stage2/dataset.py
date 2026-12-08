import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import polars as pl
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from caloreye.contracts import (
    ORIGIN_NOT_FOOD,
    ORIGIN_PRED_BOX,
    ORIGIN_PRED_UNMATCHED,
    LabelSpace,
)
from caloreye.data.clean import find_latest_flags
from caloreye.data.export_s1 import DATASETS_DIR_NAME
from caloreye.data.export_s2 import (
    CLASS_SOURCE_IDS,
    CROPS_NAME,
    ORIGIN_GT_BOX,
    ORIGIN_REAL_NONFOOD,
    ORIGIN_WHOLE,
    STAGE_TWO_DIR_NAME,
)
from caloreye.data.manifest import (
    ACQUISITION_DIR_NAME,
    LATEST_MANIFEST_NAME,
    WORK_DIR_NAME,
    convert_to_rgb,
)
from caloreye.data.sam3_label import INSTANCES_NAME, STORE_DIR_NAME
from caloreye.export.goldens import crop_box_with_margin
from caloreye.export.parity import prepare_stage_two_input
from caloreye.labelspace import class_id_for_source
from caloreye.taxonomy import PILOT_SOURCE_IDS

CACHE_DIR_NAME = "s2cache"
CACHE_MAX_SIDE = 512
CACHE_JPEG_QUALITY = 95
CACHE_THREADS = 12
WHOLE_SCALE_RANGE = (0.35, 1.0)
WHOLE_RATIO_RANGE = (0.75, 1.3333)
BOX_JITTER = 0.10
FLIP_PROBABILITY = 0.5
ROTATION_PROBABILITY = 0.5
ROTATION_DEGREES = 15.0
JPEG_PROBABILITY = 0.5
JPEG_QUALITY_RANGE = (40, 90)
COLOR_PROBABILITY = 0.8
COLOR_STRENGTH = 0.2
BORDER_VALUE = 128
UNSEEN_PER_FOLDER = 30
UNSEEN_SEED = 0
NOT_FOOD_SHARE = 0.10
MAX_REPEAT = 3.0
FOLDER_SPLIT_SEED = 0
LOOKALIKE_SOURCE_IDS = ("7", "8", "54")
UNSEEN_DISH_INDEX = -1
UNSEEN_BOX_LIMIT = 3
UNSEEN_MIN_AREA_FRACTION = 0.05
UNSEEN_BOX_PROMPT = "food"
SPLIT_TRAIN = "train"
SPLIT_VAL = "val"
UNCLEANED_ORIGIN = ORIGIN_WHOLE
FULL_BOX = (0.0, 0.0, 1.0, 1.0)
MIN_CROP_PIXELS = 8
MAX_CROP_ATTEMPTS = 10
SQUARE_ROOT_EXPONENT = 0.5
BYTE_MAX = 255
ORIGIN_SHARES = {"gt_box": 0.5, "pred_box": 0.3, "whole": 0.1, "not_food": 0.1}
GROUP_NOT_FOOD = "not_food"
NOT_FOOD_ORIGINS = (ORIGIN_PRED_UNMATCHED, ORIGIN_REAL_NONFOOD, ORIGIN_NOT_FOOD)
PRED_EXTRA_JITTER = 0.15
PRED_GAP_THRESHOLD = 0.03
SHARE_EPSILON = 1e-12
LOADER_WARMUP_BATCHES = 1
MISSING_ID_PREVIEW = 5
NO_CLASS_INDEX = -1

def cache_path_for(data_root: Path, image_id: str) -> Path:
    return data_root / WORK_DIR_NAME / CACHE_DIR_NAME / f"{image_id}.jpg"

def write_cache_image(data_root: Path, row: dict) -> bool:
    target = cache_path_for(data_root, row["image_id"])

    if target.is_file():
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    source = data_root / ACQUISITION_DIR_NAME / row["path"]
    temporary = target.with_suffix(".tmp")

    with Image.open(source) as image:
        image.draft("RGB", (CACHE_MAX_SIDE * 2, CACHE_MAX_SIDE * 2))
        rgb_image = convert_to_rgb(ImageOps.exif_transpose(image))
        rgb_image.thumbnail((CACHE_MAX_SIDE, CACHE_MAX_SIDE), Image.LANCZOS)
        rgb_image.save(temporary, format="JPEG", quality=CACHE_JPEG_QUALITY)

    temporary.replace(target)

    return True

def build_cache(data_root: Path, rows: list[dict]) -> int:
    unique = {}

    for row in rows:
        unique.setdefault(row["image_id"], row)

    with ThreadPoolExecutor(max_workers=CACHE_THREADS) as pool:
        created = pool.map(lambda row: write_cache_image(data_root, row), unique.values())

        return sum(1 for was_created in created if was_created)

def load_split_rows(data_root: Path, split_name: str) -> list[dict]:
    crops_path = data_root / DATASETS_DIR_NAME / STAGE_TWO_DIR_NAME / CROPS_NAME
    frame = pl.read_parquet(crops_path).filter(pl.col("split") == split_name)

    return frame.to_dicts()

def build_uncleaned_rows(data_root: Path) -> list[dict]:
    flags = pl.read_parquet(find_latest_flags(data_root / WORK_DIR_NAME))
    manifest = pl.read_parquet(data_root / WORK_DIR_NAME / LATEST_MANIFEST_NAME)
    clusters = manifest.select(["path", "dup_cluster"])
    dropped = flags.filter(~pl.col("keep") & pl.col("source_id").is_in(list(PILOT_SOURCE_IDS)))
    dropped = dropped.filter(pl.col("is_tiny") | pl.col("is_pilot_outlier"))
    dropped = dropped.join(clusters, on="path", how="left")
    kept = flags.filter(pl.col("keep")).join(clusters, on="path", how="left")
    crops_path = data_root / DATASETS_DIR_NAME / STAGE_TWO_DIR_NAME / CROPS_NAME
    val_crops = pl.read_parquet(crops_path).filter(pl.col("split") == SPLIT_VAL)
    val_ids = val_crops["image_id"].unique()
    val_clusters = kept.filter(pl.col("image_id").is_in(val_ids))["dup_cluster"].unique()
    dropped = dropped.filter(~pl.col("dup_cluster").is_in(val_clusters))
    rows = []

    for record in dropped.iter_rows(named=True):
        dish_idx = CLASS_SOURCE_IDS.index(record["source_id"])
        rows.append(
            {
                "image_id": record["image_id"],
                "path": record["path"],
                "source_id": record["source_id"],
                "x0": FULL_BOX[0],
                "y0": FULL_BOX[1],
                "x1": FULL_BOX[2],
                "y1": FULL_BOX[3],
                "dish_idx": dish_idx,
                "origin": UNCLEANED_ORIGIN,
                "split": SPLIT_TRAIN
            }
        )

    return rows

def build_unseen_rows(data_root: Path) -> list[dict]:
    flags = pl.read_parquet(find_latest_flags(data_root / WORK_DIR_NAME)).filter(pl.col("keep"))
    rng = random.Random(UNSEEN_SEED)
    rows = []

    for source_id in sorted(flags["source_id"].unique().to_list()):
        if source_id in PILOT_SOURCE_IDS:
            continue

        folder = flags.filter(pl.col("source_id") == source_id).sort("path").to_dicts()
        limit = UNSEEN_PER_FOLDER

        if source_id in LOOKALIKE_SOURCE_IDS:
            limit = len(folder)

        for record in rng.sample(folder, min(limit, len(folder))):
            rows.append(
                {
                    "image_id": record["image_id"],
                    "path": record["path"],
                    "source_id": source_id,
                    "x0": FULL_BOX[0],
                    "y0": FULL_BOX[1],
                    "x1": FULL_BOX[2],
                    "y1": FULL_BOX[3],
                    "dish_idx": UNSEEN_DISH_INDEX,
                    "origin": ORIGIN_WHOLE,
                    "split": "unseen"
                }
            )

    return rows

def read_annotation_area(annotation: dict) -> int:
    return annotation["area"]

def make_unseen_box_rows(
        unseen_rows: list[dict],
        image_records: dict,
        boxes_by_image: dict
    ) -> list[dict]:
    rows = []

    for unseen_row in unseen_rows:
        record = image_records.get(unseen_row["image_id"])

        if record is None:
            continue

        annotations = boxes_by_image.get(unseen_row["image_id"], [])
        largest = sorted(annotations, key=read_annotation_area, reverse=True)

        for annotation in largest[:UNSEEN_BOX_LIMIT]:
            left, top, box_width, box_height = annotation["bbox"]
            row = dict(unseen_row)
            row["x0"] = left / record["width"]
            row["y0"] = top / record["height"]
            row["x1"] = (left + box_width) / record["width"]
            row["y1"] = (top + box_height) / record["height"]
            row["origin"] = ORIGIN_GT_BOX
            rows.append(row)

    return rows

def build_unseen_box_rows(data_root: Path) -> list[dict]:
    store_path = data_root / STORE_DIR_NAME / INSTANCES_NAME
    payload = json.loads(store_path.read_text(encoding="utf-8"))
    image_records = {}

    for record in payload["images"]:
        image_records[record["image_id"]] = record

    boxes_by_image = {}

    for annotation in payload["annotations"]:
        is_food_prompt = annotation["prompt"] == UNSEEN_BOX_PROMPT
        is_large = annotation["area_fraction"] >= UNSEEN_MIN_AREA_FRACTION

        if is_food_prompt and is_large:
            boxes_by_image.setdefault(annotation["image_id"], []).append(annotation)

    return make_unseen_box_rows(build_unseen_rows(data_root), image_records, boxes_by_image)

def split_unseen_folders(unseen_source_ids: list[str]) -> tuple[set[str], set[str]]:
    folders = sorted(set(unseen_source_ids))
    random.Random(FOLDER_SPLIT_SEED).shuffle(folders)
    half = len(folders) // 2

    return set(folders[:half]), set(folders[half:])

def pixel_box(row: dict, width: int, height: int) -> tuple[float, float, float, float]:
    return (row["x0"] * width, row["y0"] * height, row["x1"] * width, row["y1"] * height)

def jitter_box(box: tuple, rng: random.Random) -> tuple[float, float, float, float]:
    left, top, right, bottom = box
    box_width = right - left
    box_height = bottom - top

    return (
        left + rng.uniform(-BOX_JITTER, BOX_JITTER) * box_width,
        top + rng.uniform(-BOX_JITTER, BOX_JITTER) * box_height,
        right + rng.uniform(-BOX_JITTER, BOX_JITTER) * box_width,
        bottom + rng.uniform(-BOX_JITTER, BOX_JITTER) * box_height
    )

def crop_with_margin(image: np.ndarray, box: tuple) -> np.ndarray:
    height, width = image.shape[:2]
    left, top, right, bottom = crop_box_with_margin(box, width, height)

    if right - left < MIN_CROP_PIXELS or bottom - top < MIN_CROP_PIXELS:
        return image

    return image[top:bottom, left:right]

def random_resized_crop(image: np.ndarray, rng: random.Random) -> np.ndarray:
    height, width = image.shape[:2]
    area = height * width
    attempts = 0

    while attempts < MAX_CROP_ATTEMPTS:
        attempts += 1
        target_area = area * rng.uniform(*WHOLE_SCALE_RANGE)
        ratio = rng.uniform(*WHOLE_RATIO_RANGE)
        crop_width = int(round((target_area * ratio) ** SQUARE_ROOT_EXPONENT))
        crop_height = int(round((target_area / ratio) ** SQUARE_ROOT_EXPONENT))

        if 0 < crop_width <= width and 0 < crop_height <= height:
            left = rng.randint(0, width - crop_width)
            top = rng.randint(0, height - crop_height)

            return image[top:top + crop_height, left:left + crop_width]

    return image

def rotate_image(image: np.ndarray, degrees: float) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)

    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        borderValue=(BORDER_VALUE, BORDER_VALUE, BORDER_VALUE)
    )

def jitter_colors(image: np.ndarray, rng: random.Random) -> np.ndarray:
    brightness = 1.0 + rng.uniform(-COLOR_STRENGTH, COLOR_STRENGTH)
    contrast = 1.0 + rng.uniform(-COLOR_STRENGTH, COLOR_STRENGTH)
    saturation = 1.0 + rng.uniform(-COLOR_STRENGTH, COLOR_STRENGTH)
    working = image.astype(np.float32) * brightness
    mean_value = working.mean()
    working = (working - mean_value) * contrast + mean_value
    gray = working.mean(axis=2, keepdims=True)
    working = (working - gray) * saturation + gray

    return np.clip(working, 0, BYTE_MAX).astype(np.uint8)

def recompress_jpeg(image: np.ndarray, rng: random.Random) -> np.ndarray:
    quality = rng.randint(*JPEG_QUALITY_RANGE)
    bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".jpg", bgr_image, [cv2.IMWRITE_JPEG_QUALITY, quality])

    if not success:
        return image

    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

def augment_image(image: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() < FLIP_PROBABILITY:
        image = np.ascontiguousarray(image[:, ::-1])

    if rng.random() < ROTATION_PROBABILITY:
        image = rotate_image(image, rng.uniform(-ROTATION_DEGREES, ROTATION_DEGREES))

    if rng.random() < COLOR_PROBABILITY:
        image = jitter_colors(image, rng)

    if rng.random() < JPEG_PROBABILITY:
        image = recompress_jpeg(image, rng)

    return image

def read_cached_image(data_root: Path, image_id: str) -> np.ndarray:
    with Image.open(cache_path_for(data_root, image_id)) as image:
        return np.asarray(image.convert("RGB"))

def make_crop(image: np.ndarray, row: dict, is_train: bool, rng: random.Random) -> np.ndarray:
    height, width = image.shape[:2]

    if row["origin"] in (ORIGIN_WHOLE, ORIGIN_REAL_NONFOOD):
        if is_train:
            return random_resized_crop(image, rng)

        return image

    box = pixel_box(row, width, height)

    if is_train:
        box = jitter_box(box, rng)

    return crop_with_margin(image, box)

class CropDataset(Dataset):
    def __init__(self, data_root: Path, rows: list[dict], is_train: bool, seed: int):
        self.data_root = data_root
        self.rows = rows
        self.is_train = is_train
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows[index]
        rng = random.Random()

        if not self.is_train:
            rng = random.Random(self.seed + index)

        image = read_cached_image(self.data_root, row["image_id"])
        crop = make_crop(image, row, self.is_train, rng)

        if self.is_train:
            crop = augment_image(crop, rng)

        tensor = prepare_stage_two_input(np.ascontiguousarray(crop))[0]

        return tensor, int(row["dish_idx"]), index

def split_class_shares(
        counts: list[int],
        not_food_index: int | None,
        not_food_share: float,
        max_repeat: float
    ) -> dict[int, float]:
    total = sum(counts)
    caps = {}
    active = []

    for class_index, count in enumerate(counts):
        if count > 0:
            caps[class_index] = max_repeat * count / total
            active.append(class_index)

    shares = {}
    remaining = 1.0

    if not_food_index in caps:
        shares[not_food_index] = min(not_food_share, caps[not_food_index])
        remaining = 1.0 - shares[not_food_index]
        active.remove(not_food_index)

    is_stable = False

    while active and not is_stable:
        equal_share = remaining / len(active)
        capped = []

        for class_index in active:
            if caps[class_index] < equal_share:
                capped.append(class_index)

        is_stable = len(capped) == 0

        for class_index in capped:
            shares[class_index] = caps[class_index]
            remaining -= caps[class_index]
            active.remove(class_index)

    for class_index in active:
        shares[class_index] = remaining / len(active)

    return shares

def sampler_weights(
        rows: list[dict],
        class_count: int,
        not_food_index: int | None = None,
        not_food_share: float = NOT_FOOD_SHARE,
        max_repeat: float = MAX_REPEAT
    ) -> list[float]:
    counts = [0] * class_count

    for row in rows:
        counts[row["dish_idx"]] += 1

    shares = split_class_shares(counts, not_food_index, not_food_share, max_repeat)
    weights = []

    for row in rows:
        class_index = row["dish_idx"]
        weights.append(shares[class_index] / counts[class_index])

    total_weight = sum(weights)

    return [weight / total_weight for weight in weights]

def index_for_class_id(label_space: LabelSpace, class_id: str) -> int:
    resolved = class_id_for_source(label_space, class_id)

    for label_class in label_space.classes:
        if label_class.class_id == resolved:
            return label_class.s2_index

    return NO_CLASS_INDEX

def is_v2_row_usable(row: dict, split: str) -> bool:
    if split != SPLIT_TRAIN:
        return True

    return row["s2_index"] >= 0 and row["sample_weight"] > 0

def load_crop_rows_v2(
        crops_path: Path,
        split: str,
        label_space: LabelSpace,
        *,
        origins: tuple[str, ...] | None = None
    ) -> list[dict]:
    frame = pl.read_parquet(crops_path).filter(pl.col("split") == split)

    if origins is not None:
        frame = frame.filter(pl.col("origin").is_in(list(origins)))

    indices = {}
    rows = []

    for row in frame.to_dicts():
        class_id = row["class_id"]

        if class_id not in indices:
            indices[class_id] = index_for_class_id(label_space, class_id)

        row["s2_index"] = indices[class_id]

        if is_v2_row_usable(row, split):
            rows.append(row)

    return rows

def try_cache_image(data_root: Path, row: dict) -> bool | None:
    try:
        return write_cache_image(data_root, row)
    except OSError:
        return None

def find_uncached_rows(data_root: Path, rows: list[dict]) -> dict[str, dict]:
    pending = {}

    for row in rows:
        image_id = row["image_id"]

        if image_id in pending or cache_path_for(data_root, image_id).is_file():
            continue

        pending[image_id] = row

    return pending

def ensure_cache(data_root: Path, rows: list[dict]) -> int:
    pending = find_uncached_rows(data_root, rows)
    created = 0
    failed_ids = []

    with ThreadPoolExecutor(max_workers=CACHE_THREADS) as pool:
        outcomes = pool.map(partial(try_cache_image, data_root), pending.values())

        for image_id, outcome in zip(pending, outcomes, strict=True):
            if outcome is None:
                failed_ids.append(image_id)
                continue

            if outcome:
                created += 1

    if failed_ids:
        preview = failed_ids[:MISSING_ID_PREVIEW]
        raise ValueError(
            f"expected readable source images, found {len(failed_ids)} missing, first {preview}"
        )

    return created

def jitter_box_by_amount(box: tuple, rng: random.Random, amount: float) -> tuple:
    left, top, right, bottom = box
    box_width = right - left
    box_height = bottom - top

    return (
        left + rng.uniform(-amount, amount) * box_width,
        top + rng.uniform(-amount, amount) * box_height,
        right + rng.uniform(-amount, amount) * box_width,
        bottom + rng.uniform(-amount, amount) * box_height
    )

def make_crop_v2(
        image: np.ndarray,
        row: dict,
        is_train: bool,
        rng: random.Random,
        pred_extra_jitter: float
    ) -> np.ndarray:
    height, width = image.shape[:2]
    origin = row["origin"]

    if origin == ORIGIN_REAL_NONFOOD:
        return image

    if origin == ORIGIN_WHOLE:
        if is_train:
            return random_resized_crop(image, rng)

        return image

    box = pixel_box(row, width, height)

    if is_train:
        box = jitter_box(box, rng)

    if is_train and origin == ORIGIN_PRED_BOX:
        box = jitter_box_by_amount(box, rng, pred_extra_jitter)

    return crop_with_margin(image, box)

def read_pred_extra_jitter(report_path: Path) -> float:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    gap = report.get("matched_iou_gap")

    if gap is None:
        return 0.0

    if gap >= PRED_GAP_THRESHOLD:
        return PRED_EXTRA_JITTER

    return 0.0

class CropDatasetV2(Dataset):
    def __init__(
            self,
            data_root: Path,
            rows: list[dict],
            is_train: bool,
            seed: int,
            *,
            pred_extra_jitter: float = 0.0
        ):
        self.data_root = data_root
        self.rows = rows
        self.is_train = is_train
        self.seed = seed
        self.pred_extra_jitter = pred_extra_jitter

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows[index]
        rng = random.Random()

        if not self.is_train:
            rng = random.Random(self.seed + index)

        image = read_cached_image(self.data_root, row["image_id"])
        crop = make_crop_v2(image, row, self.is_train, rng, self.pred_extra_jitter)

        if self.is_train:
            crop = augment_image(crop, rng)

        tensor = prepare_stage_two_input(np.ascontiguousarray(crop))[0]

        return tensor, int(row["s2_index"]), index

def group_name_for_row(row: dict, not_food_index: int) -> str:
    origin = row["origin"]

    if origin in NOT_FOOD_ORIGINS or row["s2_index"] == not_food_index:
        return GROUP_NOT_FOOD

    if origin not in ORIGIN_SHARES or origin == GROUP_NOT_FOOD:
        raise ValueError(f"expected origin in {sorted(ORIGIN_SHARES)}, found {origin}")

    return origin

def collect_mix_cells(
        rows: list[dict],
        class_count: int,
        not_food_index: int
    ) -> tuple[list, dict, dict]:
    row_cells = []
    counts = {}
    weight_sums = {}

    for row in rows:
        group = group_name_for_row(row, not_food_index)
        class_index = row["s2_index"]
        sample_weight = row.get("sample_weight", 1.0)

        if class_index >= class_count:
            raise ValueError(f"expected s2_index below {class_count}, found {class_index}")

        if class_index < 0 or sample_weight <= 0:
            row_cells.append(None)
            continue

        cell = (group, class_index)
        counts[cell] = counts.get(cell, 0) + 1
        weight_sums[cell] = weight_sums.get(cell, 0.0) + sample_weight
        row_cells.append(cell)

    if not counts:
        raise ValueError("expected rows with s2_index of 0 or more and sample_weight above 0")

    return row_cells, counts, weight_sums

def normalise_group_shares(origin_shares: dict, counts: dict) -> dict:
    active_shares = {}

    for cell in counts:
        share = origin_shares.get(cell[0], 0.0)

        if share > 0:
            active_shares[cell[0]] = share

    total_share = sum(active_shares.values())

    if total_share <= 0:
        raise ValueError(f"expected rows in a group of {sorted(origin_shares)}, found none")

    shares = {}

    for group, share in active_shares.items():
        shares[group] = share / total_share

    return shares

def fill_capped_shares(caps: dict, total_share: float) -> dict:
    shares = {}
    active = list(caps)
    remaining = total_share
    is_stable = False

    while active and not is_stable:
        equal_share = remaining / len(active)
        capped = []

        for class_index in active:
            if caps[class_index] < equal_share:
                capped.append(class_index)

        is_stable = len(capped) == 0

        for class_index in capped:
            shares[class_index] = caps[class_index]
            remaining -= caps[class_index]
            active.remove(class_index)

    for class_index in active:
        shares[class_index] = remaining / len(active)

    return shares

def spread_leftover_share(allocation: dict, caps: dict) -> dict:
    leftover = 1.0 - sum(allocation.values())
    headroom = 0.0

    for cell, share in allocation.items():
        headroom += caps[cell] - share

    if leftover <= SHARE_EPSILON or headroom <= SHARE_EPSILON:
        return allocation

    fraction = min(1.0, leftover / headroom)
    adjusted = {}

    for cell, share in allocation.items():
        adjusted[cell] = share + fraction * (caps[cell] - share)

    return adjusted

def allocate_cell_shares(
        counts: dict,
        group_shares: dict,
        total_rows: int,
        max_repeat: float
    ) -> dict:
    caps = {}

    for cell, count in counts.items():
        if cell[0] in group_shares:
            caps[cell] = max_repeat * count / total_rows

    allocation = {}

    for group, group_share in group_shares.items():
        group_caps = {}

        for cell, cap in caps.items():
            if cell[0] == group:
                group_caps[cell[1]] = cap

        for class_index, share in fill_capped_shares(group_caps, group_share).items():
            allocation[(group, class_index)] = share

    return spread_leftover_share(allocation, caps)

def origin_mix_weights(
        rows: list[dict],
        class_count: int,
        not_food_index: int,
        *,
        origin_shares: dict = ORIGIN_SHARES,
        max_repeat: float = MAX_REPEAT
    ) -> list[float]:
    row_cells, counts, weight_sums = collect_mix_cells(rows, class_count, not_food_index)
    group_shares = normalise_group_shares(origin_shares, counts)
    allocation = allocate_cell_shares(counts, group_shares, len(rows), max_repeat)
    weights = []

    for row, cell in zip(rows, row_cells, strict=True):
        if cell is None or cell not in allocation:
            weights.append(0.0)
            continue

        row_weight = allocation[cell] * row.get("sample_weight", 1.0) / weight_sums[cell]
        weights.append(row_weight)

    total_weight = sum(weights)

    return [weight / total_weight for weight in weights]

def measure_loader_speed(
        dataset: Dataset,
        batch_size: int,
        workers: int,
        batches: int
    ) -> float:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers)
    warmup_batches = 0

    if workers > 0:
        warmup_batches = LOADER_WARMUP_BATCHES

    crop_count = 0
    start_seconds = time.perf_counter()

    for batch_index, batch in enumerate(loader):
        if batch_index < warmup_batches:
            start_seconds = time.perf_counter()
            continue

        crop_count += len(batch[1])

        if batch_index + 1 >= warmup_batches + batches:
            break

    elapsed_seconds = time.perf_counter() - start_seconds

    if crop_count == 0:
        raise ValueError(f"expected at least one measured batch, found {crop_count} crops")

    return crop_count / elapsed_seconds

