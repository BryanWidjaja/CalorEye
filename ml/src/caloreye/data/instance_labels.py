import argparse
import json
import logging
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

from caloreye.contracts import (
    CLASS_NOT_FOOD,
    CLASS_OTHER_FOOD,
    CLASS_UNUSABLE,
    FROZEN_REGISTRY_PATH,
    FROZEN_SPLITS,
    LABEL_SOURCE_HUMAN,
    LABEL_SOURCE_QUERY,
    LABEL_SOURCE_TEACHER,
    SPLIT_TRAIN,
    LabelSpace,
)
from caloreye.data.frozen import load_frozen
from caloreye.data.sam3_label import ROLE_BY_PROMPT, ROLE_FOOD
from caloreye.data.store import StoreImage, iter_store_images
from caloreye.labelspace import (
    PILOT_CLASS_SOURCE_IDS,
    UNSEEN_CLASS_ID,
    build_wide_label_space,
    class_id_for_source,
)
from caloreye.paths import get_data_root_dir
from caloreye.preprocess import crop_box_with_margin, load_image_rgb
from caloreye.taxonomy import CLASS_MAP_PATH, read_class_map

logger = logging.getLogger(__name__)

TEACHER_MODEL_NAME = "google/siglip2-base-patch16-384"
HF_CACHE_DIR_NAME = "hf_cache"
HF_HUB_DIR_NAME = "hub"
STORE_DIR_NAME = "store"
ACQUISITION_DIR_NAME = "acquisition"
EMBEDDING_DIR_NAME = "instance_embeddings"
CHUNK_PATTERN = "emb-*.npz"
CHUNK_NAME_FORMAT = "emb-{index:05d}.npz"
LABELS_STEM = "instance_labels"
REPORT_STEM = "instance_labels_report"
CHUNK_SIZE = 2048
IMAGE_GROUP_SIZE = 32
WORKER_COUNT = 4
CROP_SIDE = 384
BATCH_SIZE = 64
SIGLIP_MEAN = 0.5
SIGLIP_STD = 0.5
PIXEL_SCALE = 255.0
TEACHER_ACCEPT = 0.6
SAME_FAMILY_CONF = 0.5
PROBE_FOLDS = 5
PROBE_C = 1.0
PROBE_ITERATIONS = 300
PROBE_LEARNING_RATE = 0.05
PROBE_FINAL_RATE_SHARE = 0.1
ADAM_BETA_ONE = 0.9
ADAM_BETA_TWO = 0.999
ADAM_EPSILON = 1e-8
STANDARDISE_FLOOR = 1e-6
PREDICT_BLOCK = 8192
RULE_SINGLE = "single_mask"
RULE_LARGEST_OF_TWO = "largest_of_two"
RULE_NONE = "none"
LARGEST_OF_TWO_COUNT = 2
MIN_TRUSTED_GROUPS = 2
JSON_INDENT = 2
CROP_CLASS_IDS = PILOT_CLASS_SOURCE_IDS + (CLASS_OTHER_FOOD, CLASS_NOT_FOOD, CLASS_UNUSABLE)
CROP_CLASS_ALIASES = {"not_food": CLASS_NOT_FOOD}
CROP_LABEL_COLUMNS = (
    "image_id",
    "annotation_id",
    "reviewer",
    "class_id",
    "teacher_class_id",
    "teacher_conf",
    "reviewed_utc"
)
LABEL_COLUMNS = (
    "annotation_id",
    "image_id",
    "class_id",
    "label_source",
    "label_conf",
    "cl_flag",
    "query_class_id",
    "teacher_class_id",
    "teacher_conf",
    "trust_rule"
)
META_SCHEMA = {
    "annotation_id": pl.String,
    "image_id": pl.String,
    "source_id": pl.String,
    "group_id": pl.Int64,
    "split": pl.String,
    "n_food_masks": pl.Int64,
    "is_largest": pl.Boolean
}

Embedder = Callable[[np.ndarray], np.ndarray]

@dataclass
class SoftmaxModel:
    weights: np.ndarray
    bias: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

@dataclass
class ProbeResult:
    query_labels: list[str]
    rules: list[str]
    probabilities: np.ndarray
    class_ids: list[str]
    thresholds: np.ndarray
    families: dict[str, str]

@dataclass
class PendingChunk:
    annotation_ids: list[str] = field(default_factory=list)
    image_ids: list[str] = field(default_factory=list)
    embeddings: list[np.ndarray] = field(default_factory=list)

    def size(self) -> int:
        return len(self.annotation_ids)

    def extend(self, annotation_ids: list[str], image_ids: list[str], vectors: np.ndarray) -> None:
        self.annotation_ids.extend(annotation_ids)
        self.image_ids.extend(image_ids)
        self.embeddings.append(vectors)

    def clear(self) -> None:
        self.annotation_ids = []
        self.image_ids = []
        self.embeddings = []

def build_default_label_space() -> LabelSpace:
    class_rows = read_class_map(CLASS_MAP_PATH)

    return build_wide_label_space(class_rows, {}, "teacher")

def list_food_instances(image: StoreImage) -> list[dict]:
    food = []

    for instance in image.instances:
        if ROLE_BY_PROMPT.get(instance.get("prompt")) == ROLE_FOOD:
            food.append(instance)

    return food

def margin_box(image_rgb: np.ndarray, record: dict, instance: dict) -> tuple[int, int, int, int]:
    image_height, image_width = image_rgb.shape[:2]
    scale_x = image_width / record["width"]
    scale_y = image_height / record["height"]
    left, top, box_width, box_height = instance["bbox"]
    box = (
        left * scale_x,
        top * scale_y,
        (left + box_width) * scale_x,
        (top + box_height) * scale_y
    )

    return crop_box_with_margin(box, image_width, image_height)

def crop_instance(
        image_rgb: np.ndarray,
        record: dict,
        instance: dict,
        crop_side: int
    ) -> np.ndarray:
    crop_left, crop_top, crop_right, crop_bottom = margin_box(image_rgb, record, instance)
    crop = Image.fromarray(image_rgb[crop_top:crop_bottom, crop_left:crop_right])
    squashed = crop.resize((crop_side, crop_side), Image.BILINEAR)

    return np.asarray(squashed, dtype=np.uint8)

def list_chunk_paths(output_dir: Path) -> list[Path]:
    if not output_dir.is_dir():
        return []

    return sorted(output_dir.glob(CHUNK_PATTERN))

def next_chunk_index(output_dir: Path) -> int:
    chunk_paths = list_chunk_paths(output_dir)

    if not chunk_paths:
        return 0

    last_stem = chunk_paths[-1].stem

    return int(last_stem.split("-")[-1]) + 1

def read_done_ids(output_dir: Path) -> set[str]:
    done_ids = set()

    for chunk_path in list_chunk_paths(output_dir):
        with np.load(chunk_path) as chunk:
            done_ids.update(chunk["annotation_ids"].tolist())

    return done_ids

def write_chunk(output_dir: Path, index: int, pending: PendingChunk) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_path = output_dir / CHUNK_NAME_FORMAT.format(index=index)
    temporary_path = chunk_path.with_suffix(".tmp")
    vectors = np.concatenate(pending.embeddings, axis=0).astype(np.float16)

    with temporary_path.open("wb") as handle:
        np.savez(
            handle,
            annotation_ids=np.array(pending.annotation_ids),
            image_ids=np.array(pending.image_ids),
            embeddings=vectors
        )

    temporary_path.replace(chunk_path)

    return chunk_path

def load_embedding_chunks(output_dir: Path) -> tuple[list[str], list[str], np.ndarray]:
    annotation_ids = []
    image_ids = []
    parts = []

    for chunk_path in list_chunk_paths(output_dir):
        with np.load(chunk_path) as chunk:
            annotation_ids.extend(chunk["annotation_ids"].tolist())
            image_ids.extend(chunk["image_ids"].tolist())
            parts.append(chunk["embeddings"])

    if not parts:
        raise FileNotFoundError(f"expected embedding chunks in {output_dir}, found none")

    return annotation_ids, image_ids, np.concatenate(parts, axis=0)

def load_teacher(data_root: Path, device: str) -> Embedder:
    import torch
    from transformers import SiglipVisionModel

    cache_dir = data_root / HF_CACHE_DIR_NAME / HF_HUB_DIR_NAME
    model = SiglipVisionModel.from_pretrained(
        TEACHER_MODEL_NAME,
        cache_dir=cache_dir,
        local_files_only=True
    )
    model = model.to(device).half().eval()

    def embed_pixels(pixels: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(pixels).to(device).half()
        scaled = (tensor / PIXEL_SCALE - SIGLIP_MEAN) / SIGLIP_STD
        channels_first = scaled.permute(0, 3, 1, 2).contiguous()

        with torch.inference_mode():
            output = model(pixel_values=channels_first)
            features = output.pooler_output.float()
            features = torch.nn.functional.normalize(features, dim=1)

        return features.cpu().numpy()

    return embed_pixels

def iter_pending_instances(
        store_dir: Path,
        done_ids: set[str]
    ) -> Iterator[tuple[dict, list[dict]]]:
    for image in iter_store_images(store_dir):
        pending = []

        for instance in list_food_instances(image):
            if instance["id"] not in done_ids:
                pending.append(instance)

        if pending:
            yield image.record, pending

def collect_image_crops(
        acquisition_dir: Path,
        crop_side: int,
        work: tuple[dict, list[dict]]
    ) -> tuple[list[str], list[str], list[np.ndarray]]:
    record, instances = work

    try:
        image_rgb = load_image_rgb(acquisition_dir / record["path"])
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        logger.warning("cannot decode %s: %s", record["path"], error)
        return [], [], []

    annotation_ids = []
    crops = []

    for instance in instances:
        annotation_ids.append(instance["id"])
        crops.append(crop_instance(image_rgb, record, instance, crop_side))

    return annotation_ids, [record["image_id"]] * len(crops), crops

def embed_crops(embedder: Embedder, crops: list[np.ndarray], batch_size: int) -> np.ndarray:
    parts = []

    for batch in batched(crops, batch_size):
        parts.append(np.asarray(embedder(np.stack(batch))))

    return np.concatenate(parts, axis=0)

def embed_instances(
        data_root: Path,
        output_dir: Path,
        *,
        batch_size: int = BATCH_SIZE,
        crop_side: int = CROP_SIDE,
        device: str = "cuda"
    ) -> int:
    done_ids = read_done_ids(output_dir)
    pending = PendingChunk()
    chunk_index = next_chunk_index(output_dir)
    embedder = load_teacher(data_root, device)
    crop_task = partial(collect_image_crops, data_root / ACQUISITION_DIR_NAME, crop_side)
    work_items = iter_pending_instances(data_root / STORE_DIR_NAME, done_ids)
    embedded_count = 0
    started = time.monotonic()

    with ThreadPoolExecutor(max_workers=WORKER_COUNT) as pool:
        for group in batched(work_items, IMAGE_GROUP_SIZE):
            for annotation_ids, image_ids, crops in pool.map(crop_task, group):
                if not crops:
                    continue

                vectors = embed_crops(embedder, crops, batch_size)
                pending.extend(annotation_ids, image_ids, vectors)
                embedded_count += len(crops)

                if pending.size() >= CHUNK_SIZE:
                    write_chunk(output_dir, chunk_index, pending)
                    chunk_index += 1
                    pending.clear()

    if pending.size() > 0:
        write_chunk(output_dir, chunk_index, pending)

    elapsed = max(time.monotonic() - started, 1e-9)
    logger.info("embedded %d crops at %.1f crops/s", embedded_count, embedded_count / elapsed)

    return embedded_count

def assign_folds(group_ids: np.ndarray, folds: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    unique_groups, group_sizes = np.unique(group_ids, return_counts=True)
    shuffled = generator.permutation(len(unique_groups))
    order = shuffled[np.argsort(-group_sizes[shuffled], kind="stable")]
    fold_sizes = np.zeros(folds, dtype=np.int64)
    fold_by_group = {}

    for position in order:
        target_fold = int(np.argmin(fold_sizes))
        fold_by_group[unique_groups[position]] = target_fold
        fold_sizes[target_fold] += group_sizes[position]

    return np.array([fold_by_group[group] for group in group_ids], dtype=np.int64)

def softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)

    return exponentials / exponentials.sum(axis=1, keepdims=True)

def fit_softmax(
        features: np.ndarray,
        targets: np.ndarray,
        *,
        class_count: int,
        c_value: float = PROBE_C
    ) -> SoftmaxModel:
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), STANDARDISE_FLOOR)
    standard = ((features - mean) / scale).astype(np.float32)
    row_count = standard.shape[0]
    onehot = np.zeros((row_count, class_count), dtype=np.float32)
    onehot[np.arange(row_count), targets] = 1.0
    penalty = 1.0 / (c_value * row_count)
    weights = np.zeros((standard.shape[1], class_count), dtype=np.float32)
    bias = np.zeros(class_count, dtype=np.float32)
    weight_first = np.zeros_like(weights)
    weight_second = np.zeros_like(weights)
    bias_first = np.zeros_like(bias)
    bias_second = np.zeros_like(bias)

    for step in range(1, PROBE_ITERATIONS + 1):
        probabilities = softmax_rows(standard @ weights + bias)
        residual = (probabilities - onehot) / row_count
        weight_gradient = standard.T @ residual + penalty * weights
        bias_gradient = residual.sum(axis=0)
        progress = step / PROBE_ITERATIONS
        rate = PROBE_LEARNING_RATE * (1.0 - (1.0 - PROBE_FINAL_RATE_SHARE) * progress)
        weights -= rate * adam_direction(weight_first, weight_second, weight_gradient, step)
        bias -= rate * adam_direction(bias_first, bias_second, bias_gradient, step)

    return SoftmaxModel(weights, bias, mean, scale)

def adam_direction(
        first: np.ndarray,
        second: np.ndarray,
        gradient: np.ndarray,
        step: int
    ) -> np.ndarray:
    first *= ADAM_BETA_ONE
    first += (1.0 - ADAM_BETA_ONE) * gradient
    second *= ADAM_BETA_TWO
    second += (1.0 - ADAM_BETA_TWO) * gradient * gradient
    first_hat = first / (1.0 - ADAM_BETA_ONE ** step)
    second_hat = second / (1.0 - ADAM_BETA_TWO ** step)

    return first_hat / (np.sqrt(second_hat) + ADAM_EPSILON)

def predict_proba(model: SoftmaxModel, features: np.ndarray) -> np.ndarray:
    parts = []

    for start in range(0, features.shape[0], PREDICT_BLOCK):
        block = features[start:start + PREDICT_BLOCK].astype(np.float32)
        standard = (block - model.mean) / model.scale
        parts.append(softmax_rows(standard @ model.weights + model.bias))

    return np.concatenate(parts, axis=0)

def compute_query_labels(source_ids: list[str], label_space: LabelSpace) -> list[str]:
    query_labels = []

    for source_id in source_ids:
        query_labels.append(class_id_for_source(label_space, source_id))

    return query_labels

def assign_trust_rules(meta: pl.DataFrame, query_labels: list[str]) -> list[str]:
    rules = []

    for row, query_label in zip(meta.iter_rows(named=True), query_labels, strict=True):
        rule = RULE_NONE
        is_head = query_label != UNSEEN_CLASS_ID

        if is_head and row["split"] == SPLIT_TRAIN and row["n_food_masks"] == 1:
            rule = RULE_SINGLE

        if (
            is_head
            and row["split"] == SPLIT_TRAIN
            and row["n_food_masks"] == LARGEST_OF_TWO_COUNT
            and row["is_largest"]
        ):
            rule = RULE_LARGEST_OF_TWO

        rules.append(rule)

    return rules

def choose_fold_count(group_ids: np.ndarray, folds: int) -> int:
    group_total = len(np.unique(group_ids))
    fold_count = min(folds, group_total)

    if fold_count < MIN_TRUSTED_GROUPS:
        raise ValueError(
            f"expected at least {MIN_TRUSTED_GROUPS} trusted groups, found {group_total}"
        )

    return fold_count

def compute_oof_probabilities(
        features: np.ndarray,
        targets: np.ndarray,
        fold_ids: np.ndarray,
        class_count: int
    ) -> np.ndarray:
    probabilities = np.zeros((features.shape[0], class_count), dtype=np.float32)

    for fold in np.unique(fold_ids):
        is_held_out = fold_ids == fold
        model = fit_softmax(features[~is_held_out], targets[~is_held_out], class_count=class_count)
        probabilities[is_held_out] = predict_proba(model, features[is_held_out])

    return probabilities

def compute_class_thresholds(
        probabilities: np.ndarray,
        targets: np.ndarray,
        class_count: int
    ) -> np.ndarray:
    thresholds = np.zeros(class_count, dtype=np.float32)
    self_confidence = probabilities[np.arange(len(targets)), targets]

    for class_index in range(class_count):
        is_class = targets == class_index

        if is_class.any():
            thresholds[class_index] = self_confidence[is_class].mean()

    return thresholds

def decide_untrusted(
        query_label: str,
        teacher_class: str,
        teacher_conf: float,
        families: dict[str, str],
        query_family: str
    ) -> tuple[str, str, float, bool]:
    is_same_family = families.get(teacher_class, teacher_class) == query_family

    if query_label == UNSEEN_CLASS_ID:
        if teacher_conf >= TEACHER_ACCEPT and not is_same_family:
            return teacher_class, LABEL_SOURCE_TEACHER, teacher_conf, False

        return UNSEEN_CLASS_ID, LABEL_SOURCE_QUERY, 1.0, False

    if teacher_class == query_label:
        return query_label, LABEL_SOURCE_QUERY, teacher_conf, False

    if is_same_family:
        return query_label, LABEL_SOURCE_QUERY, SAME_FAMILY_CONF, False

    if teacher_conf >= TEACHER_ACCEPT:
        return teacher_class, LABEL_SOURCE_TEACHER, teacher_conf, False

    return CLASS_OTHER_FOOD, LABEL_SOURCE_TEACHER, teacher_conf, True

def fit_probe_labels(
        meta: pl.DataFrame,
        embeddings: np.ndarray,
        *,
        folds: int = PROBE_FOLDS,
        seed: int = 0,
        label_space: LabelSpace | None = None
    ) -> pl.DataFrame:
    space = label_space or build_default_label_space()
    features = embeddings.astype(np.float32)
    query_labels = compute_query_labels(meta["source_id"].to_list(), space)
    rules = assign_trust_rules(meta, query_labels)
    trusted = np.array([rule != RULE_NONE for rule in rules])

    if not trusted.any():
        raise ValueError("expected trusted training instances, found none")

    trusted_rows = np.flatnonzero(trusted)
    class_ids = sorted({query_labels[row] for row in trusted_rows})
    class_index = {class_id: position for position, class_id in enumerate(class_ids)}
    trusted_targets = np.array([class_index[query_labels[row]] for row in trusted_rows])
    trusted_groups = meta["group_id"].to_numpy()[trusted]
    fold_count = choose_fold_count(trusted_groups, folds)
    fold_ids = assign_folds(trusted_groups, fold_count, seed)
    oof = compute_oof_probabilities(features[trusted], trusted_targets, fold_ids, len(class_ids))
    thresholds = compute_class_thresholds(oof, trusted_targets, len(class_ids))
    model = fit_softmax(features[trusted], trusted_targets, class_count=len(class_ids))
    probabilities = predict_proba(model, features)
    probabilities[trusted] = oof

    families = {}

    for class_row in read_class_map(CLASS_MAP_PATH):
        families[class_row.source_id] = class_row.group_id

    for label_class in space.classes:
        families[label_class.class_id] = label_class.group_id

    result = ProbeResult(query_labels, rules, probabilities, class_ids, thresholds, families)

    return assemble_labels(meta, result)

def is_confident_mislabel(
        probabilities: np.ndarray,
        query_index: int,
        thresholds: np.ndarray
    ) -> bool:
    if probabilities[query_index] >= thresholds[query_index]:
        return False

    above = probabilities >= thresholds
    above[query_index] = False

    return bool(above.any())

def assemble_labels(meta: pl.DataFrame, result: ProbeResult) -> pl.DataFrame:
    query_labels = result.query_labels
    rules = result.rules
    probabilities = result.probabilities
    class_ids = result.class_ids
    thresholds = result.thresholds
    top_index = probabilities.argmax(axis=1)
    top_conf = probabilities.max(axis=1)
    index_by_class = {class_id: position for position, class_id in enumerate(class_ids)}
    columns = {name: [] for name in LABEL_COLUMNS}
    image_ids = meta["image_id"].to_list()
    source_ids = meta["source_id"].to_list()

    for row, annotation_id in enumerate(meta["annotation_id"].to_list()):
        query_label = query_labels[row]
        teacher_class = class_ids[top_index[row]]
        teacher_conf = float(top_conf[row])
        query_family = result.families.get(source_ids[row], source_ids[row])

        if rules[row] == RULE_NONE:
            outcome = decide_untrusted(
                query_label,
                teacher_class,
                teacher_conf,
                result.families,
                query_family
            )
        else:
            query_index = index_by_class[query_label]
            query_conf = float(probabilities[row, query_index])
            is_flagged = is_confident_mislabel(probabilities[row], query_index, thresholds)
            outcome = (query_label, LABEL_SOURCE_QUERY, query_conf, is_flagged)

        class_id, label_source, label_conf, is_flagged = outcome
        values = (
            annotation_id,
            image_ids[row],
            class_id,
            label_source,
            label_conf,
            is_flagged,
            query_label,
            teacher_class,
            teacher_conf,
            rules[row]
        )

        for name, value in zip(LABEL_COLUMNS, values, strict=True):
            columns[name].append(value)

    return pl.DataFrame(columns).with_columns(
        pl.col("label_conf").cast(pl.Float32),
        pl.col("teacher_conf").cast(pl.Float32)
    )

def find_missing_columns(present: list[str], required: tuple) -> list[str]:
    missing = []

    for name in required:
        if name not in present:
            missing.append(name)

    return missing

def read_crop_labels(csv_path: Path) -> pl.DataFrame:
    frame = pl.read_csv(csv_path, infer_schema=False)
    missing = find_missing_columns(frame.columns, CROP_LABEL_COLUMNS)

    if missing:
        raise ValueError(f"expected columns {list(CROP_LABEL_COLUMNS)}, missing {missing}")

    frame = frame.select(list(CROP_LABEL_COLUMNS)).with_columns(
        pl.col("class_id").str.strip_chars().replace(CROP_CLASS_ALIASES)
    )
    problems = []

    for row in frame.iter_rows(named=True):
        if row["class_id"] not in CROP_CLASS_IDS:
            problems.append(f"{row['annotation_id']}: class_id {row['class_id']!r}")
        elif not row["reviewer"]:
            problems.append(f"{row['annotation_id']}: empty reviewer")

    if problems:
        raise ValueError(f"expected class_id in {list(CROP_CLASS_IDS)} and a reviewer, found {problems[:10]}")

    return frame

def apply_gold(labels: pl.DataFrame, crop_labels_csv: Path) -> pl.DataFrame:
    gold = read_crop_labels(crop_labels_csv)
    unknown = set(gold["annotation_id"].to_list()) - set(labels["annotation_id"].to_list())

    if unknown:
        raise ValueError(f"expected gold annotation ids inside the labels, found missing {sorted(unknown)[:10]}")

    overrides = gold.select(
        pl.col("annotation_id"),
        pl.col("class_id").alias("gold_class_id")
    )
    joined = labels.join(overrides, on="annotation_id", how="left")
    is_human = pl.col("gold_class_id").is_not_null()

    return joined.with_columns(
        pl.when(is_human).then(pl.col("gold_class_id")).otherwise(pl.col("class_id")).alias("class_id"),
        pl.when(is_human).then(pl.lit(LABEL_SOURCE_HUMAN)).otherwise(pl.col("label_source")).alias("label_source"),
        pl.when(is_human).then(pl.lit(1.0)).otherwise(pl.col("label_conf")).cast(pl.Float32).alias("label_conf"),
        pl.when(is_human).then(pl.lit(False)).otherwise(pl.col("cl_flag")).alias("cl_flag")
    ).drop("gold_class_id")

def load_split_frame(data_root: Path, registry_path: Path | None = None) -> pl.DataFrame:
    splits = load_frozen(data_root, FROZEN_SPLITS, registry_path or FROZEN_REGISTRY_PATH)

    return splits.select("image_id", "source_id", "group_id", "split")

def build_instance_table(data_root: Path) -> pl.DataFrame:
    rows = []

    for image in iter_store_images(data_root / STORE_DIR_NAME):
        food = list_food_instances(image)

        if not food:
            continue

        largest_id = max(food, key=lambda instance: instance["area_fraction"])["id"]

        for instance in food:
            rows.append(
                {
                    "annotation_id": instance["id"],
                    "image_id": image.record["image_id"],
                    "source_id": image.record["source_id"],
                    "n_food_masks": len(food),
                    "is_largest": instance["id"] == largest_id
                }
            )

    return pl.DataFrame(rows)

def build_meta(
        table: pl.DataFrame,
        splits: pl.DataFrame,
        annotation_ids: list[str]
    ) -> pl.DataFrame:
    order = pl.DataFrame(
        {"annotation_id": annotation_ids, "embedding_row": list(range(len(annotation_ids)))}
    )
    split_columns = splits.select("image_id", "group_id", "split")
    joined = table.join(split_columns, on="image_id", how="inner")
    joined = joined.join(order, on="annotation_id", how="inner")

    return joined.sort("embedding_row").select(
        "annotation_id",
        "image_id",
        "source_id",
        "group_id",
        "split",
        "n_food_masks",
        "is_largest",
        "embedding_row"
    )

def versioned_name(stem: str, version: str | None, suffix: str) -> str:
    if version is None:
        return f"{stem}{suffix}"

    return f"{stem}-{version}{suffix}"

def summarise_labels(meta: pl.DataFrame, labels: pl.DataFrame, missing_count: int) -> dict:
    trusted = labels.filter(pl.col("trust_rule") != RULE_NONE)
    hits = trusted.filter(pl.col("teacher_class_id") == pl.col("query_class_id"))
    per_class = {}

    for class_id in PILOT_CLASS_SOURCE_IDS:
        rows = trusted.filter(pl.col("query_class_id") == class_id)
        correct = rows.filter(pl.col("teacher_class_id") == class_id).height
        per_class[class_id] = {"rows": rows.height, "top1": correct / max(rows.height, 1)}

    flagged = labels.group_by("query_class_id").agg(pl.col("cl_flag").mean().alias("share"))
    largest = labels.join(meta.select("annotation_id", "is_largest"), on="annotation_id")
    largest = largest.filter(pl.col("is_largest") & pl.col("query_class_id").is_in(PILOT_CLASS_SOURCE_IDS))
    changed = largest.filter(pl.col("class_id") != pl.col("query_class_id")).height
    counts = labels.group_by("label_source").len().rows()

    return {
        "rows": labels.height,
        "missing_embeddings": missing_count,
        "oof_top1": hits.height / max(trusted.height, 1),
        "oof_top1_by_pilot_class": per_class,
        "flagged_share_by_class": dict(flagged.rows()),
        "label_source_counts": dict(counts),
        "largest_pilot_labels": largest.height,
        "largest_pilot_labels_changed": changed
    }

def write_json_atomic(output_path: Path, payload: dict) -> None:
    temporary_path = output_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(payload, indent=JSON_INDENT) + "\n", encoding="utf-8")
    temporary_path.replace(output_path)

def write_parquet_atomic(output_path: Path, frame: pl.DataFrame) -> None:
    temporary_path = output_path.with_suffix(".tmp")
    frame.write_parquet(temporary_path)
    temporary_path.replace(output_path)

def run_teacher(
        data_root: Path,
        *,
        device: str = "cuda",
        version: str | None = None,
        registry_path: Path | None = None,
        label_space: LabelSpace | None = None
    ) -> list[str]:
    store_dir = data_root / STORE_DIR_NAME
    labels_path = store_dir / versioned_name(LABELS_STEM, version, ".parquet")
    report_path = store_dir / versioned_name(REPORT_STEM, version, ".json")

    if labels_path.exists():
        raise FileExistsError(f"expected no file at {labels_path}, pass a new --version to keep both")

    embedding_dir = store_dir / EMBEDDING_DIR_NAME
    embed_instances(data_root, embedding_dir, device=device)
    annotation_ids, _, vectors = load_embedding_chunks(embedding_dir)
    table = build_instance_table(data_root)
    splits = load_split_frame(data_root, registry_path)
    meta = build_meta(table, splits, annotation_ids)
    missing_count = table.height - meta.height
    aligned = vectors[meta["embedding_row"].to_numpy()]
    labels = fit_probe_labels(meta.drop("embedding_row"), aligned, label_space=label_space)
    write_parquet_atomic(labels_path, labels)
    summary = summarise_labels(meta, labels, missing_count)
    write_json_atomic(report_path, summary)

    return [
        f"wrote {labels.height} instance labels to {labels_path}",
        f"oof top-1 {summary['oof_top1']:.3f}, label sources {summary['label_source_counts']}"
    ]

def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(prog="caloreye label teacher")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--version")
    arguments = parser.parse_args(argv)

    return run_teacher(arguments.data_root, device=arguments.device, version=arguments.version)
