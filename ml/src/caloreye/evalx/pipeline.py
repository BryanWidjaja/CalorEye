import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl
import torch

from caloreye.evalx.stage1 import calculate_cached_iou
from caloreye.preprocess import crop_box_with_margin, load_image_rgb, prepare_stage_two_input
from caloreye.stage1.decode import DecodeSettings
from caloreye.stage1.predict import predict_images

FLUSH_IMAGES = 200
DEFAULT_SCORE_THRESHOLD = 0.05
DEFAULT_MAX_PREDICTIONS = 30
DEFAULT_BATCH_SIZE = 16
EAGER_BATCH_SIZE = 64
PARTS_DIR_NAME = "parts"
META_NAME = "meta.json"
TABLE_NAMES = ("images", "truth", "predictions", "pairs")
WRITE_ORDER = ("truth", "predictions", "pairs", "images")
PART_DIGITS = 5
TEMP_SUFFIX = ".tmp"
JSON_INDENT = 2
MIN_CROP_SIZE = 1
LOGIT_RANK = 2
STAGE_TWO_MODEL_NAME = "efficientnet_b0.ra4_e3600_r224_in1k"


class StageTwoRunner(Protocol):
    def logits(self, crops: list[np.ndarray]) -> np.ndarray:
        ...


@dataclass(frozen=True)
class TruthInstance:
    annotation_id: str
    class_id: str
    label_source: str
    mask: np.ndarray


@dataclass(frozen=True)
class PipelineOptions:
    score_threshold: float = DEFAULT_SCORE_THRESHOLD
    max_predictions: int = DEFAULT_MAX_PREDICTIONS
    batch_size: int = DEFAULT_BATCH_SIZE
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineCache:
    images: pl.DataFrame
    truth: pl.DataFrame
    predictions: pl.DataFrame
    pairs: pl.DataFrame
    meta: dict


@dataclass(frozen=True)
class PipelineContext:
    truth_by_image: object
    stage_two_runner: StageTwoRunner
    max_predictions: int


@dataclass(frozen=True)
class ImageEvidence:
    image_row: dict
    shape: tuple[int, int]
    truths: list[TruthInstance]
    detections: list
    intersections: np.ndarray
    food_intersections: np.ndarray
    areas: np.ndarray
    logits: np.ndarray


class EagerStageTwoRunner:
    def __init__(self, weights_path: Path, class_count: int, device: str) -> None:
        import timm

        model = timm.create_model(
            STAGE_TWO_MODEL_NAME,
            pretrained=False,
            num_classes=class_count
        )
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        model.eval()
        self.device = device
        self.model = model.to(device)

    def logits(self, crops: list[np.ndarray]) -> np.ndarray:
        parts = []

        for start in range(0, len(crops), EAGER_BATCH_SIZE):
            chunk = crops[start:start + EAGER_BATCH_SIZE]
            batch = torch.cat([prepare_stage_two_input(crop) for crop in chunk])

            with torch.inference_mode():
                outputs = self.model(batch.to(self.device))

            parts.append(outputs.float().cpu().numpy())

        if not parts:
            return np.zeros((0, 0), dtype=np.float32)

        return np.concatenate(parts).astype(np.float32)


class PteStageTwoRunner:
    def __init__(self, pte_path: Path) -> None:
        from caloreye.export.parity import load_runtime_method

        self.method = load_runtime_method(pte_path)

    def logits(self, crops: list[np.ndarray]) -> np.ndarray:
        from caloreye.export.parity import require_contiguous

        rows = []

        for crop in crops:
            single = prepare_stage_two_input(crop).contiguous()
            require_contiguous(single)
            rows.append(self.method.execute([single])[0].numpy().reshape(-1))

        if not rows:
            return np.zeros((0, 0), dtype=np.float32)

        return np.stack(rows).astype(np.float32)


def read_pipeline_options(options: dict) -> PipelineOptions:
    allowed = PipelineOptions.__dataclass_fields__.keys()
    unknown = sorted(set(options) - set(allowed))

    if unknown:
        raise TypeError(f"expected options {sorted(allowed)}, found unknown {unknown}")

    return PipelineOptions(**options)


def build_schemas(images: pl.DataFrame) -> dict[str, dict]:
    source_type = images.schema["source_id"]
    group_type = images.schema["group_id"]

    return {
        "images": {
            "image_id": pl.String,
            "source_id": source_type,
            "group_id": group_type,
            "height": pl.Int32,
            "width": pl.Int32,
            "n_truth": pl.Int32
        },
        "truth": {
            "image_id": pl.String,
            "annotation_id": pl.String,
            "class_id": pl.String,
            "label_source": pl.String,
            "area": pl.Int64
        },
        "predictions": {
            "image_id": pl.String,
            "pred_index": pl.Int32,
            "s1_score": pl.Float64,
            "x0": pl.Float32,
            "y0": pl.Float32,
            "x1": pl.Float32,
            "y1": pl.Float32,
            "area": pl.Int64,
            "food_intersection": pl.Int64,
            "logits": pl.List(pl.Float32)
        },
        "pairs": {
            "image_id": pl.String,
            "pred_index": pl.Int32,
            "annotation_id": pl.String,
            "intersection": pl.Int64,
            "iou": pl.Float32
        }
    }


def locate_window(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    rows = np.flatnonzero(mask.any(axis=1))

    if len(rows) == 0:
        return None

    columns = np.flatnonzero(mask.any(axis=0))

    return int(rows[0]), int(rows[-1]) + 1, int(columns[0]), int(columns[-1]) + 1


def collect_overlaps(
        masks: list[np.ndarray],
        truth_stack: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
    truth_union = truth_stack.any(axis=0)
    intersections = np.zeros((len(masks), len(truth_stack)), dtype=np.int64)
    food_intersections = np.zeros(len(masks), dtype=np.int64)

    for position, mask in enumerate(masks):
        window = locate_window(mask)

        if window is None:
            continue

        top, bottom, left, right = window
        region = mask[top:bottom, left:right]
        union_region = truth_union[top:bottom, left:right]
        food_intersections[position] = np.count_nonzero(union_region & region)

        if len(truth_stack) > 0:
            overlaps = truth_stack[:, top:bottom, left:right] & region
            intersections[position] = overlaps.sum(axis=(1, 2))

    return intersections, food_intersections


def stack_truth_masks(truths: list[TruthInstance], shape: tuple[int, int]) -> np.ndarray:
    for truth in truths:
        if truth.mask.shape != shape:
            raise ValueError(
                f"expected truth mask {truth.annotation_id} of shape {shape}, "
                f"found {truth.mask.shape}"
            )

    if not truths:
        return np.zeros((0, *shape), dtype=bool)

    return np.stack([truth.mask.astype(bool) for truth in truths])


def rank_detections(detections: list, max_predictions: int, shape: tuple[int, int]) -> list:
    ranked = sorted(detections, key=lambda detection: -detection.score)[:max_predictions]

    for detection in ranked:
        if detection.mask.shape != shape:
            raise ValueError(
                f"expected prediction mask of shape {shape}, found {detection.mask.shape}"
            )

    return ranked


def crop_region(image_rgb: np.ndarray, box: tuple) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    left, top, right, bottom = crop_box_with_margin(box, width, height)
    right = min(width, max(right, left + MIN_CROP_SIZE))
    bottom = min(height, max(bottom, top + MIN_CROP_SIZE))
    left = min(left, right - MIN_CROP_SIZE)
    top = min(top, bottom - MIN_CROP_SIZE)

    return image_rgb[top:bottom, left:right]


def run_stage_two(
        runner: StageTwoRunner,
        image_rgb: np.ndarray,
        detections: list
    ) -> np.ndarray:
    if not detections:
        return np.zeros((0, 0), dtype=np.float32)

    crops = [crop_region(image_rgb, detection.box_xyxy) for detection in detections]
    logits = np.asarray(runner.logits(crops), dtype=np.float32)

    if logits.ndim != LOGIT_RANK or logits.shape[0] != len(detections):
        raise ValueError(f"expected logits of shape ({len(detections)}, K), found {logits.shape}")

    return logits


def build_image_row(evidence: ImageEvidence) -> dict:
    height, width = evidence.shape

    return {
        "image_id": evidence.image_row["image_id"],
        "source_id": evidence.image_row["source_id"],
        "group_id": evidence.image_row["group_id"],
        "height": height,
        "width": width,
        "n_truth": len(evidence.truths)
    }


def build_truth_rows(evidence: ImageEvidence, truth_areas: list[int]) -> list[dict]:
    rows = []

    for truth, area in zip(evidence.truths, truth_areas, strict=True):
        rows.append(
            {
                "image_id": evidence.image_row["image_id"],
                "annotation_id": truth.annotation_id,
                "class_id": truth.class_id,
                "label_source": truth.label_source,
                "area": area
            }
        )

    return rows


def build_prediction_rows(evidence: ImageEvidence) -> list[dict]:
    rows = []

    for position, detection in enumerate(evidence.detections):
        left, top, right, bottom = detection.box_xyxy
        rows.append(
            {
                "image_id": evidence.image_row["image_id"],
                "pred_index": position,
                "s1_score": float(detection.score),
                "x0": float(left),
                "y0": float(top),
                "x1": float(right),
                "y1": float(bottom),
                "area": int(evidence.areas[position]),
                "food_intersection": int(evidence.food_intersections[position]),
                "logits": evidence.logits[position].tolist()
            }
        )

    return rows


def build_pair_rows(evidence: ImageEvidence, truth_areas: list[int]) -> list[dict]:
    prediction_areas = evidence.areas.astype(np.float32)
    truth_area_array = np.asarray(truth_areas, dtype=np.float32)
    intersections = evidence.intersections.astype(np.float32)
    iou = calculate_cached_iou(intersections, prediction_areas, truth_area_array)
    rows = []

    for position, column in np.argwhere(evidence.intersections > 0):
        rows.append(
            {
                "image_id": evidence.image_row["image_id"],
                "pred_index": int(position),
                "annotation_id": evidence.truths[column].annotation_id,
                "intersection": int(evidence.intersections[position, column]),
                "iou": float(iou[position, column])
            }
        )

    return rows


def build_image_rows(evidence: ImageEvidence) -> dict[str, list[dict]]:
    truth_areas = [int(np.count_nonzero(truth.mask)) for truth in evidence.truths]

    return {
        "images": [build_image_row(evidence)],
        "truth": build_truth_rows(evidence, truth_areas),
        "predictions": build_prediction_rows(evidence),
        "pairs": build_pair_rows(evidence, truth_areas)
    }


def process_image(image_row: dict, detections: list, context: PipelineContext) -> dict:
    image_rgb = load_image_rgb(Path(image_row["path"]))
    shape = (int(image_rgb.shape[0]), int(image_rgb.shape[1]))
    truths = list(context.truth_by_image(image_row["image_id"]))
    ranked = rank_detections(detections, context.max_predictions, shape)
    masks = [detection.mask.astype(bool) for detection in ranked]
    intersections, food_intersections = collect_overlaps(masks, stack_truth_masks(truths, shape))
    evidence = ImageEvidence(
        image_row=image_row,
        shape=shape,
        truths=truths,
        detections=ranked,
        intersections=intersections,
        food_intersections=food_intersections,
        areas=np.asarray([np.count_nonzero(mask) for mask in masks], dtype=np.int64),
        logits=run_stage_two(context.stage_two_runner, image_rgb, ranked)
    )

    return build_image_rows(evidence)


class PartWriter:
    def __init__(self, parts_dir: Path, schemas: dict[str, dict], next_index: int) -> None:
        self.parts_dir = parts_dir
        self.schemas = schemas
        self.next_index = next_index
        self.rows = self.empty_rows()

    def empty_rows(self) -> dict[str, list[dict]]:
        return {name: [] for name in TABLE_NAMES}

    def image_count(self) -> int:
        return len(self.rows["images"])

    def add(self, image_rows: dict[str, list[dict]]) -> None:
        for name in TABLE_NAMES:
            self.rows[name].extend(image_rows[name])

        if self.image_count() >= FLUSH_IMAGES:
            self.flush()

    def flush(self) -> None:
        if self.image_count() == 0:
            return

        for name in WRITE_ORDER:
            frame = pl.DataFrame(self.rows[name], schema=self.schemas[name])
            final_path = self.parts_dir / f"{name}-{self.next_index:0{PART_DIGITS}d}.parquet"
            temp_path = final_path.with_name(final_path.name + TEMP_SUFFIX)
            frame.write_parquet(temp_path)
            temp_path.replace(final_path)

        self.next_index += 1
        self.rows = self.empty_rows()


def list_part_paths(parts_dir: Path, name: str) -> list[Path]:
    return sorted(parts_dir.glob(f"{name}-*.parquet"))


def read_done_ids(parts_dir: Path) -> set[str]:
    done_ids = set()

    for part_path in list_part_paths(parts_dir, "images"):
        done_ids.update(pl.read_parquet(part_path, columns=["image_id"]).get_column("image_id"))

    return done_ids


def stream_images(
        pending: pl.DataFrame,
        stage_one_runner,
        options: PipelineOptions,
        context: PipelineContext,
        writer: PartWriter
    ) -> None:
    rows_by_path = {Path(row["path"]): row for row in pending.to_dicts()}

    if len(rows_by_path) != pending.height:
        raise ValueError(
            f"expected one path per image, found {len(rows_by_path)} for {pending.height} images"
        )

    settings = DecodeSettings(
        score_threshold=options.score_threshold,
        max_detections=options.max_predictions
    )
    results = predict_images(stage_one_runner, list(rows_by_path), settings, options.batch_size)

    for path, detections in results:
        writer.add(process_image(rows_by_path[path], detections, context))


def consolidate(output_dir: Path, schemas: dict[str, dict], image_ids: list[str]) -> None:
    parts_dir = output_dir / PARTS_DIR_NAME

    for name in TABLE_NAMES:
        frames = [pl.read_parquet(part_path) for part_path in list_part_paths(parts_dir, name)]
        frame = pl.DataFrame([], schema=schemas[name])

        if frames:
            frame = pl.concat(frames)

        frame = frame.filter(pl.col("image_id").is_in(image_ids))
        frame.write_parquet(output_dir / f"{name}.parquet")


def write_meta(output_dir: Path, options: PipelineOptions, image_count: int) -> None:
    payload = dict(options.meta)
    payload["pipeline"] = {
        "score_threshold": options.score_threshold,
        "max_predictions": options.max_predictions,
        "batch_size": options.batch_size,
        "images": image_count
    }
    text = json.dumps(payload, indent=JSON_INDENT, sort_keys=True)
    (output_dir / META_NAME).write_text(text + "\n", encoding="utf-8")


def run_pipeline(
        images: pl.DataFrame,
        truth_by_image,
        stage_one_runner,
        stage_two_runner: StageTwoRunner,
        output_dir: Path,
        **options
    ) -> PipelineCache:
    settings = read_pipeline_options(options)
    parts_dir = output_dir / PARTS_DIR_NAME
    parts_dir.mkdir(parents=True, exist_ok=True)
    schemas = build_schemas(images)
    done_ids = read_done_ids(parts_dir)
    pending = images.filter(~pl.col("image_id").is_in(sorted(done_ids)))
    context = PipelineContext(truth_by_image, stage_two_runner, settings.max_predictions)
    writer = PartWriter(parts_dir, schemas, len(list_part_paths(parts_dir, "images")))
    stream_images(pending, stage_one_runner, settings, context, writer)
    writer.flush()
    consolidate(output_dir, schemas, images.get_column("image_id").to_list())
    write_meta(output_dir, settings, images.height)

    return load_cache(output_dir)


def load_cache(output_dir: Path) -> PipelineCache:
    frames = {name: pl.read_parquet(output_dir / f"{name}.parquet") for name in TABLE_NAMES}
    meta_path = output_dir / META_NAME
    meta = {}

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    return PipelineCache(
        images=frames["images"],
        truth=frames["truth"],
        predictions=frames["predictions"],
        pairs=frames["pairs"],
        meta=meta
    )
