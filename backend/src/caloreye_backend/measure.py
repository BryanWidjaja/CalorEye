import csv
import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np
import polars as pl
from caloreye.contracts import FROZEN_REGISTRY_PATH, ORIGIN_GT_BOX
from caloreye.data.frozen import frozen_path
from caloreye.evalx.bootstrap import cluster_bootstrap_interval
from caloreye.evalx.external import score_external
from caloreye.evalx.pipeline import crop_region
from caloreye.evalx.slices import resolve_image_path
from caloreye.paths import get_data_root_dir
from caloreye.preprocess import load_image_rgb
from caloreye.taxonomy import PILOT_SOURCE_IDS

from caloreye_backend.nutrition import load_nutrition_v1
from caloreye_backend.pipeline import (
    SiglipZeroShotClassifier,
    build_dish_vocabulary,
    load_siglip_classifier,
)

SLICE_VAL = "s2_val"
SLICE_CALIB = "s2_calib"
SLICE_TEST = "s2_test_web"
DEFAULT_EVAL_DIR = Path(".orchestration/demo")
PREDICTIONS_FILENAME = "zeroshot_predictions.csv"
EVAL_FILENAME = "zeroshot_eval.json"
LABEL_SOURCE_NOTE = "search query + SigLIP 2 teacher (not human)"
THRESHOLD_STEPS = 41
CROP_COLUMNS = [
    "row_id",
    "image_id",
    "path",
    "class_id",
    "x0",
    "y0",
    "x1",
    "y1",
    "group_id",
    "origin"
]
JSON_INDENT = 2
BATCH_CROP_LIMIT = 128
MIN_BOOTSTRAP_GROUPS = 2

@dataclass(frozen=True)
class CropPrediction:
    row_id: str
    image_id: str
    truth_class_id: str
    group_id: int
    predicted_class_id: str
    confidence: float
    best_dish_sim: float
    is_unknown: bool

def read_gt_crop_rows(
        data_root: Path,
        slice_name: str,
        limit: int | None = None
    ) -> list[dict]:
    parquet_path = frozen_path(data_root, slice_name, FROZEN_REGISTRY_PATH)
    frame = pl.read_parquet(parquet_path, columns=CROP_COLUMNS)
    filtered = frame.filter(pl.col("origin") == ORIGIN_GT_BOX).sort("image_id")

    if limit is not None:
        filtered = filtered.head(limit)

    return filtered.to_dicts()

def extract_crops_for_image(data_root: Path, image_rows: list[dict]) -> list[np.ndarray]:
    image_rgb = load_image_rgb(resolve_image_path(data_root, image_rows[0]["path"]))
    height, width = image_rgb.shape[:2]
    crops = []

    for row in image_rows:
        box = (
            row["x0"] * width,
            row["y0"] * height,
            row["x1"] * width,
            row["y1"] * height
        )
        crops.append(crop_region(image_rgb, box))

    return crops

def read_image_key(row: dict) -> str:
    return row["image_id"]

def predict_crop_batch(
        classifier: SiglipZeroShotClassifier,
        pending_rows: list[dict],
        pending_crops: list[np.ndarray]
    ) -> list[CropPrediction]:
    matches = classifier.classify_crops(pending_crops)
    results = []

    for row, match in zip(pending_rows, matches, strict=True):
        top1 = match.top3[0]
        results.append(
            CropPrediction(
                row_id=row["row_id"],
                image_id=row["image_id"],
                truth_class_id=row["class_id"],
                group_id=int(row["group_id"]),
                predicted_class_id=top1.class_id,
                confidence=top1.score,
                best_dish_sim=match.best_dish_sim,
                is_unknown=match.is_unknown
            )
        )

    return results

def score_crop_rows(
        classifier: SiglipZeroShotClassifier,
        rows: list[dict],
        data_root: Path
    ) -> list[CropPrediction]:
    predictions = []
    pending_rows = []
    pending_crops = []

    for _, group in groupby(rows, key=read_image_key):
        image_rows = list(group)

        try:
            crops = extract_crops_for_image(data_root, image_rows)
        except OSError:
            continue

        pending_rows.extend(image_rows)
        pending_crops.extend(crops)

        if len(pending_crops) >= BATCH_CROP_LIMIT:
            predictions.extend(predict_crop_batch(classifier, pending_rows, pending_crops))
            pending_rows = []
            pending_crops = []

    if pending_crops:
        predictions.extend(predict_crop_batch(classifier, pending_rows, pending_crops))

    return predictions

def fit_unknown_threshold(
        known_sims: np.ndarray,
        unseen_sims: np.ndarray
    ) -> float:
    if len(known_sims) == 0 or len(unseen_sims) == 0:
        return 0.0

    low = float(min(np.min(known_sims), np.min(unseen_sims)))
    high = float(max(np.max(known_sims), np.max(unseen_sims)))
    best_threshold = low
    best_score = -1.0

    for threshold in np.linspace(low, high, THRESHOLD_STEPS):
        tpr_known = float(np.mean(known_sims >= threshold))
        tnr_unseen = float(np.mean(unseen_sims < threshold))
        balanced = 0.5 * (tpr_known + tnr_unseen)

        if balanced > best_score:
            best_score = balanced
            best_threshold = float(threshold)

    return round(best_threshold, 4)

def compute_top1_with_ci(predictions: list[CropPrediction]) -> dict:
    if not predictions:
        return {"n": 0, "top1": None, "top1_ci95": None}

    hits = np.array(
        [1.0 if item.predicted_class_id == item.truth_class_id else 0.0 for item in predictions],
        dtype=float
    )
    groups = np.array([item.group_id for item in predictions], dtype=np.int64)
    point = float(np.mean(hits))

    if len(np.unique(groups)) < MIN_BOOTSTRAP_GROUPS:
        return {"n": len(predictions), "top1": round(point, 4), "top1_ci95": None}

    low, high = cluster_bootstrap_interval(hits, groups, np.mean)

    return {
        "n": len(predictions),
        "top1": round(point, 4),
        "top1_ci95": [round(low, 4), round(high, 4)]
    }

def compute_per_dish_accuracy(predictions: list[CropPrediction]) -> dict[str, dict]:
    grouped = {}

    for item in predictions:
        grouped.setdefault(item.truth_class_id, []).append(item)

    report = {}

    for class_id in sorted(grouped):
        items = grouped[class_id]
        hits = sum(1 for item in items if item.predicted_class_id == item.truth_class_id)
        report[class_id] = {
            "n": len(items),
            "top1": round(hits / len(items), 4)
        }

    return report

def write_predictions_csv(predictions: list[CropPrediction], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "class_id", "confidence"])
        writer.writeheader()

        for item in predictions:
            writer.writerow(
                {
                    "image_id": item.row_id,
                    "class_id": item.predicted_class_id,
                    "confidence": f"{item.confidence:.4f}"
                }
            )

def run_measurement(
        output_dir: Path = DEFAULT_EVAL_DIR,
        data_root: Path | None = None,
        device: str = "cuda",
        limit: int | None = None
    ) -> dict:
    resolved_root = data_root or get_data_root_dir()
    entries = load_nutrition_v1()
    vocabulary = build_dish_vocabulary(entries)
    head_ids = set(vocabulary.class_ids)
    classifier = load_siglip_classifier(resolved_root, vocabulary, device=device)

    val_rows = read_gt_crop_rows(resolved_root, SLICE_VAL, limit=limit)
    val_preds = score_crop_rows(classifier, val_rows, resolved_root)
    val_known = [item for item in val_preds if item.truth_class_id in head_ids]

    calib_rows = read_gt_crop_rows(resolved_root, SLICE_CALIB, limit=limit)
    calib_preds = score_crop_rows(classifier, calib_rows, resolved_root)
    calib_known_sims = np.array(
        [item.best_dish_sim for item in calib_preds if item.truth_class_id in head_ids],
        dtype=float
    )
    calib_unseen_sims = np.array(
        [item.best_dish_sim for item in calib_preds if item.truth_class_id not in head_ids],
        dtype=float
    )
    fitted_threshold = fit_unknown_threshold(calib_known_sims, calib_unseen_sims)

    test_rows = read_gt_crop_rows(resolved_root, SLICE_TEST, limit=limit)
    test_preds = score_crop_rows(classifier, test_rows, resolved_root)
    test_known = [item for item in test_preds if item.truth_class_id in head_ids]
    test_pilot = [item for item in test_known if item.truth_class_id in PILOT_SOURCE_IDS]

    predictions_csv = output_dir / PREDICTIONS_FILENAME
    write_predictions_csv(test_known, predictions_csv)
    truth_frame = pl.DataFrame(
        {
            "image_id": [item.row_id for item in test_known],
            "class_id": [item.truth_class_id for item in test_known],
            "group_id": [item.group_id for item in test_known]
        }
    )
    external_summary = score_external(predictions_csv, truth_frame)
    rejected_unknown = sum(1 for item in test_preds if item.best_dish_sim < fitted_threshold)

    report = {
        "label_source": LABEL_SOURCE_NOTE,
        "vocabulary_size": len(head_ids),
        "unknown_threshold_calib": fitted_threshold,
        "s2_val_head": compute_top1_with_ci(val_known),
        "s2_test_web_head": compute_top1_with_ci(test_known),
        "s2_test_web_pilot_6": compute_top1_with_ci(test_pilot),
        "s2_test_web_external_scorer": external_summary,
        "s2_test_web_total_rows": len(test_preds),
        "s2_test_web_below_threshold": rejected_unknown,
        "v3_reference_pilot_6_top1": 0.771,
        "per_dish_s2_test_web": compute_per_dish_accuracy(test_known)
    }

    eval_path = output_dir / EVAL_FILENAME
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(report, indent=JSON_INDENT) + "\n", encoding="utf-8")

    return report
