import csv
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from caloreye.evalx.bootstrap import cluster_bootstrap_interval

REQUIRED_COLUMNS = ("image_id", "class_id")
CONFIDENCE_COLUMN = "confidence"
TRUTH_COLUMNS = ("image_id", "class_id", "group_id")

@dataclass(frozen=True)
class ImageScores:
    truth_counts: np.ndarray
    predicted_counts: np.ndarray
    matched_counts: np.ndarray
    top1_hits: np.ndarray
    groups: np.ndarray

def read_predictions(predictions_csv: Path) -> dict[str, list[tuple[float, int, str]]]:
    predictions = {}

    with predictions_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        missing = sorted(set(REQUIRED_COLUMNS) - set(columns))

        if missing:
            raise ValueError(
                f"expected columns {list(REQUIRED_COLUMNS)} in {predictions_csv}, "
                f"found {list(columns)}, missing {missing}"
            )

        for order, row in enumerate(reader):
            confidence = -float(order)

            if (row.get(CONFIDENCE_COLUMN) or "").strip():
                confidence = float(row[CONFIDENCE_COLUMN])

            entry = (confidence, order, row["class_id"].strip())
            predictions.setdefault(row["image_id"].strip(), []).append(entry)

    return predictions

def read_truth(truth: pl.DataFrame) -> tuple[dict[str, list[str]], dict[str, int]]:
    missing = sorted(set(TRUTH_COLUMNS) - set(truth.columns))

    if missing:
        raise ValueError(
            f"expected truth columns {list(TRUTH_COLUMNS)}, found {truth.columns}, "
            f"missing {missing}"
        )

    classes = {}
    groups = {}

    for row in truth.iter_rows(named=True):
        classes.setdefault(row["image_id"], []).append(row["class_id"])
        groups[row["image_id"]] = row["group_id"]

    return classes, groups

def read_rank_key(entry: tuple[float, int, str]) -> tuple[float, int]:
    return -entry[0], entry[1]

def rank_by_confidence(entries: list[tuple[float, int, str]]) -> list[str]:
    ranked = sorted(entries, key=read_rank_key)

    return [entry[2] for entry in ranked]

def count_matched(truth_classes: list[str], predicted_classes: list[str]) -> int:
    truth_counter = Counter(truth_classes)
    predicted_counter = Counter(predicted_classes)
    matched = 0

    for class_id, truth_count in truth_counter.items():
        matched += min(truth_count, predicted_counter.get(class_id, 0))

    return matched

def score_images(
        truth_classes: dict[str, list[str]],
        truth_groups: dict[str, int],
        predictions: dict[str, list[tuple[float, int, str]]]
    ) -> ImageScores:
    truth_counts = []
    predicted_counts = []
    matched_counts = []
    top1_hits = []
    groups = []

    for image_id, classes in truth_classes.items():
        ranked = rank_by_confidence(predictions.get(image_id, []))
        top1_hit = 0

        if ranked and ranked[0] in classes:
            top1_hit = 1

        truth_counts.append(len(classes))
        predicted_counts.append(len(ranked))
        matched_counts.append(count_matched(classes, ranked))
        top1_hits.append(top1_hit)
        groups.append(truth_groups[image_id])

    return ImageScores(
        truth_counts=np.array(truth_counts, dtype=float),
        predicted_counts=np.array(predicted_counts, dtype=float),
        matched_counts=np.array(matched_counts, dtype=float),
        top1_hits=np.array(top1_hits, dtype=float),
        groups=np.array(groups)
    )

def ratio_over(indices: np.ndarray, numerator: np.ndarray, denominator: np.ndarray) -> float:
    total = float(denominator[indices].sum())

    if total == 0.0:
        return 0.0

    return float(numerator[indices].sum()) / total

def build_ratio(
        numerator: np.ndarray,
        denominator: np.ndarray,
        groups: np.ndarray
    ) -> tuple[float | None, list[float] | None]:
    if len(numerator) == 0 or float(denominator.sum()) == 0.0:
        return None, None

    value = float(numerator.sum() / denominator.sum())
    statistic = partial(ratio_over, numerator=numerator, denominator=denominator)
    low, high = cluster_bootstrap_interval(np.arange(len(numerator)), groups, statistic)

    return value, [low, high]

def score_external(predictions_csv: Path, truth: pl.DataFrame) -> dict:
    truth_classes, truth_groups = read_truth(truth)
    predictions = read_predictions(predictions_csv)
    scores = score_images(truth_classes, truth_groups, predictions)
    unknown_images = len(set(predictions) - set(truth_classes))
    images = np.ones(len(scores.truth_counts))
    top1, top1_interval = build_ratio(scores.top1_hits, images, scores.groups)
    recall, recall_interval = build_ratio(
        scores.matched_counts,
        scores.truth_counts,
        scores.groups
    )
    precision, precision_interval = build_ratio(
        scores.matched_counts,
        scores.predicted_counts,
        scores.groups
    )
    predicted_total = sum(len(predictions.get(image_id, [])) for image_id in truth_classes)

    return {
        "n_images": len(truth_classes),
        "n_truth_items": int(scores.truth_counts.sum()),
        "n_predicted_items": int(predicted_total),
        "n_unknown_images": unknown_images,
        "top1_item_accuracy": top1,
        "top1_item_accuracy_ci95": top1_interval,
        "item_recall": recall,
        "item_recall_ci95": recall_interval,
        "item_precision": precision,
        "item_precision_ci95": precision_interval
    }
