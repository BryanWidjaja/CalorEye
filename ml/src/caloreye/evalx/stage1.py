from dataclasses import dataclass
from functools import partial

import numpy as np

from caloreye.contracts import MAX_ITEMS
from caloreye.evalx.bootstrap import cluster_bootstrap_interval
from caloreye.evalx.match import IOA_THRESHOLD, MIN_MULTIPLE, greedy_match, match_instances
from caloreye.evalx.metrics import safe_divide

SWEEP_STEP = 0.05
SWEEP_COUNT = 10
SWEEP_DIGITS = 2
SWEEP_THRESHOLDS = tuple(
    round(SWEEP_STEP * step, SWEEP_DIGITS) for step in range(1, SWEEP_COUNT + 1)
)
RECALL_TARGET = 0.95
MAX_MEAN_PREDICTIONS = 8.0
FOOD_PRECISION_TARGET = 0.95
UNREACHABLE_TAU_ITEM = 1.01
RQ_ERROR_WEIGHT = 0.5
WITHIN_ONE_COUNT = 1
SOURCE_FIELDS = ("truth", "matched", "merges", "splits")
MIN_AREA = 1.0


@dataclass(frozen=True)
class StageOneImage:
    image_id: str
    source_id: str
    group_id: str
    truth_masks: np.ndarray
    prediction_masks: np.ndarray
    prediction_scores: np.ndarray


@dataclass(frozen=True)
class ImageOutcome:
    truth: int
    predicted: int
    matched: int
    iou_sum: float
    merges: int
    splits: int
    food_hits: int


def merge_split_rate(merges: int, splits: int, truth: int) -> float:
    return safe_divide(merges + splits, truth)


def select_predictions(image: StageOneImage, confidence: float) -> np.ndarray:
    scores = np.asarray(image.prediction_scores, dtype=float)
    kept = np.flatnonzero(scores >= confidence)
    ranked = kept[np.argsort(-scores[kept], kind="stable")]
    limited = ranked[:MAX_ITEMS]

    return np.asarray(image.prediction_masks, dtype=bool)[limited]


def count_food_hits(prediction_masks: np.ndarray, truth_masks: np.ndarray) -> int:
    if len(prediction_masks) == 0 or len(truth_masks) == 0:
        return 0

    truth_union = truth_masks.any(axis=0)
    flat_predictions = prediction_masks.reshape(len(prediction_masks), -1)
    areas = flat_predictions.sum(axis=1)
    overlaps = (flat_predictions & truth_union.reshape(1, -1)).sum(axis=1)
    inside = overlaps / np.maximum(areas, 1)

    return int((inside >= IOA_THRESHOLD).sum())


def evaluate_image(image: StageOneImage, confidence: float) -> ImageOutcome:
    predictions = select_predictions(image, confidence)
    truth = np.asarray(image.truth_masks, dtype=bool)
    result = match_instances(predictions, truth)
    iou_sum = sum(score for _, _, score in result.matches)

    return ImageOutcome(
        truth=len(truth),
        predicted=len(predictions),
        matched=len(result.matches),
        iou_sum=float(iou_sum),
        merges=result.merge_count,
        splits=result.split_count,
        food_hits=count_food_hits(predictions, truth)
    )


def evaluate_images(images: list[StageOneImage], confidence: float) -> list[ImageOutcome]:
    outcomes = []

    for image in images:
        outcomes.append(evaluate_image(image, confidence))

    return outcomes


def build_row(outcomes: list[ImageOutcome], confidence: float) -> dict:
    truth = sum(outcome.truth for outcome in outcomes)
    predicted = sum(outcome.predicted for outcome in outcomes)
    matched = sum(outcome.matched for outcome in outcomes)
    iou_sum = sum(outcome.iou_sum for outcome in outcomes)
    food_hits = sum(outcome.food_hits for outcome in outcomes)
    false_positives = predicted - matched
    false_negatives = truth - matched
    error_total = RQ_ERROR_WEIGHT * (false_positives + false_negatives)
    sq = safe_divide(iou_sum, matched)
    rq = safe_divide(matched, matched + error_total)

    return {
        "confidence": confidence,
        "recall": safe_divide(matched, truth),
        "precision": safe_divide(matched, predicted),
        "pq": sq * rq,
        "sq": sq,
        "rq": rq,
        "merges": sum(outcome.merges for outcome in outcomes),
        "splits": sum(outcome.splits for outcome in outcomes),
        "truth": truth,
        "predicted": predicted,
        "mean_predictions": safe_divide(predicted, len(outcomes)),
        "food_precision": safe_divide(food_hits, predicted)
    }


def sweep_stage_one(
        images: list[StageOneImage],
        thresholds: tuple[float, ...] = SWEEP_THRESHOLDS
    ) -> list[dict]:
    rows = []

    for confidence in thresholds:
        outcomes = evaluate_images(images, confidence)
        rows.append(build_row(outcomes, confidence))

    return rows


def pick_item_low_row(
        rows: list[dict],
        recall_target: float,
        max_mean_predictions: float
    ) -> tuple[dict, bool]:
    affordable = []
    meeting = []

    for row in rows:
        if row["mean_predictions"] > max_mean_predictions:
            continue

        affordable.append(row)

        if row["recall"] >= recall_target:
            meeting.append(row)

    if meeting:
        return max(meeting, key=lambda row: row["confidence"]), True

    if affordable:
        return max(affordable, key=lambda row: (row["recall"], row["confidence"])), False

    return max(rows, key=lambda row: row["confidence"]), False


def pick_item_row(
        rows: list[dict],
        tau_item_low: float,
        food_precision_target: float
    ) -> dict | None:
    for row in sorted(rows, key=lambda row: row["confidence"]):
        if row["confidence"] < tau_item_low:
            continue

        if row["food_precision"] >= food_precision_target:
            return row

    return None


def fit_item_thresholds(
        sweep_rows: list[dict],
        recall_target: float = RECALL_TARGET,
        max_mean_predictions: float = MAX_MEAN_PREDICTIONS,
        food_precision_target: float = FOOD_PRECISION_TARGET
    ) -> dict:
    if not sweep_rows:
        raise ValueError("expected at least one sweep row, found none")

    low_row, is_recall_met = pick_item_low_row(sweep_rows, recall_target, max_mean_predictions)
    tau_item_low = low_row["confidence"]
    item_row = pick_item_row(sweep_rows, tau_item_low, food_precision_target)
    tau_item = UNREACHABLE_TAU_ITEM

    if item_row is not None:
        tau_item = item_row["confidence"]

    return {
        "tau_item_low": tau_item_low,
        "tau_item": tau_item,
        "recall_target_met": is_recall_met,
        "food_precision_target_met": item_row is not None,
        "low_row": low_row,
        "item_row": item_row
    }


def build_counts(outcomes: list[ImageOutcome]) -> dict:
    differences = np.asarray(
        [outcome.predicted - outcome.truth for outcome in outcomes],
        dtype=float
    )
    magnitudes = np.abs(differences)

    return {
        "exact": float((magnitudes == 0).mean()),
        "within_one": float((magnitudes <= WITHIN_ONE_COUNT).mean()),
        "mae": float(magnitudes.mean())
    }


def build_per_source(images: list[StageOneImage], outcomes: list[ImageOutcome]) -> list[dict]:
    totals = {}

    for image, outcome in zip(images, outcomes, strict=True):
        entry = totals.setdefault(image.source_id, dict.fromkeys(SOURCE_FIELDS, 0))
        entry["truth"] += outcome.truth
        entry["matched"] += outcome.matched
        entry["merges"] += outcome.merges
        entry["splits"] += outcome.splits

    records = []

    for source_id in sorted(totals):
        entry = totals[source_id]
        records.append(
            {
                "source_id": source_id,
                "truth": entry["truth"],
                "recall": safe_divide(entry["matched"], entry["truth"]),
                "merges": entry["merges"],
                "splits": entry["splits"]
            }
        )

    return records


def recall_statistic(indices: np.ndarray, matched: np.ndarray, truth: np.ndarray) -> float:
    return safe_divide(float(matched[indices].sum()), float(truth[indices].sum()))


def build_recall_interval(
        images: list[StageOneImage],
        outcomes: list[ImageOutcome]
    ) -> list[float]:
    matched = np.asarray([outcome.matched for outcome in outcomes], dtype=float)
    truth = np.asarray([outcome.truth for outcome in outcomes], dtype=float)
    groups = np.asarray([image.group_id for image in images])
    statistic = partial(recall_statistic, matched=matched, truth=truth)
    low, high = cluster_bootstrap_interval(np.arange(len(images)), groups, statistic)

    return [low, high]


def stage_one_section(
        images: list[StageOneImage],
        tau_item_low: float,
        tau_item: float,
        label_source: str
    ) -> dict:
    low_outcomes = evaluate_images(images, tau_item_low)
    item_outcomes = evaluate_images(images, tau_item)

    return {
        "label_source": label_source,
        "sweep": sweep_stage_one(images),
        "at_tau_item_low": build_row(low_outcomes, tau_item_low),
        "at_tau_item": build_row(item_outcomes, tau_item),
        "counts": build_counts(low_outcomes),
        "mask_ap50": None,
        "per_source": build_per_source(images, low_outcomes),
        "recall_ci95": build_recall_interval(images, low_outcomes)
    }


@dataclass(frozen=True)
class PreparedImage:
    image_id: str
    source_id: str
    group_id: str | int
    truth_ids: list[str]
    truth_class_ids: list[str]
    truth_areas: np.ndarray
    scores: np.ndarray
    areas: np.ndarray
    food_intersections: np.ndarray
    intersections: np.ndarray
    iou: np.ndarray
    logits: np.ndarray


@dataclass(frozen=True)
class CacheLookup:
    truth_positions: dict
    prediction_positions: dict
    pair_positions: dict
    truth_columns: dict
    prediction_columns: dict
    pair_columns: dict
    logits: np.ndarray


def index_rows_by_image(frame) -> dict[str, list[int]]:
    positions = {}

    for position, image_id in enumerate(frame.get_column("image_id").to_list()):
        positions.setdefault(image_id, []).append(position)

    return positions


def read_logit_matrix(predictions) -> np.ndarray:
    if predictions.height == 0:
        return np.zeros((0, 0), dtype=np.float32)

    flat = predictions.get_column("logits").explode(empty_as_null=False).to_numpy()

    return flat.reshape(predictions.height, -1).astype(np.float32)


def build_cache_lookup(cache) -> CacheLookup:
    truth = cache.truth
    predictions = cache.predictions
    pairs = cache.pairs
    truth_columns = {
        "annotation_id": truth.get_column("annotation_id").to_list(),
        "class_id": truth.get_column("class_id").to_list(),
        "area": truth.get_column("area").to_numpy()
    }
    prediction_columns = {
        "pred_index": predictions.get_column("pred_index").to_numpy(),
        "s1_score": predictions.get_column("s1_score").to_numpy(),
        "area": predictions.get_column("area").to_numpy(),
        "food_intersection": predictions.get_column("food_intersection").to_numpy()
    }
    pair_columns = {
        "pred_index": pairs.get_column("pred_index").to_list(),
        "annotation_id": pairs.get_column("annotation_id").to_list(),
        "intersection": pairs.get_column("intersection").to_list()
    }

    return CacheLookup(
        truth_positions=index_rows_by_image(truth),
        prediction_positions=index_rows_by_image(predictions),
        pair_positions=index_rows_by_image(pairs),
        truth_columns=truth_columns,
        prediction_columns=prediction_columns,
        pair_columns=pair_columns,
        logits=read_logit_matrix(predictions)
    )


def order_prediction_positions(image_id: str, lookup: CacheLookup) -> np.ndarray:
    positions = np.asarray(lookup.prediction_positions.get(image_id, []), dtype=np.int64)
    pred_indices = lookup.prediction_columns["pred_index"][positions]
    ordered = positions[np.argsort(pred_indices, kind="stable")]
    expected = np.arange(len(ordered))

    if not np.array_equal(lookup.prediction_columns["pred_index"][ordered], expected):
        raise ValueError(f"expected pred_index 0..{len(ordered) - 1} for image {image_id}")

    return ordered


def fill_intersections(image_id: str, truth_ids: list[str], lookup: CacheLookup) -> np.ndarray:
    prediction_count = len(lookup.prediction_positions.get(image_id, []))
    intersections = np.zeros((prediction_count, len(truth_ids)), dtype=np.float32)
    truth_index = {annotation_id: index for index, annotation_id in enumerate(truth_ids)}

    for position in lookup.pair_positions.get(image_id, []):
        row = lookup.pair_columns["pred_index"][position]
        column = truth_index[lookup.pair_columns["annotation_id"][position]]
        intersections[row, column] = lookup.pair_columns["intersection"][position]

    return intersections


def calculate_cached_iou(
        intersections: np.ndarray,
        prediction_areas: np.ndarray,
        truth_areas: np.ndarray
    ) -> np.ndarray:
    unions = prediction_areas[:, None] + truth_areas[None, :] - intersections

    return intersections / np.maximum(unions, MIN_AREA)


def prepare_image(image_row: dict, lookup: CacheLookup) -> PreparedImage:
    image_id = image_row["image_id"]
    truth_positions = np.asarray(lookup.truth_positions.get(image_id, []), dtype=np.int64)
    truth_ids = [lookup.truth_columns["annotation_id"][index] for index in truth_positions]
    class_ids = [lookup.truth_columns["class_id"][index] for index in truth_positions]
    truth_areas = lookup.truth_columns["area"][truth_positions].astype(np.float32)
    ordered = order_prediction_positions(image_id, lookup)
    columns = lookup.prediction_columns
    areas = columns["area"][ordered].astype(np.float32)
    intersections = fill_intersections(image_id, truth_ids, lookup)

    return PreparedImage(
        image_id=image_id,
        source_id=image_row["source_id"],
        group_id=image_row["group_id"],
        truth_ids=truth_ids,
        truth_class_ids=class_ids,
        truth_areas=truth_areas,
        scores=columns["s1_score"][ordered].astype(np.float64),
        areas=areas,
        food_intersections=columns["food_intersection"][ordered].astype(np.float64),
        intersections=intersections,
        iou=calculate_cached_iou(intersections, areas, truth_areas),
        logits=lookup.logits[ordered]
    )


def prepare_images(cache) -> list[PreparedImage]:
    lookup = build_cache_lookup(cache)

    return [prepare_image(image_row, lookup) for image_row in cache.images.to_dicts()]


def select_kept(image: PreparedImage, confidence: float, max_items: int) -> np.ndarray:
    kept = np.flatnonzero(image.scores >= confidence)
    ranked = kept[np.argsort(-image.scores[kept], kind="stable")]

    return ranked[:max_items]


def count_cached_multiples(
        intersections: np.ndarray,
        prediction_areas: np.ndarray,
        truth_areas: np.ndarray
    ) -> tuple[int, int]:
    safe_prediction_areas = np.maximum(prediction_areas, MIN_AREA)
    safe_truth_areas = np.maximum(truth_areas, MIN_AREA)
    truth_covered = intersections / safe_truth_areas[None, :] >= IOA_THRESHOLD
    prediction_inside = intersections / safe_prediction_areas[:, None] >= IOA_THRESHOLD
    merge_count = int((truth_covered.sum(axis=1) >= MIN_MULTIPLE).sum())
    split_count = int((prediction_inside.sum(axis=0) >= MIN_MULTIPLE).sum())

    return merge_count, split_count


def count_cached_food_hits(image: PreparedImage, kept: np.ndarray) -> int:
    areas = np.maximum(image.areas[kept].astype(np.float64), MIN_AREA)
    inside = image.food_intersections[kept] / areas

    return int((inside >= IOA_THRESHOLD).sum())


def evaluate_prepared(image: PreparedImage, confidence: float, max_items: int) -> ImageOutcome:
    kept = select_kept(image, confidence, max_items)
    truth_count = len(image.truth_ids)
    matches = []
    merge_count = 0
    split_count = 0

    if len(kept) > 0 and truth_count > 0:
        matches, _, _ = greedy_match(image.iou[kept])
        merge_count, split_count = count_cached_multiples(
            image.intersections[kept],
            image.areas[kept],
            image.truth_areas
        )

    iou_sum = sum(score for _, _, score in matches)

    return ImageOutcome(
        truth=truth_count,
        predicted=len(kept),
        matched=len(matches),
        iou_sum=float(iou_sum),
        merges=merge_count,
        splits=split_count,
        food_hits=count_cached_food_hits(image, kept)
    )


def evaluate_prepared_images(
        images: list[PreparedImage],
        confidence: float,
        max_items: int
    ) -> list[ImageOutcome]:
    return [evaluate_prepared(image, confidence, max_items) for image in images]


def sweep_prepared(
        images: list[PreparedImage],
        thresholds: tuple[float, ...],
        max_items: int
    ) -> list[dict]:
    rows = []

    for confidence in thresholds:
        outcomes = evaluate_prepared_images(images, confidence, max_items)
        rows.append(build_row(outcomes, confidence))

    return rows


def sweep_from_cache(
        cache,
        thresholds: tuple[float, ...] = SWEEP_THRESHOLDS,
        *,
        max_items: int = MAX_ITEMS
    ) -> list[dict]:
    return sweep_prepared(prepare_images(cache), thresholds, max_items)


def stage_one_section_from_cache(
        cache,
        tau_item_low: float,
        tau_item: float,
        label_source: str
    ) -> dict:
    images = prepare_images(cache)
    low_outcomes = evaluate_prepared_images(images, tau_item_low, MAX_ITEMS)
    item_outcomes = evaluate_prepared_images(images, tau_item, MAX_ITEMS)

    return {
        "label_source": label_source,
        "sweep": sweep_prepared(images, SWEEP_THRESHOLDS, MAX_ITEMS),
        "at_tau_item_low": build_row(low_outcomes, tau_item_low),
        "at_tau_item": build_row(item_outcomes, tau_item),
        "counts": build_counts(low_outcomes),
        "mask_ap50": None,
        "per_source": build_per_source(images, low_outcomes),
        "recall_ci95": build_recall_interval(images, low_outcomes)
    }
