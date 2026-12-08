from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from caloreye.contracts import LabelSpace
from caloreye.evalx.bootstrap import cluster_bootstrap_interval
from caloreye.evalx.metrics import ECE_BIN_COUNT, per_class_report, safe_divide

UNSEEN_LABEL = -1
SCORE_MSP_ADMITTED = "msp_admitted"
ACCEPT_COVERAGE = 0.95
QUANTILE_METHOD = "higher"


@dataclass(frozen=True)
class StageTwoItems:
    logits: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    source_ids: np.ndarray
    temperature: float
    label_space: LabelSpace


@dataclass(frozen=True)
class KnownScores:
    labels: np.ndarray
    groups: np.ndarray
    predictions: np.ndarray
    correct: np.ndarray
    family_correct: np.ndarray
    dish_confidence: np.ndarray
    group_confidence: np.ndarray


def compute_probabilities(items: StageTwoItems) -> np.ndarray:
    scaled = np.asarray(items.logits, dtype=float) / items.temperature
    shifted = np.exp(scaled - scaled.max(axis=1, keepdims=True))

    return shifted / shifted.sum(axis=1, keepdims=True)


def select_items(items: StageTwoItems, mask: np.ndarray) -> StageTwoItems:
    return replace(
        items,
        logits=np.asarray(items.logits)[mask],
        labels=np.asarray(items.labels)[mask],
        groups=np.asarray(items.groups)[mask],
        source_ids=np.asarray(items.source_ids)[mask]
    )


def select_known_items(items: StageTwoItems) -> StageTwoItems:
    return select_items(items, np.asarray(items.labels) != UNSEEN_LABEL)


def list_admitted_indices(label_space: LabelSpace) -> np.ndarray:
    indices = []

    for label_class in label_space.classes:
        if label_class.admitted and label_class.s2_index != label_space.not_food_index:
            indices.append(label_class.s2_index)

    if not indices:
        raise ValueError("expected at least one admitted class in the label space, found none")

    return np.asarray(indices, dtype=int)


def build_confusion(labels: np.ndarray, predictions: np.ndarray, class_count: int) -> np.ndarray:
    flat = labels * class_count + predictions
    counts = np.bincount(flat, minlength=class_count * class_count)

    return counts.reshape(class_count, class_count)


def compute_macro_f1(matrix: np.ndarray) -> float:
    true_positives = np.diag(matrix).astype(float)
    supports = matrix.sum(axis=1).astype(float)
    predicted_totals = matrix.sum(axis=0).astype(float)
    scores = []

    for index in np.flatnonzero(supports > 0):
        precision = safe_divide(true_positives[index], predicted_totals[index])
        recall = safe_divide(true_positives[index], supports[index])
        scores.append(safe_divide(2 * precision * recall, precision + recall))

    return float(np.mean(scores))


def top1_statistic(indices: np.ndarray, correct: np.ndarray) -> float:
    return float(correct[indices].mean())


def macro_f1_statistic(
        indices: np.ndarray,
        labels: np.ndarray,
        predictions: np.ndarray,
        class_count: int
    ) -> float:
    matrix = build_confusion(labels[indices], predictions[indices], class_count)

    return compute_macro_f1(matrix)


def compute_calibration_error(confidences: np.ndarray, correct: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, ECE_BIN_COUNT + 1)
    error = 0.0

    for index in range(ECE_BIN_COUNT):
        in_bin = (confidences > edges[index]) & (confidences <= edges[index + 1])

        if not in_bin.any():
            continue

        gap = abs(float(correct[in_bin].mean()) - float(confidences[in_bin].mean()))
        error += float(in_bin.mean()) * gap

    return error


def calibration_statistic(
        indices: np.ndarray,
        confidences: np.ndarray,
        correct: np.ndarray
    ) -> float:
    return compute_calibration_error(confidences[indices], correct[indices])


def build_family_lookup(label_space: LabelSpace) -> tuple[np.ndarray, np.ndarray]:
    group_ids = sorted({label_class.group_id for label_class in label_space.classes})
    position = {group_id: index for index, group_id in enumerate(group_ids)}
    class_count = len(label_space.classes)
    family_of_class = np.zeros(class_count, dtype=int)
    membership = np.zeros((class_count, len(group_ids)))

    for label_class in label_space.classes:
        family_index = position[label_class.group_id]
        family_of_class[label_class.s2_index] = family_index
        membership[label_class.s2_index, family_index] = 1.0

    return family_of_class, membership


def compute_group_confidence(
        probabilities: np.ndarray,
        predictions: np.ndarray,
        label_space: LabelSpace
    ) -> np.ndarray:
    family_of_class, membership = build_family_lookup(label_space)
    family_probabilities = probabilities @ membership
    predicted_families = family_of_class[predictions]
    rows = np.arange(len(predictions))

    return family_probabilities[rows, predicted_families]


def build_per_class(matrix: np.ndarray, label_space: LabelSpace) -> list[dict]:
    class_ids = [label_class.class_id for label_class in label_space.classes]
    report = per_class_report(matrix, class_ids)
    records = []

    for entry in report:
        record = dict(entry)
        record["class_id"] = record.pop("class")
        records.append(record)

    return records


def build_confusion_admitted(
        matrix: np.ndarray,
        label_space: LabelSpace
    ) -> tuple[list[list[int]], list[str]]:
    admitted = list_admitted_indices(label_space)
    rest = np.setdiff1d(np.arange(matrix.shape[1]), admitted)
    rows = matrix[admitted]
    other = rows[:, rest].sum(axis=1, keepdims=True)
    table = np.concatenate([rows[:, admitted], other], axis=1)
    class_ids = [label_space.classes[index].class_id for index in admitted]

    return table.astype(int).tolist(), class_ids


def interval_of(count: int, groups: np.ndarray, statistic) -> list[float]:
    low, high = cluster_bootstrap_interval(np.arange(count), groups, statistic)

    return [low, high]


def build_scores(known: StageTwoItems) -> KnownScores:
    label_space = known.label_space
    labels = np.asarray(known.labels, dtype=int)
    probabilities = compute_probabilities(known)
    predictions = probabilities.argmax(axis=1)
    family_of_class, _ = build_family_lookup(label_space)

    return KnownScores(
        labels=labels,
        groups=np.asarray(known.groups),
        predictions=predictions,
        correct=predictions == labels,
        family_correct=family_of_class[predictions] == family_of_class[labels],
        dish_confidence=probabilities.max(axis=1),
        group_confidence=compute_group_confidence(probabilities, predictions, label_space)
    )


def build_intervals(scores: KnownScores, class_count: int) -> dict:
    count = len(scores.labels)
    top1 = partial(top1_statistic, correct=scores.correct)
    macro = partial(
        macro_f1_statistic,
        labels=scores.labels,
        predictions=scores.predictions,
        class_count=class_count
    )
    calibration = partial(
        calibration_statistic,
        confidences=scores.dish_confidence,
        correct=scores.correct
    )

    return {
        "top1_ci95": interval_of(count, scores.groups, top1),
        "macro_f1_ci95": interval_of(count, scores.groups, macro),
        "ece_ci95": interval_of(count, scores.groups, calibration)
    }


def stage_two_section(items: StageTwoItems) -> dict:
    known = select_known_items(items)

    if len(known.labels) == 0:
        raise ValueError("expected at least one item with a known label, found none")

    label_space = known.label_space
    class_count = len(label_space.classes)
    scores = build_scores(known)
    matrix = build_confusion(scores.labels, scores.predictions, class_count)
    confusion_admitted, admitted_ids = build_confusion_admitted(matrix, label_space)
    intervals = build_intervals(scores, class_count)

    return {
        "n_items": len(scores.labels),
        "n_groups": len(np.unique(scores.groups)),
        "top1": float(scores.correct.mean()),
        "top1_ci95": intervals["top1_ci95"],
        "macro_f1": compute_macro_f1(matrix),
        "macro_f1_ci95": intervals["macro_f1_ci95"],
        "per_class": build_per_class(matrix, label_space),
        "confusion_admitted": confusion_admitted,
        "confusion_admitted_class_ids": admitted_ids,
        "family_top1": float(scores.family_correct.mean()),
        "ece_dish": compute_calibration_error(scores.dish_confidence, scores.correct),
        "ece_group": compute_calibration_error(scores.group_confidence, scores.family_correct),
        "ece_ci95": intervals["ece_ci95"]
    }


def compute_unknown_scores(items: StageTwoItems, admitted: np.ndarray) -> np.ndarray:
    probabilities = compute_probabilities(items)

    return 1.0 - probabilities[:, admitted].max(axis=1)


def compute_auroc(unknown_scores: np.ndarray, known_scores: np.ndarray) -> float:
    pooled = np.sort(np.concatenate([unknown_scores, known_scores]))
    lower = np.searchsorted(pooled, unknown_scores, side="left")
    upper = np.searchsorted(pooled, unknown_scores, side="right")
    ranks = (lower + upper + 1) / 2
    unknown_count = len(unknown_scores)
    known_count = len(known_scores)
    statistic = ranks.sum() - unknown_count * (unknown_count + 1) / 2

    return float(statistic / (unknown_count * known_count))


def compute_fpr_at_coverage(unknown_scores: np.ndarray, known_scores: np.ndarray) -> float:
    threshold = np.quantile(known_scores, ACCEPT_COVERAGE, method=QUANTILE_METHOD)

    return float((unknown_scores <= threshold).mean())


def count_at_least(sorted_values: np.ndarray, threshold: float) -> np.ndarray:
    return len(sorted_values) - np.searchsorted(sorted_values, threshold, side="left")


def compute_oscr(
        known_confidence: np.ndarray,
        known_correct: np.ndarray,
        unknown_confidence: np.ndarray
    ) -> float:
    pooled = np.concatenate([known_confidence, unknown_confidence])
    thresholds = np.unique(pooled)[::-1]
    correct_sorted = np.sort(known_confidence[known_correct])
    unknown_sorted = np.sort(unknown_confidence)
    correct_rate = count_at_least(correct_sorted, thresholds) / len(known_confidence)
    false_rate = count_at_least(unknown_sorted, thresholds) / len(unknown_confidence)
    correct_curve = np.concatenate([[0.0], correct_rate])
    false_curve = np.concatenate([[0.0], false_rate])
    widths = np.diff(false_curve)
    heights = (correct_curve[1:] + correct_curve[:-1]) / 2

    return float((widths * heights).sum())


def compute_false_accept(
        items: StageTwoItems,
        admitted: np.ndarray,
        tau_dish: float | None
    ) -> float | None:
    if tau_dish is None:
        return None

    probabilities = compute_probabilities(items)
    predictions = probabilities.argmax(axis=1)
    is_admitted = np.isin(predictions, admitted)
    is_confident = probabilities.max(axis=1) >= tau_dish

    return float((is_admitted & is_confident).mean())


def build_unknown_entry(
        known: StageTwoItems,
        unknown: StageTwoItems,
        admitted: np.ndarray,
        tau_dish: float | None
    ) -> dict:
    known_scores = compute_unknown_scores(known, admitted)
    unknown_scores = compute_unknown_scores(unknown, admitted)
    known_predictions = compute_probabilities(known).argmax(axis=1)
    known_correct = known_predictions == np.asarray(known.labels)

    return {
        "count": len(unknown_scores),
        "auroc": compute_auroc(unknown_scores, known_scores),
        "fpr_at_95": compute_fpr_at_coverage(unknown_scores, known_scores),
        "false_accept_at_tau": compute_false_accept(unknown, admitted, tau_dish),
        "oscr": compute_oscr(1.0 - known_scores, known_correct, 1.0 - unknown_scores)
    }


def build_slice_entry(
        known: StageTwoItems,
        unknown: StageTwoItems,
        admitted: np.ndarray,
        tau_dish: float | None
    ) -> dict:
    if len(unknown.labels) == 0:
        return {
            "count": 0,
            "auroc": None,
            "fpr_at_95": None,
            "false_accept_at_tau": None,
            "oscr": None
        }

    return build_unknown_entry(known, unknown, admitted, tau_dish)


def select_known_admitted_items(items: StageTwoItems, admitted: np.ndarray) -> StageTwoItems:
    labels = np.asarray(items.labels)

    return select_items(items, np.isin(labels, admitted))


def unknown_section(
        known_items: StageTwoItems,
        unknown_items_by_slice: dict[str, StageTwoItems],
        score: str = SCORE_MSP_ADMITTED,
        *,
        tau_dish: float | None = None
    ) -> dict:
    if score != SCORE_MSP_ADMITTED:
        raise ValueError(f"expected score {SCORE_MSP_ADMITTED}, found {score}")

    admitted = list_admitted_indices(known_items.label_space)
    known = select_known_admitted_items(known_items, admitted)

    if len(known.labels) == 0:
        raise ValueError("expected at least one known item of an admitted class, found none")

    section = {}

    for slice_name, unknown in unknown_items_by_slice.items():
        section[slice_name] = build_slice_entry(known, unknown, admitted, tau_dish)

    return section
