from collections import Counter
from dataclasses import dataclass
from functools import partial

import numpy as np
import polars as pl

from caloreye.contracts import (
    CLASS_NOT_FOOD,
    ITEM_CONFIRM_RIGHT,
    ITEM_CONFIRM_WRONG,
    ITEM_HIDDEN,
    ITEM_MISSED,
    ITEM_NAMED_RIGHT,
    ITEM_NAMED_WRONG,
    ITEM_SEARCH,
    ITEM_STATES,
    PRED_MATCH_IOU,
    PRED_UNMATCHED_MAX_OVERLAP,
    PREDICTION_FP_HIDDEN,
    PREDICTION_FP_SHOWN,
    PREFILL_PRECISION_TARGET,
    REPORT_UNKNOWN_SHARES,
    STATE_CONFIRM,
    STATE_HIDE,
    STATE_PREFILL,
    Decision,
    LabelSpace,
    Policy,
)
from caloreye.evalx.bootstrap import cluster_bootstrap_interval
from caloreye.evalx.match import greedy_match
from caloreye.evalx.metrics import safe_divide
from caloreye.evalx.stage1 import PreparedImage, prepare_images, select_kept
from caloreye.labelspace import class_id_for_source
from caloreye.policy import apply_temperature, decide

PREDICTION_AMBIGUOUS = "ambiguous"
PREDICTION_STATES = (PREDICTION_FP_SHOWN, PREDICTION_FP_HIDDEN, PREDICTION_AMBIGUOUS)
BISECTION_STEPS = 40
MIN_AREA = 1.0


@dataclass(frozen=True)
class SectionOptions:
    temperature: float
    label_source: str
    slice_name: str


@dataclass(frozen=True)
class ImageAssignment:
    kept: np.ndarray
    decisions: list[Decision]
    top_class_ids: list[str]
    truth_by_position: dict[int, int]
    position_by_truth: dict[int, int]


@dataclass(frozen=True)
class ShareCounts:
    known_matched: int
    unknown_matched: int
    known_right: int
    known_prefilled: int
    unknown_prefilled: int
    stray_prefilled: int


def read_section_options(options: dict) -> SectionOptions:
    allowed = SectionOptions.__dataclass_fields__.keys()
    unknown = sorted(set(options) - set(allowed))
    missing = sorted(set(allowed) - set(options))

    if unknown or missing:
        raise TypeError(
            f"expected options {sorted(allowed)}, found unknown {unknown}, missing {missing}"
        )

    return SectionOptions(**options)


def list_known_class_ids(label_space: LabelSpace) -> set[str]:
    known = set()

    for index, label_class in enumerate(label_space.classes):
        if index != label_space.not_food_index:
            known.add(label_class.class_id)

    return known - set(label_space.heldout_class_ids)


def check_logit_width(image: PreparedImage, label_space: LabelSpace) -> None:
    if len(image.scores) == 0:
        return

    expected = len(label_space.classes)

    if image.logits.shape[1] != expected:
        raise ValueError(
            f"expected {expected} logits per prediction for image {image.image_id}, "
            f"found {image.logits.shape[1]}"
        )


def match_kept(image: PreparedImage, kept: np.ndarray) -> dict[int, int]:
    if len(kept) == 0 or len(image.truth_ids) == 0:
        return {}

    matches, _, _ = greedy_match(image.iou[kept], PRED_MATCH_IOU)

    return {prediction: truth for prediction, truth, _ in matches}


def assign_image(
        image: PreparedImage,
        label_space: LabelSpace,
        policy: Policy,
        temperature: float
    ) -> ImageAssignment:
    check_logit_width(image, label_space)
    kept = select_kept(image, policy.tau_item_low, policy.max_items)
    decisions = []
    top_class_ids = []

    if len(kept) > 0:
        probabilities = apply_temperature(image.logits[kept], temperature)

        for position, index in enumerate(kept):
            row = probabilities[position]
            decisions.append(decide(float(image.scores[index]), row, label_space, policy))
            top_class_ids.append(label_space.classes[int(np.argmax(row))].class_id)

    truth_by_position = match_kept(image, kept)
    position_by_truth = {truth: position for position, truth in truth_by_position.items()}

    return ImageAssignment(kept, decisions, top_class_ids, truth_by_position, position_by_truth)


def classify_matched(decision: Decision, truth_class: str, is_known: bool) -> str:
    if decision.state == STATE_HIDE:
        return ITEM_HIDDEN

    if decision.state == STATE_PREFILL:
        if is_known and decision.class_id == truth_class:
            return ITEM_NAMED_RIGHT

        return ITEM_NAMED_WRONG

    if decision.state == STATE_CONFIRM:
        if is_known and truth_class in decision.chips:
            return ITEM_CONFIRM_RIGHT

        return ITEM_CONFIRM_WRONG

    return ITEM_SEARCH


def is_ambiguous(image: PreparedImage, index: int) -> bool:
    area = max(float(image.areas[index]), MIN_AREA)
    overlap = float(image.food_intersections[index]) / area

    return overlap >= PRED_UNMATCHED_MAX_OVERLAP


def classify_unmatched(image: PreparedImage, index: int, decision: Decision) -> str:
    if is_ambiguous(image, index):
        return PREDICTION_AMBIGUOUS

    if decision.state == STATE_HIDE:
        return PREDICTION_FP_HIDDEN

    return PREDICTION_FP_SHOWN


def build_state_schemas(group_type) -> dict[str, dict]:
    return {
        "truth": {
            "image_id": pl.String,
            "annotation_id": pl.String,
            "group_id": group_type,
            "class_id": pl.String,
            "is_known": pl.Boolean,
            "state": pl.String,
            "pred_index": pl.Int32,
            "s1_score": pl.Float64,
            "decision": pl.String,
            "top_class_id": pl.String
        },
        "predictions": {
            "image_id": pl.String,
            "group_id": group_type,
            "pred_index": pl.Int32,
            "s1_score": pl.Float64,
            "state": pl.String,
            "decision": pl.String,
            "decision_class_id": pl.String,
            "top_class_id": pl.String,
            "annotation_id": pl.String
        }
    }


def build_prediction_row(
        image: PreparedImage,
        assignment: ImageAssignment,
        position: int,
        state: str
    ) -> dict:
    index = int(assignment.kept[position])
    decision = assignment.decisions[position]
    truth_index = assignment.truth_by_position.get(position)
    annotation_id = None

    if truth_index is not None:
        annotation_id = image.truth_ids[truth_index]

    return {
        "image_id": image.image_id,
        "group_id": image.group_id,
        "pred_index": index,
        "s1_score": float(image.scores[index]),
        "state": state,
        "decision": decision.state,
        "decision_class_id": decision.class_id,
        "top_class_id": assignment.top_class_ids[position],
        "annotation_id": annotation_id
    }


def build_missed_row(
        image: PreparedImage,
        truth_index: int,
        truth_class: str,
        is_known: bool
    ) -> dict:
    return {
        "image_id": image.image_id,
        "annotation_id": image.truth_ids[truth_index],
        "group_id": image.group_id,
        "class_id": truth_class,
        "is_known": is_known,
        "state": ITEM_MISSED,
        "pred_index": None,
        "s1_score": None,
        "decision": None,
        "top_class_id": None
    }


def fill_matched_row(
        row: dict,
        image: PreparedImage,
        assignment: ImageAssignment,
        position: int
    ) -> None:
    decision = assignment.decisions[position]
    index = int(assignment.kept[position])
    row["state"] = classify_matched(decision, row["class_id"], row["is_known"])
    row["pred_index"] = index
    row["s1_score"] = float(image.scores[index])
    row["decision"] = decision.state
    row["top_class_id"] = assignment.top_class_ids[position]


def assign_image_states(
        image: PreparedImage,
        label_space: LabelSpace,
        assignment: ImageAssignment
    ) -> tuple[list[dict], list[dict]]:
    known_ids = list_known_class_ids(label_space)
    truth_rows = []
    prediction_rows = []
    states_by_position = {}

    for truth_index in range(len(image.truth_ids)):
        truth_class = class_id_for_source(label_space, image.truth_class_ids[truth_index])
        row = build_missed_row(image, truth_index, truth_class, truth_class in known_ids)
        position = assignment.position_by_truth.get(truth_index)

        if position is not None:
            fill_matched_row(row, image, assignment, position)
            states_by_position[position] = row["state"]

        truth_rows.append(row)

    for position, index in enumerate(assignment.kept):
        state = states_by_position.get(position)

        if state is None:
            state = classify_unmatched(image, int(index), assignment.decisions[position])

        prediction_rows.append(build_prediction_row(image, assignment, position, state))

    return truth_rows, prediction_rows


def assign_states(
        cache,
        label_space: LabelSpace,
        policy: Policy,
        *,
        temperature: float
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
    schemas = build_state_schemas(cache.images.schema["group_id"])
    truth_rows = []
    prediction_rows = []

    for image in prepare_images(cache):
        assignment = assign_image(image, label_space, policy, temperature)
        image_truth, image_predictions = assign_image_states(image, label_space, assignment)
        truth_rows.extend(image_truth)
        prediction_rows.extend(image_predictions)

    truth_states = pl.DataFrame(truth_rows, schema=schemas["truth"])
    prediction_states = pl.DataFrame(prediction_rows, schema=schemas["predictions"])

    return truth_states, prediction_states


def policy_records(
        cache,
        label_space: LabelSpace,
        *,
        temperature: float,
        tau_item_low: float,
        max_items: int
    ) -> list[dict]:
    records = []

    for image in prepare_images(cache):
        check_logit_width(image, label_space)
        kept = select_kept(image, tau_item_low, max_items)

        if len(kept) == 0:
            continue

        probabilities = apply_temperature(image.logits[kept], temperature)
        truth_by_position = match_kept(image, kept)

        for position, index in enumerate(kept):
            truth_label = CLASS_NOT_FOOD

            if position in truth_by_position:
                truth_class = image.truth_class_ids[truth_by_position[position]]
                truth_label = class_id_for_source(label_space, truth_class)
            elif is_ambiguous(image, int(index)):
                truth_label = PREDICTION_AMBIGUOUS

            records.append(
                {
                    "s1": float(image.scores[index]),
                    "probabilities": probabilities[position].tolist(),
                    "truth": truth_label,
                    "group": image.group_id
                }
            )

    return records


def count_states(truth_states: pl.DataFrame) -> dict[str, int]:
    counts = Counter(truth_states.get_column("state").to_list())

    return {state: counts.get(state, 0) for state in ITEM_STATES}


def count_prediction_states(prediction_states: pl.DataFrame) -> dict[str, int]:
    counts = Counter(prediction_states.get_column("state").to_list())

    return {state: counts.get(state, 0) for state in PREDICTION_STATES}


def ratio_statistic(indices: np.ndarray, numerator: np.ndarray, denominator: np.ndarray) -> float:
    return safe_divide(float(numerator[indices].sum()), float(denominator[indices].sum()))


def ratio_interval(
        numerator: np.ndarray,
        denominator: np.ndarray,
        groups: list
    ) -> list[float] | None:
    if len(numerator) == 0 or float(denominator.sum()) == 0.0:
        return None

    statistic = partial(ratio_statistic, numerator=numerator, denominator=denominator)
    low, high = cluster_bootstrap_interval(np.arange(len(numerator)), np.asarray(groups), statistic)

    return [low, high]


def recall_metrics(truth_states: pl.DataFrame, tau_item: float) -> dict:
    matched = truth_states.filter(pl.col("state") != ITEM_MISSED)
    at_item = matched.filter(pl.col("s1_score") >= tau_item)
    known = matched.filter(pl.col("is_known"))
    top_correct = known.filter(pl.col("top_class_id") == pl.col("class_id"))

    return {
        "item_recall_tau_item_low": safe_divide(matched.height, truth_states.height),
        "item_recall_tau_item": safe_divide(at_item.height, truth_states.height),
        "top1_matched": safe_divide(top_correct.height, known.height)
    }


def list_stray_prefills(prediction_states: pl.DataFrame) -> pl.DataFrame:
    is_unmatched = pl.col("state").is_in([PREDICTION_FP_SHOWN, PREDICTION_AMBIGUOUS])

    return prediction_states.filter(is_unmatched & (pl.col("decision") == STATE_PREFILL))


def prefill_metrics(truth_states: pl.DataFrame, prediction_states: pl.DataFrame) -> dict:
    matched = truth_states.filter(pl.col("state") != ITEM_MISSED)
    matched_right = (matched.get_column("state") == ITEM_NAMED_RIGHT).to_numpy().astype(float)
    matched_prefilled = (matched.get_column("decision") == STATE_PREFILL).to_numpy().astype(float)
    known_matched = matched.filter(pl.col("is_known"))
    known_prefilled = known_matched.filter(pl.col("decision") == STATE_PREFILL)
    stray = list_stray_prefills(prediction_states)
    right = np.concatenate([matched_right, np.zeros(stray.height)])
    prefilled = np.concatenate([matched_prefilled, np.ones(stray.height)])
    groups = matched.get_column("group_id").to_list()
    groups.extend(stray.get_column("group_id").to_list())
    precision = None

    if prefilled.sum() > 0:
        precision = float(right.sum() / prefilled.sum())

    return {
        "prefill_precision": precision,
        "prefill_precision_ci95": ratio_interval(right, prefilled, groups),
        "prefill_coverage": safe_divide(known_prefilled.height, known_matched.height),
        "n_prefilled": int(prefilled.sum()),
        "prefill_on_false_positive": stray.filter(pl.col("state") == PREDICTION_FP_SHOWN).height,
        "prefill_on_ambiguous": stray.filter(pl.col("state") == PREDICTION_AMBIGUOUS).height
    }


def hide_metrics(truth_states: pl.DataFrame, prediction_states: pl.DataFrame) -> dict:
    hidden_items = truth_states.filter(pl.col("state") == ITEM_HIDDEN)
    hidden_predictions = prediction_states.filter(pl.col("state") == PREDICTION_FP_HIDDEN)
    correct = np.concatenate(
        [np.zeros(hidden_items.height), np.ones(hidden_predictions.height)]
    )
    groups = hidden_items.get_column("group_id").to_list()
    groups.extend(hidden_predictions.get_column("group_id").to_list())
    precision = None

    if len(correct) > 0:
        precision = float(correct.mean())

    return {
        "hide_precision": precision,
        "hide_precision_ci95": ratio_interval(correct, np.ones(len(correct)), groups),
        "hidden_real_item_rate": safe_divide(hidden_items.height, truth_states.height),
        "n_hide_decisions": len(correct)
    }


def count_share_inputs(truth_states: pl.DataFrame, prediction_states: pl.DataFrame) -> ShareCounts:
    matched = truth_states.filter(pl.col("state") != ITEM_MISSED)
    known = matched.filter(pl.col("is_known"))
    unknown = matched.filter(~pl.col("is_known"))
    is_prefill = pl.col("decision") == STATE_PREFILL

    return ShareCounts(
        known_matched=known.height,
        unknown_matched=unknown.height,
        known_right=known.filter(pl.col("state") == ITEM_NAMED_RIGHT).height,
        known_prefilled=known.filter(is_prefill).height,
        unknown_prefilled=unknown.filter(is_prefill).height,
        stray_prefilled=list_stray_prefills(prediction_states).height
    )


def precision_at_share(counts: ShareCounts, share: float) -> float | None:
    if counts.known_matched == 0 or counts.unknown_matched == 0:
        return None

    known_weight = (1.0 - share) / counts.known_matched
    unknown_weight = share / counts.unknown_matched
    numerator = known_weight * counts.known_right
    denominator = known_weight * counts.known_prefilled
    denominator += unknown_weight * counts.unknown_prefilled
    denominator += known_weight * counts.stray_prefilled

    if denominator <= 0.0:
        return None

    return numerator / denominator


def find_break_even_share(counts: ShareCounts, target: float) -> float | None:
    at_zero = precision_at_share(counts, 0.0)

    if at_zero is None:
        return None

    if at_zero < target:
        return 0.0

    if precision_at_share(counts, 1.0) is None:
        return None

    low = 0.0
    high = 1.0
    steps_left = BISECTION_STEPS

    while steps_left > 0:
        middle = (low + high) / 2.0
        value = precision_at_share(counts, middle)
        steps_left -= 1

        if value is None or value < target:
            high = middle
        else:
            low = middle

    return high


def share_metrics(truth_states: pl.DataFrame, prediction_states: pl.DataFrame) -> dict:
    counts = count_share_inputs(truth_states, prediction_states)
    by_share = {}

    for share in REPORT_UNKNOWN_SHARES:
        by_share[str(share)] = precision_at_share(counts, share)

    return {
        "prefill_precision_at_unknown_share": by_share,
        "break_even_unknown_share": find_break_even_share(counts, PREFILL_PRECISION_TARGET),
        "unknown_items": int(truth_states.filter(~pl.col("is_known")).height)
    }


def end_to_end_section(
        cache,
        label_space: LabelSpace,
        policy: Policy,
        **options
    ) -> dict:
    settings = read_section_options(options)
    truth_states, prediction_states = assign_states(
        cache,
        label_space,
        policy,
        temperature=settings.temperature
    )
    section = {
        "slice": settings.slice_name,
        "label_source": settings.label_source,
        "truth_items": truth_states.height,
        "states": count_states(truth_states),
        "prediction_states": count_prediction_states(prediction_states)
    }
    section.update(recall_metrics(truth_states, policy.tau_item))
    section.update(prefill_metrics(truth_states, prediction_states))
    section.update(hide_metrics(truth_states, prediction_states))
    section.update(share_metrics(truth_states, prediction_states))

    return section
