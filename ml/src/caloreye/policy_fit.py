import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from caloreye.contracts import MAX_ITEMS, LabelSpace, Policy
from caloreye.evalx.e2e import list_known_class_ids, match_kept, policy_records
from caloreye.evalx.pipeline import load_cache
from caloreye.evalx.stage1 import (
    fit_item_thresholds,
    prepare_images,
    select_kept,
    sweep_from_cache,
)
from caloreye.evalx.stage2 import compute_calibration_error
from caloreye.labelspace import class_id_for_source, read_label_space
from caloreye.policy import apply_temperature, fit_policy, policy_to_json

MIN_POOL_PREFILLED = 280
LOG_TEMPERATURE_LOW = -3.0
LOG_TEMPERATURE_HIGH = 3.0
LOGIT_SANITY_LIMIT = 1000.0
SEARCH_STEPS = 80
GOLDEN_RATIO = 0.6180339887498949
SPLIT_POOLED = "calib+val"
JSON_INDENT = 2


@dataclass(frozen=True)
class BundleFitOptions:
    prior_weights: dict | None = None
    val_cache: object = None


@dataclass(frozen=True)
class MatchedKnown:
    logits: np.ndarray
    labels: np.ndarray


def read_fit_options(options: dict) -> BundleFitOptions:
    allowed = BundleFitOptions.__dataclass_fields__.keys()
    unknown = sorted(set(options) - set(allowed))

    if unknown:
        raise TypeError(f"expected options {sorted(allowed)}, found unknown {unknown}")

    return BundleFitOptions(**options)


def collect_matched_known(
        cache,
        label_space: LabelSpace,
        tau_item_low: float,
        max_items: int
    ) -> MatchedKnown:
    known_ids = list_known_class_ids(label_space)
    index_by_class = {label_class.class_id: label_class.s2_index for label_class in label_space.classes}
    logit_rows = []
    label_rows = []

    for image in prepare_images(cache):
        kept = select_kept(image, tau_item_low, max_items)

        if len(kept) == 0:
            continue

        for position, truth_index in match_kept(image, kept).items():
            truth_class = class_id_for_source(label_space, image.truth_class_ids[truth_index])

            if truth_class not in known_ids:
                continue

            logit_rows.append(image.logits[kept[position]])
            label_rows.append(index_by_class[truth_class])

    if not label_rows:
        raise ValueError("expected at least one matched known item in the calib cache, found none")

    return MatchedKnown(np.stack(logit_rows).astype(float), np.asarray(label_rows, dtype=int))


def balanced_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels)

    return 1.0 / counts[labels]


def weighted_nll(matched: MatchedKnown, weights: np.ndarray, temperature: float) -> float:
    scaled = matched.logits / temperature
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    log_norm = np.log(np.exp(shifted).sum(axis=1))
    picked = shifted[np.arange(len(matched.labels)), matched.labels]
    losses = log_norm - picked

    return float((weights * losses).sum() / weights.sum())


def search_temperature(matched: MatchedKnown, weights: np.ndarray) -> float:
    low = LOG_TEMPERATURE_LOW
    high = LOG_TEMPERATURE_HIGH
    steps_left = SEARCH_STEPS

    while steps_left > 0:
        left = high - GOLDEN_RATIO * (high - low)
        right = low + GOLDEN_RATIO * (high - low)
        left_loss = weighted_nll(matched, weights, float(np.exp(left)))
        right_loss = weighted_nll(matched, weights, float(np.exp(right)))
        steps_left -= 1

        if left_loss < right_loss:
            high = right
        else:
            low = left

    return float(np.exp((low + high) / 2.0))


def measure_calibration(matched: MatchedKnown, weights: np.ndarray, temperature: float) -> dict:
    probabilities = apply_temperature(matched.logits, temperature)
    correct = probabilities.argmax(axis=1) == matched.labels

    return {
        "nll": weighted_nll(matched, weights, temperature),
        "ece": float(compute_calibration_error(probabilities.max(axis=1), correct))
    }


def drop_extreme_logits(matched: MatchedKnown) -> tuple[MatchedKnown, int]:
    is_sane = np.abs(matched.logits).max(axis=1) <= LOGIT_SANITY_LIMIT
    excluded = int((~is_sane).sum())

    return MatchedKnown(matched.logits[is_sane], matched.labels[is_sane]), excluded

def fit_cache_temperature(matched: MatchedKnown) -> tuple[float, dict]:
    matched, excluded = drop_extreme_logits(matched)
    weights = balanced_weights(matched.labels)
    temperature = search_temperature(matched, weights)
    before = measure_calibration(matched, weights, 1.0)
    after = measure_calibration(matched, weights, temperature)
    report = {
        "temperature": temperature,
        "n_items": len(matched.labels),
        "n_excluded_extreme_logits": excluded,
        "logit_sanity_limit": LOGIT_SANITY_LIMIT,
        "weighting": "class_balanced",
        "nll_before": before["nll"],
        "nll_after": after["nll"],
        "ece_before": before["ece"],
        "ece_after": after["ece"]
    }

    return temperature, report


def run_fit(
        caches: dict,
        label_space: LabelSpace,
        thresholds: dict,
        temperature: float,
        prior_weights: dict | None
    ) -> tuple[Policy, dict, dict]:
    records = []
    counts = {}

    for name, cache in caches.items():
        part = policy_records(
            cache,
            label_space,
            temperature=temperature,
            tau_item_low=thresholds["tau_item_low"],
            max_items=MAX_ITEMS
        )
        records.extend(part)
        counts[name] = len(part)

    policy, report = fit_policy(
        records,
        label_space,
        temperature=temperature,
        tau_item_low=thresholds["tau_item_low"],
        tau_item=thresholds["tau_item"],
        prior_weights=prior_weights
    )

    return policy, report, counts


def stamp_fitted_on(policy: Policy, calib_cache, is_pooled: bool) -> Policy:
    fitted_on = dict(policy.fitted_on)
    fitted_on["frozen_sha256"] = calib_cache.meta.get("frozen_sha256")

    if is_pooled:
        fitted_on["split"] = SPLIT_POOLED

    return replace(policy, fitted_on=fitted_on)


def fit_bundle_policy(
        calib_cache,
        nonfood_cache,
        unseen_cache,
        label_space: LabelSpace,
        **options
    ) -> tuple[Policy, dict]:
    settings = read_fit_options(options)
    sweep = sweep_from_cache(calib_cache)
    thresholds = fit_item_thresholds(sweep)
    matched = collect_matched_known(calib_cache, label_space, thresholds["tau_item_low"], MAX_ITEMS)
    temperature, temperature_report = fit_cache_temperature(matched)
    caches = {"calib": calib_cache, "nonfood": nonfood_cache, "unseen": unseen_cache}
    policy, fit_report, counts = run_fit(
        caches,
        label_space,
        thresholds,
        temperature,
        settings.prior_weights
    )
    is_pooled = False

    if policy.fitted_on["n_prefilled"] < MIN_POOL_PREFILLED and settings.val_cache is not None:
        caches["val"] = settings.val_cache
        policy, fit_report, counts = run_fit(
            caches,
            label_space,
            thresholds,
            temperature,
            settings.prior_weights
        )
        is_pooled = True

    report = {
        "sweep": sweep,
        "item_thresholds": thresholds,
        "temperature": temperature_report,
        "fit": fit_report,
        "record_counts": counts,
        "is_pooled_with_val": is_pooled,
        "min_prefilled_for_calib_only": MIN_POOL_PREFILLED
    }

    return stamp_fitted_on(policy, calib_cache, is_pooled), report


def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(prog="caloreye policy fit")
    parser.add_argument("--calib-cache", type=Path, required=True)
    parser.add_argument("--nonfood-cache", type=Path, required=True)
    parser.add_argument("--unseen-cache", type=Path, required=True)
    parser.add_argument("--val-cache", type=Path)
    parser.add_argument("--label-space", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    arguments = parser.parse_args(argv)
    label_space = read_label_space(arguments.label_space)
    val_cache = None

    if arguments.val_cache is not None:
        val_cache = load_cache(arguments.val_cache)

    policy, report = fit_bundle_policy(
        load_cache(arguments.calib_cache),
        load_cache(arguments.nonfood_cache),
        load_cache(arguments.unseen_cache),
        label_space,
        val_cache=val_cache
    )
    policy_text = json.dumps(policy_to_json(policy), indent=JSON_INDENT)
    report_text = json.dumps(report, indent=JSON_INDENT, default=float)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(policy_text + "\n", encoding="utf-8")
    arguments.report.write_text(report_text + "\n", encoding="utf-8")

    return [
        f"temperature {policy.temperature:.3f} tau_item_low {policy.tau_item_low} "
        f"tau_item {policy.tau_item}",
        f"tau_dish {policy.tau_dish} tau_nf {policy.tau_nf} tau_group {policy.tau_group}",
        f"wrote {arguments.output} and {arguments.report}"
    ]
