import json
from dataclasses import dataclass, replace
from operator import attrgetter
from pathlib import Path

import numpy as np

from caloreye.contracts import (
    CHIPS_TRUTH_TARGET,
    CLASS_NOT_FOOD,
    CONFIDENCE_LEVEL,
    HIDE_PRECISION_TARGET,
    LABEL_SPACE_SCHEMA_VERSION,
    POLICY_GOLDENS_PATH,
    POLICY_SCHEMA_VERSION,
    PREFILL_PRECISION_TARGET,
    SPLIT_CALIB,
    STATE_CONFIRM,
    STATE_HIDE,
    STATE_PREFILL,
    STATE_SEARCH,
    UNSEEN_SHARE_GRID,
    Decision,
    LabelClass,
    LabelSpace,
    Policy,
)
from caloreye.evalx.bootstrap import weighted_wilson_lower_bound, wilson_lower_bound
from caloreye.evalx.metrics import safe_divide

CHIP_LIMIT = 3
HIDE_DISABLED_TAU = 1.01
CONFIRM_DISABLED_TAU = 1.01
TAU_GRID_START = 0.30
TAU_GRID_STEP = 0.01
TAU_GRID_COUNT = 70
TAU_DECIMALS = 2
DEFAULT_MIN_PREFILLED = 30
TRUTH_UNSEEN = "unseen"
FAMILY_GROUP_PREFIX = "group:"
FAMILY_CLASS_PREFIX = "class:"
PRIOR_SOURCE_UNIFORM = "uniform"
PRIOR_SOURCE_SUPPLIED = "supplied"
NO_SHARE = 0.0
JSON_INDENT = 2


@dataclass(frozen=True)
class ProbabilitySummary:
    top_index: int
    top_probability: float
    best_admitted_index: int | None
    group_probability: float
    chips: tuple[str, ...]


@dataclass(frozen=True)
class FitSettings:
    temperature: float
    tau_item_low: float
    tau_item: float
    prior_weights: dict | None = None
    unseen_share_grid: tuple = UNSEEN_SHARE_GRID
    candidate_taus: tuple | None = None
    min_prefilled: int = DEFAULT_MIN_PREFILLED


@dataclass(frozen=True)
class FitTable:
    s1_scores: np.ndarray
    top_probabilities: np.ndarray
    is_top_admitted: np.ndarray
    is_top_not_food: np.ndarray
    has_admitted: np.ndarray
    group_probabilities: np.ndarray
    top_is_correct: np.ndarray
    truth_in_chips: np.ndarray
    is_unseen: np.ndarray
    is_not_food_truth: np.ndarray
    known_weights: np.ndarray


@dataclass(frozen=True)
class FitContext:
    table: FitTable
    settings: FitSettings
    taus: tuple[float, ...]
    share_weights: tuple


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=float) / temperature
    shifted = scaled - scaled.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)

    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def family_key(label_class: LabelClass) -> str:
    if label_class.group_id:
        return f"{FAMILY_GROUP_PREFIX}{label_class.group_id}"

    return f"{FAMILY_CLASS_PREFIX}{label_class.class_id}"


def list_admitted_indices(label_space: LabelSpace) -> list[int]:
    indices = []

    for index, label_class in enumerate(label_space.classes):
        if label_class.admitted and index != label_space.not_food_index:
            indices.append(index)

    return indices


def find_best_admitted(values: list[float], admitted: list[int]) -> int:
    best_index = admitted[0]

    for index in admitted:
        if values[index] > values[best_index]:
            best_index = index

    return best_index


def collect_family_members(
        label_space: LabelSpace,
        admitted: list[int],
        best_index: int
    ) -> list[int]:
    family = family_key(label_space.classes[best_index])
    members = []

    for index in admitted:
        if family_key(label_space.classes[index]) == family:
            members.append(index)

    return members


def summarize_probabilities(probabilities, label_space: LabelSpace) -> ProbabilitySummary:
    values = np.asarray(probabilities, dtype=float).tolist()

    if len(values) != len(label_space.classes):
        raise ValueError(
            f"expected {len(label_space.classes)} probabilities, found {len(values)}"
        )

    top_index = int(np.argmax(values))
    admitted = list_admitted_indices(label_space)

    if not admitted:
        return ProbabilitySummary(top_index, values[top_index], None, 0.0, ())

    best_index = find_best_admitted(values, admitted)
    members = collect_family_members(label_space, admitted, best_index)
    group_probability = 0.0

    for index in members:
        group_probability += values[index]

    ranked = sorted(members, key=values.__getitem__, reverse=True)[:CHIP_LIMIT]
    chips = tuple(label_space.classes[index].class_id for index in ranked)

    return ProbabilitySummary(top_index, values[top_index], best_index, group_probability, chips)


def decide(
        s1_score: float,
        probabilities,
        label_space: LabelSpace,
        policy: Policy
    ) -> Decision:
    summary = summarize_probabilities(probabilities, label_space)
    top_class = label_space.classes[summary.top_index]
    is_not_food_top = summary.top_index == label_space.not_food_index
    is_confident_not_food = is_not_food_top and summary.top_probability >= policy.tau_nf
    is_dish_enabled = policy.tau_dish is not None
    is_top_admitted = top_class.admitted and not is_not_food_top

    if is_confident_not_food and s1_score < policy.tau_item:
        return Decision(STATE_HIDE, top_class.class_id, (), summary.top_probability)

    if is_dish_enabled and is_top_admitted and summary.top_probability >= policy.tau_dish:
        return Decision(
            STATE_PREFILL,
            top_class.class_id,
            (top_class.class_id,),
            summary.top_probability
        )

    has_group = summary.best_admitted_index is not None

    if has_group and summary.group_probability >= policy.tau_group:
        return Decision(STATE_CONFIRM, summary.chips[0], summary.chips, summary.group_probability)

    class_id = top_class.class_id

    if is_not_food_top:
        class_id = None

    return Decision(STATE_SEARCH, class_id, (), summary.top_probability)


def default_tau_grid() -> list[float]:
    return [
        round(TAU_GRID_START + TAU_GRID_STEP * step, TAU_DECIMALS)
        for step in range(TAU_GRID_COUNT)
    ]


def known_weight(truth: str, prior_weights: dict | None) -> float:
    if prior_weights is None or truth in (CLASS_NOT_FOOD, TRUTH_UNSEEN):
        return 1.0

    return float(prior_weights.get(truth, 1.0))


def describe_record(
        record: dict,
        label_space: LabelSpace,
        prior_weights: dict | None
    ) -> dict:
    summary = summarize_probabilities(record["probabilities"], label_space)
    top_class = label_space.classes[summary.top_index]
    truth = record["truth"]
    is_not_food_top = summary.top_index == label_space.not_food_index

    return {
        "s1": float(record["s1"]),
        "top_p": summary.top_probability,
        "top_admitted": top_class.admitted and not is_not_food_top,
        "top_not_food": is_not_food_top,
        "has_admitted": summary.best_admitted_index is not None,
        "group_p": summary.group_probability,
        "correct": truth == top_class.class_id,
        "in_chips": truth in summary.chips,
        "unseen": truth == TRUTH_UNSEEN,
        "not_food_truth": truth == CLASS_NOT_FOOD,
        "weight": known_weight(truth, prior_weights)
    }


def column(rows: list[dict], key: str, dtype) -> np.ndarray:
    return np.asarray([row[key] for row in rows], dtype=dtype)


def build_fit_table(
        records: list[dict],
        label_space: LabelSpace,
        prior_weights: dict | None
    ) -> FitTable:
    rows = [describe_record(record, label_space, prior_weights) for record in records]

    return FitTable(
        s1_scores=column(rows, "s1", float),
        top_probabilities=column(rows, "top_p", float),
        is_top_admitted=column(rows, "top_admitted", bool),
        is_top_not_food=column(rows, "top_not_food", bool),
        has_admitted=column(rows, "has_admitted", bool),
        group_probabilities=column(rows, "group_p", float),
        top_is_correct=column(rows, "correct", bool),
        truth_in_chips=column(rows, "in_chips", bool),
        is_unseen=column(rows, "unseen", bool),
        is_not_food_truth=column(rows, "not_food_truth", bool),
        known_weights=column(rows, "weight", float)
    )


def mix_weights(table: FitTable, share: float) -> np.ndarray:
    weights = np.zeros(len(table.s1_scores))
    is_known = ~table.is_unseen
    known_total = float(table.known_weights[is_known].sum())
    unseen_count = int(table.is_unseen.sum())

    if known_total > 0.0:
        weights[is_known] = table.known_weights[is_known] / known_total * (1.0 - share)

    if unseen_count > 0:
        weights[table.is_unseen] = share / unseen_count

    return weights


def build_share_weights(table: FitTable, settings: FitSettings) -> tuple:
    if not table.is_unseen.any():
        return ((NO_SHARE, mix_weights(table, NO_SHARE)),)

    return tuple((share, mix_weights(table, share)) for share in settings.unseen_share_grid)


def find_worst_share(by_share: list[dict]) -> dict:
    worst = by_share[0]

    for entry in by_share:
        if entry["lower"] < worst["lower"]:
            worst = entry

    return worst


def evaluate_prefill_tau(context: FitContext, tau: float) -> dict:
    table = context.table
    mask = table.is_top_admitted & (table.top_probabilities >= tau)
    by_share = []

    for share, weights in context.share_weights:
        precision, n_eff, lower = weighted_wilson_lower_bound(
            table.top_is_correct[mask],
            weights[mask]
        )
        by_share.append(
            {
                "share": float(share),
                "precision": float(precision),
                "n_eff": float(n_eff),
                "lower": float(lower)
            }
        )

    worst = find_worst_share(by_share)
    count = int(mask.sum())
    qualifies = worst["lower"] >= PREFILL_PRECISION_TARGET
    qualifies = qualifies and count >= context.settings.min_prefilled

    return {
        "tau": float(tau),
        "n_prefilled": count,
        "worst_lower": worst["lower"],
        "worst_n_eff": worst["n_eff"],
        "worst_share": worst["share"],
        "by_share": by_share,
        "qualifies": bool(qualifies)
    }


def first_qualifying(rows: list[dict]) -> dict | None:
    for row in rows:
        if row["qualifies"]:
            return row

    return None


def hide_mask_at(table: FitTable, tau_nf: float, tau_item: float) -> np.ndarray:
    is_confident = table.top_probabilities >= tau_nf

    return table.is_top_not_food & is_confident & (table.s1_scores < tau_item)


def prefill_mask_at(table: FitTable, tau_dish: float | None) -> np.ndarray:
    if tau_dish is None:
        return np.zeros(len(table.s1_scores), dtype=bool)

    return table.is_top_admitted & (table.top_probabilities >= tau_dish)


def evaluate_hide_tau(context: FitContext, tau: float) -> dict:
    table = context.table
    mask = hide_mask_at(table, tau, context.settings.tau_item)
    count = int(mask.sum())
    hits = int(table.is_not_food_truth[mask].sum())
    lower = wilson_lower_bound(hits, count)
    qualifies = lower >= HIDE_PRECISION_TARGET and count >= context.settings.min_prefilled

    return {
        "tau": float(tau),
        "n_hidden": count,
        "precision": float(safe_divide(hits, count)),
        "lower": float(lower),
        "qualifies": bool(qualifies)
    }


def evaluate_group_tau(
        context: FitContext,
        settled: np.ndarray,
        prefill_count: int,
        tau: float
    ) -> dict:
    table = context.table
    is_confirm = ~settled & table.has_admitted & (table.group_probabilities >= tau)
    count = int(is_confirm.sum())
    hits = int(table.truth_in_chips[is_confirm].sum())
    rate = safe_divide(hits, count)
    qualifies = count > 0 and rate >= CHIPS_TRUTH_TARGET

    return {
        "tau": float(tau),
        "n_confirm": count,
        "truth_rate": float(rate),
        "lower": float(wilson_lower_bound(hits, count)),
        "coverage": float(safe_divide(prefill_count + count, len(table.s1_scores))),
        "qualifies": bool(qualifies)
    }


def fit_group_curve(
        context: FitContext,
        prefill_mask: np.ndarray,
        hide_mask: np.ndarray
    ) -> list[dict]:
    settled = prefill_mask | hide_mask
    prefill_count = int(prefill_mask.sum())

    return [evaluate_group_tau(context, settled, prefill_count, tau) for tau in context.taus]


def pick_group_row(rows: list[dict]) -> dict | None:
    best = None

    for row in rows:
        if not row["qualifies"]:
            continue

        if best is None or row["coverage"] > best["coverage"]:
            best = row

    return best


def read_tau(row: dict | None, fallback: float | None) -> float | None:
    if row is None:
        return fallback

    return row["tau"]


def build_report(context: FitContext, curves: dict, chosen: dict) -> dict:
    group_row = chosen["group"]
    group_lower = None
    group_coverage = None

    if group_row is not None:
        group_lower = group_row["lower"]
        group_coverage = group_row["coverage"]

    return {
        "no_unseen_records": not bool(context.table.is_unseen.any()),
        "unseen_share_grid_used": [float(share) for share, _ in context.share_weights],
        "min_prefilled": context.settings.min_prefilled,
        "tau_dish_curve": curves["dish"],
        "tau_nf_curve": curves["hide"],
        "tau_group_curve": curves["group"],
        "prefill_disabled": chosen["dish"] is None,
        "hide_disabled": chosen["hide"] is None,
        "group_disabled": group_row is None,
        "tau_group_lower": group_lower,
        "tau_group_coverage": group_coverage
    }


def build_bounds(chosen: dict) -> dict:
    bounds = {
        "prefill_precision_lower": None,
        "hide_precision_lower": None,
        "n_eff": None,
        "confidence": CONFIDENCE_LEVEL
    }

    if chosen["dish"] is not None:
        bounds["prefill_precision_lower"] = chosen["dish"]["worst_lower"]
        bounds["n_eff"] = chosen["dish"]["worst_n_eff"]

    if chosen["hide"] is not None:
        bounds["hide_precision_lower"] = chosen["hide"]["lower"]

    return bounds


def build_fitted_on(context: FitContext, chosen: dict) -> dict:
    fitted_on = {
        "split": SPLIT_CALIB,
        "frozen_sha256": None,
        "n_records": int(len(context.table.s1_scores)),
        "n_prefilled": 0,
        "n_hidden": 0
    }

    if chosen["dish"] is not None:
        fitted_on["n_prefilled"] = chosen["dish"]["n_prefilled"]

    if chosen["hide"] is not None:
        fitted_on["n_hidden"] = chosen["hide"]["n_hidden"]

    return fitted_on


def build_prior(settings: FitSettings) -> dict:
    source = PRIOR_SOURCE_UNIFORM

    if settings.prior_weights is not None:
        source = PRIOR_SOURCE_SUPPLIED

    return {
        "source": source,
        "sha256": None,
        "tier_weights": None,
        "unseen_share_grid": [float(share) for share in settings.unseen_share_grid],
        "pi_train_eff": None,
        "applied_at_inference": False
    }


def build_policy(context: FitContext, chosen: dict) -> Policy:
    settings = context.settings

    return Policy(
        temperature=settings.temperature,
        tau_item_low=settings.tau_item_low,
        tau_item=settings.tau_item,
        tau_nf=read_tau(chosen["hide"], HIDE_DISABLED_TAU),
        tau_dish=read_tau(chosen["dish"], None),
        tau_group=read_tau(chosen["group"], CONFIRM_DISABLED_TAU),
        fitted_on=build_fitted_on(context, chosen),
        bounds=build_bounds(chosen),
        prior=build_prior(settings)
    )


def select_thresholds(context: FitContext) -> tuple[dict, dict]:
    table = context.table
    dish_curve = [evaluate_prefill_tau(context, tau) for tau in context.taus]
    hide_curve = [evaluate_hide_tau(context, tau) for tau in context.taus]
    dish_row = first_qualifying(dish_curve)
    hide_row = first_qualifying(hide_curve)
    tau_dish = read_tau(dish_row, None)
    tau_nf = read_tau(hide_row, HIDE_DISABLED_TAU)
    prefill_mask = prefill_mask_at(table, tau_dish)
    hide_mask = hide_mask_at(table, tau_nf, context.settings.tau_item)
    group_curve = fit_group_curve(context, prefill_mask, hide_mask)
    curves = {"dish": dish_curve, "hide": hide_curve, "group": group_curve}
    chosen = {"dish": dish_row, "hide": hide_row, "group": pick_group_row(group_curve)}

    return curves, chosen


def fit_policy(
        records: list[dict],
        label_space: LabelSpace,
        *,
        temperature: float,
        tau_item_low: float,
        tau_item: float,
        **options
    ) -> tuple[Policy, dict]:
    if not records:
        raise ValueError("expected at least one calibration record, found none")

    settings = FitSettings(
        temperature=temperature,
        tau_item_low=tau_item_low,
        tau_item=tau_item,
        **options
    )
    taus = settings.candidate_taus

    if taus is None:
        taus = default_tau_grid()

    table = build_fit_table(records, label_space, settings.prior_weights)
    context = FitContext(table, settings, tuple(taus), build_share_weights(table, settings))
    curves, chosen = select_thresholds(context)

    return build_policy(context, chosen), build_report(context, curves, chosen)


def policy_to_json(policy: Policy) -> dict:
    return {
        "schema_version": POLICY_SCHEMA_VERSION,
        "temperature": policy.temperature,
        "tau_item_low": policy.tau_item_low,
        "tau_item": policy.tau_item,
        "tau_nf": policy.tau_nf,
        "tau_dish": policy.tau_dish,
        "tau_group": policy.tau_group,
        "tau_ood": None,
        "max_items": policy.max_items,
        "fitted_on": dict(policy.fitted_on),
        "bounds": dict(policy.bounds),
        "prior": dict(policy.prior)
    }


def policy_from_json(payload: dict) -> Policy:
    version = payload.get("schema_version")

    if version != POLICY_SCHEMA_VERSION:
        raise ValueError(f"expected policy schema_version {POLICY_SCHEMA_VERSION}, found {version}")

    return Policy(
        temperature=payload["temperature"],
        tau_item_low=payload["tau_item_low"],
        tau_item=payload["tau_item"],
        tau_nf=payload["tau_nf"],
        tau_dish=payload["tau_dish"],
        tau_group=payload["tau_group"],
        max_items=payload["max_items"],
        fitted_on=dict(payload.get("fitted_on", {})),
        bounds=dict(payload.get("bounds", {})),
        prior=dict(payload.get("prior", {}))
    )


def label_class_to_json(label_class: LabelClass) -> dict:
    return {
        "s2_index": label_class.s2_index,
        "class_id": label_class.class_id,
        "name_id": label_class.name_id,
        "admitted": label_class.admitted,
        "group_id": label_class.group_id,
        "web_only": label_class.web_only
    }


def label_class_from_json(entry: dict) -> LabelClass:
    return LabelClass(
        s2_index=entry["s2_index"],
        class_id=entry["class_id"],
        name_id=entry["name_id"],
        admitted=entry["admitted"],
        group_id=entry["group_id"],
        web_only=entry.get("web_only", False)
    )


def label_space_to_json(label_space: LabelSpace) -> dict:
    return {
        "schema_version": LABEL_SPACE_SCHEMA_VERSION,
        "mode": label_space.mode,
        "classes": [label_class_to_json(label_class) for label_class in label_space.classes],
        "not_food_index": label_space.not_food_index,
        "heldout_class_ids": list(label_space.heldout_class_ids),
        "class_map_sha256": label_space.class_map_sha256
    }


def label_space_from_json(payload: dict) -> LabelSpace:
    version = payload.get("schema_version")

    if version != LABEL_SPACE_SCHEMA_VERSION:
        raise ValueError(
            f"expected label space schema_version {LABEL_SPACE_SCHEMA_VERSION}, found {version}"
        )

    entries = [label_class_from_json(entry) for entry in payload["classes"]]
    classes = sorted(entries, key=attrgetter("s2_index"))
    indices = [label_class.s2_index for label_class in classes]

    if indices != list(range(len(classes))):
        raise ValueError(
            f"expected contiguous s2_index from 0 to {len(classes) - 1}, found {indices}"
        )

    return LabelSpace(
        mode=payload["mode"],
        classes=tuple(classes),
        not_food_index=payload["not_food_index"],
        heldout_class_ids=tuple(payload["heldout_class_ids"]),
        class_map_sha256=payload["class_map_sha256"]
    )


GOLDEN_CLASSES = (
    ("gep", "ayam_geprek", "Ayam Geprek", True, "ayam"),
    ("gor", "ayam_goreng", "Ayam Goreng", True, "ayam"),
    ("bak", "ayam_bakar", "Ayam Bakar", False, "ayam"),
    ("ngo", "nasi_goreng", "Nasi Goreng", True, "nasi"),
    ("nud", "nasi_uduk", "Nasi Uduk", True, "nasi"),
    ("nku", "nasi_kuning", "Nasi Kuning", True, "nasi"),
    ("npa", "nasi_padang", "Nasi Padang", True, "nasi"),
    ("ren", "rendang", "Rendang", True, ""),
    ("nf", CLASS_NOT_FOOD, "Bukan Makanan", False, "")
)
GOLDEN_NONE_TOKEN = "-"
GOLDEN_POLICY_DEFAULT = "default"
GOLDEN_POLICY_NO_DISH = "no_dish"
GOLDEN_POLICY_HIDE_OFF = "hide_off"
GOLDEN_POLICY_PERMISSIVE = "permissive"
GOLDEN_POLICY_CONFIRM_OFF = "confirm_off"
GOLDEN_SHA256 = "policy-golden-label-space-v1"


def build_golden_label_space() -> LabelSpace:
    classes = []

    for index, row in enumerate(GOLDEN_CLASSES):
        _, class_id, name_id, admitted, group_id = row
        classes.append(LabelClass(index, class_id, name_id, admitted, group_id, False))

    return LabelSpace(
        mode="wide",
        classes=tuple(classes),
        not_food_index=len(GOLDEN_CLASSES) - 1,
        heldout_class_ids=(),
        class_map_sha256=GOLDEN_SHA256
    )


def build_golden_policies() -> dict[str, Policy]:
    default = Policy(
        temperature=1.0,
        tau_item_low=0.2,
        tau_item=0.4,
        tau_nf=0.7,
        tau_dish=0.8,
        tau_group=0.9
    )

    return {
        GOLDEN_POLICY_DEFAULT: default,
        GOLDEN_POLICY_NO_DISH: replace(default, tau_dish=None),
        GOLDEN_POLICY_HIDE_OFF: replace(default, tau_nf=HIDE_DISABLED_TAU),
        GOLDEN_POLICY_PERMISSIVE: replace(default, tau_dish=0.5, tau_group=0.6),
        GOLDEN_POLICY_CONFIRM_OFF: replace(default, tau_group=CONFIRM_DISABLED_TAU)
    }


def parse_probability_spec(spec: str) -> list[float]:
    aliases = [row[0] for row in GOLDEN_CLASSES]
    vector = [0.0] * len(aliases)

    for token in spec.split():
        alias, value = token.split("=")
        vector[aliases.index(alias)] = float(value)

    return vector


def parse_expected_spec(spec: str) -> dict:
    state, class_alias, chip_text, confidence = spec.split()
    class_ids = {row[0]: row[1] for row in GOLDEN_CLASSES}
    class_id = None
    chips = []

    if class_alias != GOLDEN_NONE_TOKEN:
        class_id = class_ids[class_alias]

    if chip_text != GOLDEN_NONE_TOKEN:
        chips = [class_ids[alias] for alias in chip_text.split(",")]

    return {
        "state": state,
        "class_id": class_id,
        "chips": chips,
        "confidence": float(confidence)
    }


def make_golden_case(row: tuple) -> dict:
    name, policy_name, s1_score, probability_spec, expected_spec = row

    return {
        "name": name,
        "policy": policy_name,
        "s1": s1_score,
        "probabilities": parse_probability_spec(probability_spec),
        "expected": parse_expected_spec(expected_spec)
    }


def golden_prefill_rows() -> list[tuple]:
    default = GOLDEN_POLICY_DEFAULT

    return [
        (
            "prefill_high_confidence",
            default,
            0.9,
            "gep=0.9 gor=0.05 nf=0.05",
            "prefill gep gep 0.9"
        ),
        (
            "prefill_boundary_equal_tau_dish",
            default,
            0.9,
            "gep=0.8 gor=0.15 nf=0.05",
            "prefill gep gep 0.8"
        ),
        (
            "prefill_singleton_family_rendang",
            default,
            0.9,
            "ren=0.95 nf=0.05",
            "prefill ren ren 0.95"
        ),
        (
            "prefill_member_of_four_member_family",
            default,
            0.9,
            "nud=0.85 ngo=0.1 nf=0.05",
            "prefill nud nud 0.85"
        ),
        ("prefill_ignores_low_s1", default, 0.05, "gep=0.9 gor=0.1", "prefill gep gep 0.9"),
        ("prefill_one_hot", default, 0.9, "gep=1.0", "prefill gep gep 1.0"),
        ("prefill_beats_not_food_second", default, 0.1, "gep=0.85 nf=0.15", "prefill gep gep 0.85"),
        (
            "prefill_with_non_admitted_sibling",
            default,
            0.9,
            "gep=0.85 bak=0.15",
            "prefill gep gep 0.85"
        )
    ]


def golden_confirm_rows() -> list[tuple]:
    default = GOLDEN_POLICY_DEFAULT

    return [
        (
            "confirm_just_below_tau_dish",
            default,
            0.9,
            "gep=0.79 gor=0.2 nf=0.01",
            "confirm gep gep,gor 0.99"
        ),
        (
            "note10_s2_geprek_goreng_confirm",
            default,
            0.9,
            "gep=0.55 gor=0.4 nf=0.05",
            "confirm gep gep,gor 0.95"
        ),
        (
            "confirm_group_boundary_equal_tau_group",
            default,
            0.9,
            "gep=0.5 gor=0.4 bak=0.1",
            "confirm gep gep,gor 0.9"
        ),
        (
            "confirm_excludes_non_admitted_member",
            default,
            0.9,
            "gep=0.6 gor=0.35 bak=0.05",
            "confirm gep gep,gor 0.95"
        ),
        (
            "confirm_chips_ordered_by_probability",
            default,
            0.9,
            "gor=0.6 gep=0.35 nf=0.05",
            "confirm gor gor,gep 0.95"
        ),
        (
            "confirm_zero_probability_member_pads_chips",
            default,
            0.9,
            "nud=0.5 ngo=0.45 nf=0.05",
            "confirm nud nud,ngo,nku 0.95"
        ),
        (
            "confirm_chip_limit_three",
            default,
            0.9,
            "ngo=0.35 nud=0.3 nku=0.2 npa=0.1 nf=0.05",
            "confirm ngo ngo,nud,nku 0.95"
        ),
        (
            "confirm_chip_ties_keep_index_order",
            default,
            0.9,
            "ngo=0.25 nud=0.25 nku=0.25 npa=0.2 nf=0.05",
            "confirm ngo ngo,nud,nku 0.95"
        ),
        (
            "confirm_tie_between_two_admitted",
            default,
            0.9,
            "gep=0.45 gor=0.45 nf=0.1",
            "confirm gep gep,gor 0.9"
        )
    ]


def golden_search_rows() -> list[tuple]:
    default = GOLDEN_POLICY_DEFAULT

    return [
        (
            "note10_s1_ayam_bakar_search",
            default,
            0.9,
            "bak=0.8 gep=0.1 gor=0.1",
            "search bak - 0.8"
        ),
        (
            "search_group_just_below_tau_group",
            default,
            0.9,
            "gep=0.5 gor=0.39 bak=0.11",
            "search gep - 0.5"
        ),
        (
            "note10_s4_rice_mound_never_hidden",
            default,
            0.8,
            "nf=0.7 gep=0.1 ngo=0.1 nud=0.1",
            "search - - 0.7"
        ),
        ("search_s1_equal_tau_item_blocks_hide", default, 0.4, "nf=0.9 gep=0.1", "search - - 0.9"),
        (
            "note10_s5_heldout_rendang_search",
            default,
            0.9,
            "ren=0.6 gep=0.1 ngo=0.1 bak=0.1 nf=0.1",
            "search ren - 0.6"
        ),
        (
            "search_flat_distribution",
            default,
            0.9,
            "gep=0.2 gor=0.1 bak=0.1 ngo=0.1 nud=0.1 nku=0.1 npa=0.1 ren=0.1 nf=0.1",
            "search gep - 0.2"
        ),
        ("search_not_food_just_below_tau_nf", default, 0.1, "nf=0.69 gep=0.31", "search - - 0.69"),
        ("search_not_food_second_place", default, 0.1, "gep=0.6 nf=0.4", "search gep - 0.6"),
        (
            "search_tie_of_admitted_and_not_food_first_index_wins",
            default,
            0.1,
            "gep=0.5 nf=0.5",
            "search gep - 0.5"
        ),
        (
            "search_just_below_group_with_non_admitted_sibling",
            default,
            0.9,
            "gep=0.79 bak=0.21",
            "search gep - 0.79"
        ),
        ("search_all_mass_on_non_admitted", default, 0.9, "bak=1.0", "search bak - 1.0"),
        (
            "search_singleton_family_below_tau_group",
            default,
            0.9,
            "ren=0.79 nf=0.21",
            "search ren - 0.79"
        )
    ]


def golden_hide_rows() -> list[tuple]:
    default = GOLDEN_POLICY_DEFAULT

    return [
        ("note10_s3_plate_rim_hide", default, 0.12, "nf=0.9 gep=0.05 ngo=0.05", "hide nf - 0.9"),
        ("hide_boundary_equal_tau_nf", default, 0.1, "nf=0.7 gep=0.3", "hide nf - 0.7"),
        ("hide_s1_just_below_tau_item", default, 0.39, "nf=0.8 gep=0.2", "hide nf - 0.8"),
        ("hide_s1_zero_and_certain", default, 0.0, "nf=1.0", "hide nf - 1.0"),
        (
            "hide_wins_over_confirmable_group",
            default,
            0.1,
            "nf=0.7 gep=0.15 gor=0.15",
            "hide nf - 0.7"
        )
    ]


def golden_variant_rows() -> list[tuple]:
    no_dish = GOLDEN_POLICY_NO_DISH
    permissive = GOLDEN_POLICY_PERMISSIVE
    confirm_off = GOLDEN_POLICY_CONFIRM_OFF

    return [
        (
            "no_dish_high_confidence_becomes_confirm",
            no_dish,
            0.9,
            "gep=0.95 gor=0.04 nf=0.01",
            "confirm gep gep,gor 0.99"
        ),
        (
            "no_dish_singleton_rendang_confirm",
            no_dish,
            0.9,
            "ren=0.95 nf=0.05",
            "confirm ren ren 0.95"
        ),
        (
            "no_dish_singleton_boundary_equal_tau_group",
            no_dish,
            0.9,
            "ren=0.9 nf=0.1",
            "confirm ren ren 0.9"
        ),
        (
            "no_dish_below_tau_group_search",
            no_dish,
            0.9,
            "gep=0.8 gor=0.05 bak=0.15",
            "search gep - 0.8"
        ),
        ("no_dish_hide_still_applies", no_dish, 0.1, "nf=0.9 gep=0.1", "hide nf - 0.9"),
        (
            "hide_off_blocks_hide",
            GOLDEN_POLICY_HIDE_OFF,
            0.1,
            "nf=0.99 gep=0.01",
            "search - - 0.99"
        ),
        (
            "note10_s5_heldout_rendang_false_accept_when_tau_dish_low",
            permissive,
            0.9,
            "ren=0.6 gep=0.1 ngo=0.1 bak=0.1 nf=0.1",
            "prefill ren ren 0.6"
        ),
        (
            "permissive_group_boundary_equal_tau_group",
            permissive,
            0.9,
            "gep=0.35 gor=0.25 bak=0.4",
            "confirm gep gep,gor 0.6"
        ),
        (
            "permissive_not_food_top_still_confirms",
            permissive,
            0.8,
            "nf=0.4 gep=0.35 gor=0.25",
            "confirm gep gep,gor 0.6"
        ),
        (
            "confirm_off_prefill_still_applies",
            confirm_off,
            0.9,
            "gep=0.9 gor=0.1",
            "prefill gep gep 0.9"
        ),
        (
            "confirm_off_geprek_goreng_falls_to_search",
            confirm_off,
            0.9,
            "gep=0.55 gor=0.4 nf=0.05",
            "search gep - 0.55"
        )
    ]


def golden_nested_rows() -> list[tuple]:
    default = GOLDEN_POLICY_DEFAULT

    return [
        (
            "note10_s6_nested_items_decide_independently_outer",
            default,
            0.9,
            "gep=0.9 gor=0.1",
            "prefill gep gep 0.9"
        ),
        (
            "note10_s6_nested_items_decide_independently_inner",
            default,
            0.55,
            "nf=0.8 gep=0.15 gor=0.05",
            "search - - 0.8"
        )
    ]


def build_policy_goldens() -> dict:
    rows = []
    rows.extend(golden_prefill_rows())
    rows.extend(golden_confirm_rows())
    rows.extend(golden_search_rows())
    rows.extend(golden_hide_rows())
    rows.extend(golden_variant_rows())
    rows.extend(golden_nested_rows())
    policies = build_golden_policies()

    return {
        "schema_version": POLICY_SCHEMA_VERSION,
        "chip_limit": CHIP_LIMIT,
        "label_space": label_space_to_json(build_golden_label_space()),
        "policies": {name: policy_to_json(policy) for name, policy in policies.items()},
        "cases": [make_golden_case(row) for row in rows]
    }


def write_policy_goldens(path: Path = POLICY_GOLDENS_PATH) -> Path:
    text = json.dumps(build_policy_goldens(), indent=JSON_INDENT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")

    return path
