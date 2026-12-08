import csv
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from caloreye.evalx.bootstrap import cluster_bootstrap_interval

NUTRITION_PATH = Path(__file__).resolve().parents[3] / "contracts" / "nutrition_v0.csv"
PROVISIONAL_MARK = "[provisional]"
GRAMS_PER_HUNDRED = 100.0
MEAL_SINGLE = "single"
MEAL_COMPOSED = "composed"
MEAL_TYPES = (MEAL_SINGLE, MEAL_COMPOSED)
THRESHOLD_SINGLE_DEFAULT = 0.25
THRESHOLD_COMPOSED_DEFAULT = 0.40
THRESHOLD_ORACLE = 0.15
MIN_TRUTH_KCAL = 1.0
REVIEW_EXCLUDE = "exclude"
GRAMS_COLUMN = "grams_served"
LABEL_COLUMN = "food_label"

@dataclass(frozen=True)
class Nutrition:
    class_name: str
    kcal_per_100g: float
    default_portion_g: float
    status: str

@dataclass(frozen=True)
class PlateItem:
    class_name: str
    grams: float

def load_nutrition(path: Path = NUTRITION_PATH) -> dict[str, Nutrition]:
    table = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            table[record["class_name"]] = Nutrition(
                class_name=record["class_name"],
                kcal_per_100g=float(record["kcal_per_100g"]),
                default_portion_g=float(record["default_portion_g"]),
                status=record["status"]
            )

    return table

def item_kcal(table: dict[str, Nutrition], class_name: str, grams: float) -> float:
    return table[class_name].kcal_per_100g * grams / GRAMS_PER_HUNDRED

def truth_kcal(table: dict[str, Nutrition], truth_items: list[PlateItem]) -> float:
    return sum(item_kcal(table, item.class_name, item.grams) for item in truth_items)

def default_portion_kcal(table: dict[str, Nutrition], predicted_classes: list[str]) -> float:
    total = 0.0

    for class_name in predicted_classes:
        total += item_kcal(table, class_name, table[class_name].default_portion_g)

    return total

def oracle_urt_kcal(
        table: dict[str, Nutrition],
        truth_items: list[PlateItem],
        predicted_classes: list[str],
        matches: list[tuple[int, int]]
    ) -> float:
    total = 0.0
    matched_predictions = set()

    for prediction_index, truth_index in matches:
        matched_predictions.add(prediction_index)
        predicted_class = predicted_classes[prediction_index]
        total += item_kcal(table, predicted_class, truth_items[truth_index].grams)

    for prediction_index, class_name in enumerate(predicted_classes):
        if prediction_index not in matched_predictions:
            total += item_kcal(table, class_name, table[class_name].default_portion_g)

    return total

def plate_errors(
        table: dict[str, Nutrition],
        truth_items: list[PlateItem],
        predicted_classes: list[str],
        matches: list[tuple[int, int]]
    ) -> dict:
    truth_total = truth_kcal(table, truth_items)
    default_total = default_portion_kcal(table, predicted_classes)
    oracle_total = oracle_urt_kcal(table, truth_items, predicted_classes, matches)

    return {
        "truth_kcal": truth_total,
        "default_portion_kcal": default_total,
        "oracle_urt_kcal": oracle_total,
        "default_portion_error": default_total - truth_total,
        "oracle_urt_error": oracle_total - truth_total
    }

def summarize_plates(plates: list[dict]) -> dict:
    summary = {"plates": len(plates), "status": PROVISIONAL_MARK}

    for mode in ("default_portion", "oracle_urt"):
        errors = np.array([plate[f"{mode}_error"] for plate in plates])
        truths = np.array([plate["truth_kcal"] for plate in plates])
        percentage_errors = np.abs(errors) / np.maximum(truths, 1.0)
        summary[mode] = {
            "mean_absolute_error_kcal": float(np.abs(errors).mean()),
            "mean_signed_error_kcal": float(errors.mean()),
            "mean_absolute_percentage_error": float(percentage_errors.mean())
        }

    return summary

@dataclass(frozen=True)
class PlateOutcome:
    meal_type: str
    cluster: str
    default_error_share: float
    oracle_error_share: float

def read_negative_confidence(index: int, predictions: list[dict]) -> float:
    return -float(predictions[index].get("confidence", 0.0))

def find_free_truth(class_id: str, truth_classes: list[str], taken: set[int]) -> int | None:
    for truth_index, truth_class in enumerate(truth_classes):
        if truth_index in taken:
            continue

        if truth_class == class_id:
            return truth_index

    return None

def match_items_by_class(
        truth_classes: list[str],
        predictions: list[dict]
    ) -> list[tuple[int, int]]:
    ranking = partial(read_negative_confidence, predictions=predictions)
    order = sorted(range(len(predictions)), key=ranking)
    taken = set()
    pairs = []

    for prediction_index in order:
        class_id = predictions[prediction_index]["class_id"]
        truth_index = find_free_truth(class_id, truth_classes, taken)

        if truth_index is None:
            continue

        taken.add(truth_index)
        pairs.append((prediction_index, truth_index))

    return sorted(pairs)

def is_priceable(plate: dict, table: dict[str, Nutrition]) -> bool:
    if not plate["items"]:
        return False

    for item in plate["items"]:
        if item["grams"] is None:
            return False

        if item["class_id"] not in table:
            return False

    return True

def keep_priced_predictions(
        predictions: list[dict],
        table: dict[str, Nutrition]
    ) -> tuple[list[dict], dict[int, int]]:
    priced = []
    remap = {}

    for index, prediction in enumerate(predictions):
        if prediction["class_id"] in table:
            remap[index] = len(priced)
            priced.append(prediction)

    return priced, remap

def remap_matches(
        matches: list[tuple[int, int]],
        remap: dict[int, int]
    ) -> list[tuple[int, int]]:
    remapped = []

    for prediction_index, truth_index in matches:
        if prediction_index in remap:
            remapped.append((remap[prediction_index], truth_index))

    return remapped

def build_plate_outcome(
        plate: dict,
        predictions: list[dict],
        table: dict[str, Nutrition],
        given_matches: list[tuple[int, int]] | None
    ) -> PlateOutcome:
    truth_items = []

    for item in plate["items"]:
        truth_items.append(PlateItem(item["class_id"], float(item["grams"])))

    priced, remap = keep_priced_predictions(predictions, table)
    predicted_classes = [prediction["class_id"] for prediction in priced]

    if given_matches is None:
        truth_classes = [item.class_name for item in truth_items]
        matches = match_items_by_class(truth_classes, priced)
    else:
        matches = remap_matches(given_matches, remap)

    errors = plate_errors(table, truth_items, predicted_classes, matches)
    denominator = max(errors["truth_kcal"], MIN_TRUTH_KCAL)
    cluster = plate.get("session_id") or plate["plate_id"]

    return PlateOutcome(
        meal_type=plate["meal_type"],
        cluster=str(cluster),
        default_error_share=abs(errors["default_portion_error"]) / denominator,
        oracle_error_share=abs(errors["oracle_urt_error"]) / denominator
    )

def build_kcal_block(outcomes: list[PlateOutcome], excluded: int) -> dict:
    if not outcomes:
        return {
            "n": 0,
            "excluded": excluded,
            "mape_default": None,
            "mape_oracle": None,
            "mape_default_ci95": None,
            "mape_oracle_ci95": None
        }

    default_shares = np.array([outcome.default_error_share for outcome in outcomes])
    oracle_shares = np.array([outcome.oracle_error_share for outcome in outcomes])
    clusters = np.array([outcome.cluster for outcome in outcomes])
    default_low, default_high = cluster_bootstrap_interval(default_shares, clusters, np.mean)
    oracle_low, oracle_high = cluster_bootstrap_interval(oracle_shares, clusters, np.mean)

    return {
        "n": len(outcomes),
        "excluded": excluded,
        "mape_default": float(default_shares.mean()),
        "mape_oracle": float(oracle_shares.mean()),
        "mape_default_ci95": [default_low, default_high],
        "mape_oracle_ci95": [oracle_low, oracle_high]
    }

def evaluate_kcal(
        plates: list[dict],
        predictions: dict[str, list[dict]],
        table: dict[str, Nutrition],
        *,
        matches: dict[str, list[tuple[int, int]]] | None = None
    ) -> dict:
    outcomes = {meal_type: [] for meal_type in MEAL_TYPES}
    excluded = {meal_type: 0 for meal_type in MEAL_TYPES}

    for plate in plates:
        meal_type = plate["meal_type"]

        if meal_type not in MEAL_TYPES:
            raise ValueError(
                f"expected meal_type in {list(MEAL_TYPES)}, found {meal_type!r} "
                f"for plate {plate['plate_id']}"
            )

        if not is_priceable(plate, table):
            excluded[meal_type] += 1
            continue

        plate_predictions = predictions.get(plate["plate_id"], [])
        given = None

        if matches is not None:
            given = matches.get(plate["plate_id"], [])

        outcomes[meal_type].append(build_plate_outcome(plate, plate_predictions, table, given))

    return {
        MEAL_SINGLE: build_kcal_block(outcomes[MEAL_SINGLE], excluded[MEAL_SINGLE]),
        MEAL_COMPOSED: build_kcal_block(outcomes[MEAL_COMPOSED], excluded[MEAL_COMPOSED]),
        "thresholds": {
            "single_default": THRESHOLD_SINGLE_DEFAULT,
            "composed_default": THRESHOLD_COMPOSED_DEFAULT,
            "oracle": THRESHOLD_ORACLE
        }
    }

def parse_grams(text: str | None) -> float | None:
    if text is None:
        return None

    cleaned = text.strip()

    if not cleaned:
        return None

    return float(cleaned)

def is_kept_meal_row(row: dict) -> bool:
    if not (row.get("plate_id") or "").strip():
        return False

    if not (row.get(LABEL_COLUMN) or "").strip():
        return False

    return (row.get("review_status") or "").strip() != REVIEW_EXCLUDE

def infer_meal_type(plate: dict) -> str:
    if plate["meal_type"]:
        return plate["meal_type"]

    if len(plate["items"]) > 1:
        return MEAL_COMPOSED

    return MEAL_SINGLE

def load_plates_csv(path: Path) -> list[dict]:
    plates = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if not is_kept_meal_row(row):
                continue

            plate_id = row["plate_id"].strip()
            plate = plates.setdefault(
                plate_id,
                {
                    "plate_id": plate_id,
                    "session_id": (row.get("session_id") or plate_id).strip(),
                    "meal_type": (row.get("meal_type") or "").strip(),
                    "items": []
                }
            )
            plate["items"].append(
                {
                    "class_id": row[LABEL_COLUMN].strip(),
                    "grams": parse_grams(row.get(GRAMS_COLUMN)),
                    "urt": None
                }
            )

    records = list(plates.values())

    for plate in records:
        plate["meal_type"] = infer_meal_type(plate)

    return records
