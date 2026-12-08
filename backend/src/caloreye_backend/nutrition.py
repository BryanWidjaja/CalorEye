import csv
from dataclasses import dataclass
from pathlib import Path

from caloreye_backend.schema import STATUS_MISSING

NUTRITION_V1_PATH = Path(__file__).resolve().parents[2] / "data" / "nutrition_v1.csv"
GRAMS_PER_HUNDRED = 100.0
REFERENCE_AREA_FRACTION = 0.25
MIN_PORTION_SCALE = 0.5
MAX_PORTION_SCALE = 2.0
ROUND_DIGITS = 1

@dataclass(frozen=True)
class NutritionEntry:
    class_id: str
    name_id: str
    name_en: str
    kcal_per_100g: float | None
    protein_g_per_100g: float | None
    carbs_g_per_100g: float | None
    fat_g_per_100g: float | None
    default_portion_g: float | None
    status: str
    source: str

def parse_optional_float(raw_value: str | None) -> float | None:
    if raw_value is None:
        return None

    cleaned = raw_value.strip()

    if not cleaned:
        return None

    return float(cleaned)

def load_nutrition_v1(csv_path: Path = NUTRITION_V1_PATH) -> dict[str, NutritionEntry]:
    entries = {}

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            class_id = row["class_id"].strip()
            entries[class_id] = NutritionEntry(
                class_id=class_id,
                name_id=row["name_id"].strip(),
                name_en=row["name_en"].strip(),
                kcal_per_100g=parse_optional_float(row.get("kcal_per_100g")),
                protein_g_per_100g=parse_optional_float(row.get("protein_g_per_100g")),
                carbs_g_per_100g=parse_optional_float(row.get("carbs_g_per_100g")),
                fat_g_per_100g=parse_optional_float(row.get("fat_g_per_100g")),
                default_portion_g=parse_optional_float(row.get("default_portion_g")),
                status=row["status"].strip(),
                source=row["source"].strip()
            )

    return entries

def scale_macro(per_100g: float | None, grams: float) -> float | None:
    if per_100g is None:
        return None

    return round(per_100g * grams / GRAMS_PER_HUNDRED, ROUND_DIGITS)

def estimate_portion_grams(
        entry: NutritionEntry | None,
        area_fraction: float,
        reference_area_fraction: float = REFERENCE_AREA_FRACTION
    ) -> float | None:
    if entry is None or entry.default_portion_g is None:
        return None

    if area_fraction <= 0.0 or reference_area_fraction <= 0.0:
        return round(entry.default_portion_g, ROUND_DIGITS)

    raw_scale = area_fraction / reference_area_fraction
    clipped_scale = min(MAX_PORTION_SCALE, max(MIN_PORTION_SCALE, raw_scale))

    return round(entry.default_portion_g * clipped_scale, ROUND_DIGITS)

def compute_item_nutrition(
        entry: NutritionEntry | None,
        grams: float | None
    ) -> dict[str, float | str | None]:
    if entry is None or entry.status == STATUS_MISSING or entry.kcal_per_100g is None:
        return {
            "kcal": None,
            "grams": grams,
            "protein_g": None,
            "carbs_g": None,
            "fat_g": None,
            "nutrition_status": STATUS_MISSING
        }

    if grams is None:
        return {
            "kcal": None,
            "grams": None,
            "protein_g": None,
            "carbs_g": None,
            "fat_g": None,
            "nutrition_status": STATUS_MISSING
        }

    return {
        "kcal": scale_macro(entry.kcal_per_100g, grams),
        "grams": round(grams, ROUND_DIGITS),
        "protein_g": scale_macro(entry.protein_g_per_100g, grams),
        "carbs_g": scale_macro(entry.carbs_g_per_100g, grams),
        "fat_g": scale_macro(entry.fat_g_per_100g, grams),
        "nutrition_status": entry.status
    }
