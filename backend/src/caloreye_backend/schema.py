import json
from dataclasses import asdict, dataclass

STATUS_PROVISIONAL = "[provisional]"
STATUS_MISSING = "missing"
STATUS_UNKNOWN_ITEM = "unknown"
TOTAL_ROUND_DIGITS = 1

@dataclass(frozen=True)
class LabelScore:
    class_id: str
    label: str
    score: float

@dataclass(frozen=True)
class DemoItem:
    item_id: int
    box: list[float]
    mask_polygon: list[list[float]]
    class_id: str
    label: str
    label_en: str
    score: float
    top3: list[LabelScore]
    kcal: float | None
    grams: float | None
    protein_g: float | None
    carbs_g: float | None
    fat_g: float | None
    nutrition_status: str
    is_unknown: bool

@dataclass(frozen=True)
class DemoResult:
    image_width: int
    image_height: int
    items: list[DemoItem]
    total: dict[str, float | int]
    model_versions: dict[str, str]
    timing_ms: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

def add_optional_float(total: float, value: float | None) -> float:
    if value is None:
        return total

    return total + value

def build_total(items: list[DemoItem]) -> dict[str, float | int]:
    kcal_sum = 0.0
    protein_sum = 0.0
    carbs_sum = 0.0
    fat_sum = 0.0
    items_without_kcal = 0

    for item in items:
        if item.kcal is None:
            items_without_kcal += 1
        else:
            kcal_sum += item.kcal

        protein_sum = add_optional_float(protein_sum, item.protein_g)
        carbs_sum = add_optional_float(carbs_sum, item.carbs_g)
        fat_sum = add_optional_float(fat_sum, item.fat_g)

    return {
        "kcal": round(kcal_sum, TOTAL_ROUND_DIGITS),
        "protein_g": round(protein_sum, TOTAL_ROUND_DIGITS),
        "carbs_g": round(carbs_sum, TOTAL_ROUND_DIGITS),
        "fat_g": round(fat_sum, TOTAL_ROUND_DIGITS),
        "items_without_kcal": items_without_kcal
    }
