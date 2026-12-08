import argparse
import csv
import random
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from PIL import Image, ImageDraw, ImageOps
from pycocotools import mask as mask_utils

from caloreye.contracts import (
    CLASS_OTHER_FOOD,
    SPLIT_CALIB,
    SPLIT_TEST_WEB,
)
from caloreye.data.instance_labels import (
    ACQUISITION_DIR_NAME,
    CROP_CLASS_IDS,
    CROP_LABEL_COLUMNS,
    STORE_DIR_NAME,
    find_missing_columns,
    list_food_instances,
    load_split_frame,
    margin_box,
    read_crop_labels,
)
from caloreye.data.store import iter_store_images
from caloreye.data.triage_decide import wilson_interval
from caloreye.labelspace import PILOT_CLASS_SOURCE_IDS
from caloreye.paths import get_data_root_dir
from caloreye.preprocess import load_image_rgb

AUDIT_SPLITS = (SPLIT_CALIB, SPLIT_TEST_WEB)
GOLD_DIR_NAME = "gold"
SHEET_DIR_NAME = "sheets"
LABELS_RELATIVE_PATH = Path(STORE_DIR_NAME) / "instance_labels.parquet"
MASK_TEMPLATE_NAME = "mask_audit_template.csv"
SECOND_PASS_NAME = "mask_audit_second_pass.csv"
CROP_TEMPLATE_NAME = "crop_labels_template.csv"
MASK_GOLD_NAME = "mask_audit.csv"
CROP_GOLD_NAME = "crop_labels.csv"
MASK_COUNT = 300
SECOND_PASS_IMAGES = 20
PLATE_AREA_FRACTION = 0.35
MASK_PLATE = "plate"
MASK_PIECE = "piece"
DECISION_ACCEPT = "accept"
DECISION_REJECT = "reject"
DECISIONS = (DECISION_ACCEPT, DECISION_REJECT)
REJECT_REASONS = ("merged_items", "split_piece", "not_food", "partial", "plate_or_bowl")
MERGE_SPLIT_REASONS = ("merged_items", "split_piece")
MASK_TEMPLATE_COLUMNS = (
    "image_id",
    "annotation_id",
    "tile",
    "sheet",
    "reviewer",
    "decision",
    "reason",
    "reviewed_utc"
)
MASK_GOLD_COLUMNS = (
    "image_id",
    "annotation_id",
    "reviewer",
    "decision",
    "reason",
    "reviewed_utc"
)
CROP_TEMPLATE_COLUMNS = CROP_LABEL_COLUMNS + ("sheet", "tile")
SECOND_PASS_COLUMNS = MASK_TEMPLATE_COLUMNS + ("second_pass",)
SHEET_COLUMNS = 6
SHEET_ROWS = 5
SHEET_SIZE = SHEET_COLUMNS * SHEET_ROWS
TILE_SIZE = 320
CAPTION_HEIGHT = 24
SHEET_QUALITY = 88
BACKGROUND = (25, 25, 25)
CAPTION_COLOR = (255, 240, 60)
OUTLINE_COLOR = (255, 40, 40)
OUTLINE_WIDTH = 2
TINT_ALPHA = 0.25
NUMBER_BOX = (0, 0, 44, 22)
NUMBER_ORIGIN = (6, 4)
CAPTION_OFFSET = (3, 5)
TRUE_TEXT = "true"
MAX_REPORTED_PROBLEMS = 10

@dataclass
class SheetOutput:
    template_path: Path
    sheet_paths: list[Path]
    row_count: int
    second_pass_path: Path | None = None

class ImageCache:
    def __init__(self, acquisition_dir: Path):
        self.acquisition_dir = acquisition_dir
        self.last_path = None
        self.last_image = None

    def get(self, relative_path: str) -> np.ndarray:
        if relative_path != self.last_path:
            self.last_image = load_image_rgb(self.acquisition_dir / relative_path)
            self.last_path = relative_path

        return self.last_image

def classify_mask(area_fraction: float) -> str:
    if area_fraction >= PLATE_AREA_FRACTION:
        return MASK_PLATE

    return MASK_PIECE

def pick_best_stratum(
        sizes: dict[tuple, int],
        quota: dict[tuple, int],
        ideal: dict[tuple, float]
    ) -> tuple:
    best_key = None
    best_gap = None

    for key in sorted(sizes):
        if quota[key] >= sizes[key]:
            continue

        gap = ideal[key] - quota[key]

        if best_gap is None or gap > best_gap:
            best_key = key
            best_gap = gap

    return best_key

def allocate_quota(sizes: dict[tuple, int], count: int) -> dict[tuple, int]:
    if sum(sizes.values()) <= count:
        return dict(sizes)

    ranked = sorted(sizes, key=lambda key: (-sizes[key], key))

    if count < len(ranked):
        return {key: 1 for key in ranked[:count]}

    total = sum(sizes.values())
    ideal = {key: count * sizes[key] / total for key in ranked}
    quota = {key: 1 for key in ranked}

    while sum(quota.values()) < count:
        quota[pick_best_stratum(sizes, quota, ideal)] += 1

    return quota

def list_audit_candidates(data_root: Path) -> list[dict]:
    splits = load_split_frame(data_root)
    audit_ids = set(splits.filter(pl.col("split").is_in(AUDIT_SPLITS))["image_id"].to_list())
    candidates = []

    for image in iter_store_images(data_root / STORE_DIR_NAME, audit_ids):
        for instance in list_food_instances(image):
            candidates.append(
                {
                    "image_id": image.record["image_id"],
                    "annotation_id": instance["id"],
                    "source_id": image.record["source_id"],
                    "mask_type": classify_mask(instance["area_fraction"])
                }
            )

    return candidates

def sample_masks(candidates: list[dict], count: int, seed: int) -> list[dict]:
    strata = {}

    for candidate in candidates:
        key = (candidate["source_id"], candidate["mask_type"])
        strata.setdefault(key, []).append(candidate)

    sizes = {key: len(items) for key, items in strata.items()}
    quota = allocate_quota(sizes, count)
    generator = random.Random(seed)
    chosen = []

    for key in sorted(quota):
        ordered = sorted(strata[key], key=lambda item: item["annotation_id"])
        chosen.extend(generator.sample(ordered, quota[key]))

    chosen.sort(key=lambda item: item["annotation_id"])
    generator.shuffle(chosen)

    return chosen

def sheet_dimensions() -> tuple[int, int]:
    width = SHEET_COLUMNS * TILE_SIZE
    height = SHEET_ROWS * (TILE_SIZE + CAPTION_HEIGHT)

    return width, height

def decode_mask(segmentation: dict) -> np.ndarray:
    encoded = {"size": segmentation["size"], "counts": segmentation["counts"].encode("ascii")}

    return mask_utils.decode(encoded)

def draw_mask_overlay(image_rgb: np.ndarray, segmentation: dict) -> Image.Image:
    mask = decode_mask(segmentation)
    image_height, image_width = image_rgb.shape[:2]
    scale = TILE_SIZE / max(image_width, image_height)
    size = (max(1, round(image_width * scale)), max(1, round(image_height * scale)))
    resized = cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)
    resized_mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    tinted = resized.astype(np.float32)
    tint = np.array(OUTLINE_COLOR, dtype=np.float32)
    selected = resized_mask > 0
    tinted[selected] = tinted[selected] * (1.0 - TINT_ALPHA) + tint * TINT_ALPHA
    canvas = np.ascontiguousarray(tinted.astype(np.uint8))
    contours, _ = cv2.findContours(resized_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.polylines(canvas, contours, True, OUTLINE_COLOR, OUTLINE_WIDTH)

    return Image.fromarray(canvas)

def pad_tile(image: Image.Image) -> Image.Image:
    return ImageOps.pad(image, (TILE_SIZE, TILE_SIZE), color=BACKGROUND)

def stamp_number(tile: Image.Image, number: int) -> None:
    draw = ImageDraw.Draw(tile)
    draw.rectangle(NUMBER_BOX, fill=BACKGROUND)
    draw.text(NUMBER_ORIGIN, str(number), fill=CAPTION_COLOR)

def compose_sheet(tiles: list[Image.Image], captions: list[str], output_path: Path) -> None:
    sheet = Image.new("RGB", sheet_dimensions(), BACKGROUND)
    draw = ImageDraw.Draw(sheet)

    for position, tile in enumerate(tiles):
        left = (position % SHEET_COLUMNS) * TILE_SIZE
        top = (position // SHEET_COLUMNS) * (TILE_SIZE + CAPTION_HEIGHT)
        sheet.paste(tile, (left, top))
        caption_origin = (left + CAPTION_OFFSET[0], top + TILE_SIZE + CAPTION_OFFSET[1])
        draw.text(caption_origin, captions[position], fill=CAPTION_COLOR)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".tmp")
    sheet.save(temporary_path, format="JPEG", quality=SHEET_QUALITY)
    temporary_path.replace(output_path)

def write_csv_rows(output_path: Path, columns: tuple, rows: list[dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(output_path)

def check_free_path(output_path: Path) -> None:
    if output_path.exists():
        raise FileExistsError(f"expected no file at {output_path}, found one; move it to keep both")

def load_selected_masks(data_root: Path, chosen: list[dict]) -> dict[str, dict]:
    wanted = {item["annotation_id"] for item in chosen}
    image_ids = {item["image_id"] for item in chosen}
    selected = {}

    for image in iter_store_images(data_root / STORE_DIR_NAME, image_ids):
        for instance in list_food_instances(image):
            if instance["id"] in wanted:
                selected[instance["id"]] = {"record": image.record, "instance": instance}

    return selected

def locate_tile(position: int) -> tuple[int, int]:
    return position // SHEET_SIZE + 1, position % SHEET_SIZE + 1

def pick_second_pass_rows(rows: list[dict], image_total: int) -> list[dict]:
    first_images = []

    for row in rows:
        if row["image_id"] not in first_images:
            first_images.append(row["image_id"])

    keep = set(first_images[:image_total])
    picked = []

    for row in rows:
        if row["image_id"] in keep:
            picked.append({**row, "second_pass": TRUE_TEXT})

    return picked

def render_mask_sheets(
        data_root: Path,
        output_dir: Path,
        chosen: list[dict],
        selected: dict[str, dict]
    ) -> list[Path]:
    cache = ImageCache(data_root / ACQUISITION_DIR_NAME)
    sheet_paths = []

    for start in range(0, len(chosen), SHEET_SIZE):
        tiles = []
        captions = []

        for offset, item in enumerate(chosen[start:start + SHEET_SIZE]):
            found = selected[item["annotation_id"]]
            image_rgb = cache.get(found["record"]["path"])
            tile = pad_tile(draw_mask_overlay(image_rgb, found["instance"]["segmentation"]))
            stamp_number(tile, offset + 1)
            tiles.append(tile)
            captions.append(f"{item['source_id']}|{item['mask_type']}|{item['image_id'][:14]}")

        sheet_path = output_dir / f"masks-{start // SHEET_SIZE + 1:02d}.jpg"
        compose_sheet(tiles, captions, sheet_path)
        sheet_paths.append(sheet_path)

    return sheet_paths

def write_mask_audit(
        data_root: Path,
        output_dir: Path,
        *,
        count: int = MASK_COUNT,
        seed: int = 0,
        second_pass_images: int = SECOND_PASS_IMAGES
    ) -> SheetOutput:
    template_path = output_dir / MASK_TEMPLATE_NAME
    second_pass_path = output_dir / SECOND_PASS_NAME
    check_free_path(template_path)
    check_free_path(second_pass_path)
    candidates = list_audit_candidates(data_root)
    chosen = sample_masks(candidates, count, seed)
    selected = load_selected_masks(data_root, chosen)
    rows = []

    for position, item in enumerate(chosen):
        sheet, tile = locate_tile(position)
        rows.append(
            {
                "image_id": item["image_id"],
                "annotation_id": item["annotation_id"],
                "tile": tile,
                "sheet": sheet,
                "reviewer": "",
                "decision": "",
                "reason": "",
                "reviewed_utc": ""
            }
        )

    sheet_paths = render_mask_sheets(data_root, output_dir, chosen, selected)
    write_csv_rows(template_path, MASK_TEMPLATE_COLUMNS, rows)
    second_rows = pick_second_pass_rows(rows, second_pass_images)
    write_csv_rows(second_pass_path, SECOND_PASS_COLUMNS, second_rows)

    return SheetOutput(template_path, sheet_paths, len(rows), second_pass_path)

def propose_crop_class(class_id: str) -> str:
    if class_id in CROP_CLASS_IDS:
        return class_id

    return CLASS_OTHER_FOOD

def list_crop_rows(data_root: Path, labels_path: Path) -> list[dict]:
    splits = load_split_frame(data_root)
    is_pilot = pl.col("source_id").is_in(PILOT_CLASS_SOURCE_IDS)
    is_target = (pl.col("split") == SPLIT_TEST_WEB) & is_pilot
    image_ids = set(splits.filter(is_target)["image_id"].to_list())
    labels = pl.read_parquet(labels_path).to_dicts()
    label_by_id = {label["annotation_id"]: label for label in labels}
    rows = []

    for image in iter_store_images(data_root / STORE_DIR_NAME, image_ids):
        for instance in list_food_instances(image):
            label = label_by_id.get(instance["id"])

            if label is None:
                continue

            rows.append({"record": image.record, "instance": instance, "label": label})

    rows.sort(key=lambda row: (not row["label"]["cl_flag"], row["instance"]["id"]))

    return rows

def crop_tile(image_rgb: np.ndarray, record: dict, instance: dict) -> Image.Image:
    left, top, right, bottom = margin_box(image_rgb, record, instance)

    return pad_tile(Image.fromarray(image_rgb[top:bottom, left:right]))

def render_crop_sheets(
        data_root: Path,
        output_dir: Path,
        rows: list[dict]
    ) -> list[Path]:
    cache = ImageCache(data_root / ACQUISITION_DIR_NAME)
    sheet_paths = []

    for start in range(0, len(rows), SHEET_SIZE):
        tiles = []
        captions = []

        for offset, row in enumerate(rows[start:start + SHEET_SIZE]):
            image_rgb = cache.get(row["record"]["path"])
            tile = crop_tile(image_rgb, row["record"], row["instance"])
            stamp_number(tile, offset + 1)
            tiles.append(tile)
            flag_text = ""

            if row["label"]["cl_flag"]:
                flag_text = "|FLAG"

            captions.append(f"{propose_crop_class(row['label']['class_id'])}{flag_text}")

        sheet_path = output_dir / f"crops-{start // SHEET_SIZE + 1:03d}.jpg"
        compose_sheet(tiles, captions, sheet_path)
        sheet_paths.append(sheet_path)

    return sheet_paths

def write_crop_label_sheets(
        data_root: Path,
        output_dir: Path,
        labels_path: Path
    ) -> SheetOutput:
    template_path = output_dir / CROP_TEMPLATE_NAME
    check_free_path(template_path)
    rows = list_crop_rows(data_root, labels_path)
    sheet_paths = render_crop_sheets(data_root, output_dir, rows)
    template_rows = []

    for position, row in enumerate(rows):
        sheet, tile = locate_tile(position)
        label = row["label"]
        template_rows.append(
            {
                "image_id": row["record"]["image_id"],
                "annotation_id": row["instance"]["id"],
                "reviewer": "",
                "class_id": propose_crop_class(label["class_id"]),
                "teacher_class_id": label["teacher_class_id"],
                "teacher_conf": f"{label['teacher_conf']:.4f}",
                "reviewed_utc": "",
                "sheet": sheet,
                "tile": tile
            }
        )

    write_csv_rows(template_path, CROP_TEMPLATE_COLUMNS, template_rows)

    return SheetOutput(template_path, sheet_paths, len(template_rows))

def read_csv_rows(csv_path: Path, columns: tuple) -> list[dict]:
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = find_missing_columns(list(reader.fieldnames or []), columns)

        if missing:
            raise ValueError(f"expected columns {list(columns)} in {csv_path}, missing {missing}")

        rows = []

        for row in reader:
            rows.append({name: (row[name] or "").strip() for name in columns})

    return rows

def find_mask_row_problems(rows: list[dict]) -> list[str]:
    problems = []
    seen = set()

    for row in rows:
        name = row["annotation_id"]

        if name in seen:
            problems.append(f"{name}: duplicate annotation_id")

        seen.add(name)

        if row["decision"] not in DECISIONS:
            problems.append(f"{name}: decision {row['decision']!r}, expected one of {list(DECISIONS)}")
        elif row["decision"] == DECISION_ACCEPT and row["reason"]:
            problems.append(f"{name}: an accepted mask needs an empty reason, found {row['reason']!r}")
        elif row["decision"] == DECISION_REJECT and row["reason"] not in REJECT_REASONS:
            problems.append(f"{name}: reason {row['reason']!r}, expected one of {list(REJECT_REASONS)}")

        if not row["reviewer"]:
            problems.append(f"{name}: empty reviewer")

    return problems

def read_mask_rows(csv_path: Path) -> list[dict]:
    rows = read_csv_rows(csv_path, MASK_GOLD_COLUMNS)
    problems = find_mask_row_problems(rows)

    if problems:
        shown = problems[:MAX_REPORTED_PROBLEMS]
        raise ValueError(f"expected valid audit rows in {csv_path}, found {len(problems)} problems: {shown}")

    return rows

def compute_kappa(first: list[str], second: list[str]) -> float:
    total = len(first)
    observed = sum(left == right for left, right in zip(first, second, strict=True)) / total
    first_counts = Counter(first)
    second_counts = Counter(second)
    expected = 0.0

    for decision in DECISIONS:
        expected += (first_counts[decision] / total) * (second_counts[decision] / total)

    if expected >= 1.0:
        return float(observed == 1.0)

    return (observed - expected) / (1.0 - expected)

def compare_second_pass(rows: list[dict], second_path: Path) -> dict | None:
    if not second_path.is_file():
        return None

    raw_rows = read_csv_rows(second_path, MASK_GOLD_COLUMNS)

    if not any(row["decision"] for row in raw_rows):
        return None

    second_rows = read_mask_rows(second_path)
    first_by_id = {row["annotation_id"]: row["decision"] for row in rows}
    first = []
    second = []

    for row in second_rows:
        if row["annotation_id"] in first_by_id:
            first.append(first_by_id[row["annotation_id"]])
            second.append(row["decision"])

    if not first:
        raise ValueError(f"expected second pass ids inside the audit, found none in {second_path}")

    agreement = sum(left == right for left, right in zip(first, second, strict=True)) / len(first)

    return {"pairs": len(first), "agreement": agreement, "kappa": compute_kappa(first, second)}

def ingest_mask_audit(csv_path: Path, second_pass_path: Path | None = None) -> dict:
    rows = read_mask_rows(csv_path)
    total = len(rows)
    accepted = sum(row["decision"] == DECISION_ACCEPT for row in rows)
    reasons = Counter()

    for row in rows:
        if row["reason"]:
            reasons[row["reason"]] += 1

    merge_split = sum(reasons[reason] for reason in MERGE_SPLIT_REASONS)
    lower, upper = wilson_interval(accepted, total)
    sibling_path = second_pass_path or csv_path.with_name(SECOND_PASS_NAME)

    return {
        "rows": total,
        "accepted": accepted,
        "accepted_share": accepted / total,
        "wilson_low": lower,
        "wilson_high": upper,
        "reason_histogram": dict(reasons),
        "merged_split_share": merge_split / total,
        "second_pass": compare_second_pass(rows, sibling_path)
    }

def ingest_crop_labels(csv_path: Path) -> pl.DataFrame:
    return read_crop_labels(csv_path)

def write_gold_file(gold_dir: Path, name: str, columns: tuple, rows: list[dict]) -> Path:
    gold_path = gold_dir / name
    check_free_path(gold_path)
    write_csv_rows(gold_path, columns, rows)

    return gold_path

def run_ingest(data_root: Path, kind: str, csv_path: Path) -> list[str]:
    gold_dir = data_root / GOLD_DIR_NAME

    if kind == "masks":
        summary = ingest_mask_audit(csv_path)
        rows = read_mask_rows(csv_path)
        gold_path = write_gold_file(gold_dir, MASK_GOLD_NAME, MASK_GOLD_COLUMNS, rows)
        share = summary["accepted_share"]

        return [
            f"wrote {gold_path}",
            f"accepted {summary['accepted']}/{summary['rows']} = {share:.3f}, "
            f"Wilson 95% {summary['wilson_low']:.3f}-{summary['wilson_high']:.3f}",
            f"reasons {summary['reason_histogram']}, merged+split {summary['merged_split_share']:.3f}",
            f"second pass {summary['second_pass']}"
        ]

    frame = ingest_crop_labels(csv_path)
    gold_path = write_gold_file(gold_dir, CROP_GOLD_NAME, CROP_LABEL_COLUMNS, frame.to_dicts())

    return [f"wrote {frame.height} crop labels to {gold_path}"]

def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(prog="caloreye label gold-sheets")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    parser.add_argument("--kind", choices=["masks", "crops"], default="masks")
    parser.add_argument("--count", type=int, default=MASK_COUNT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--second-pass-images", type=int, default=SECOND_PASS_IMAGES)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ingest", type=Path)
    arguments = parser.parse_args(argv)

    if arguments.ingest is not None:
        return run_ingest(arguments.data_root, arguments.kind, arguments.ingest)

    today = datetime.now(UTC).date().isoformat()
    output_dir = arguments.output_dir or arguments.data_root / GOLD_DIR_NAME / SHEET_DIR_NAME / today

    if arguments.kind == "masks":
        output = write_mask_audit(
            arguments.data_root,
            output_dir,
            count=arguments.count,
            seed=arguments.seed,
            second_pass_images=arguments.second_pass_images
        )
    else:
        labels_path = arguments.labels or arguments.data_root / LABELS_RELATIVE_PATH
        output = write_crop_label_sheets(arguments.data_root, output_dir, labels_path)

    return [
        f"wrote {len(output.sheet_paths)} sheets and {output.row_count} rows to {output.template_path}"
    ]
