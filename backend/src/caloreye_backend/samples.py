import json
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from caloreye.contracts import FROZEN_NONFOOD_TEST, FROZEN_REGISTRY_PATH, ORIGIN_GT_BOX
from caloreye.data.frozen import frozen_path, read_text_lines
from caloreye.evalx.slices import resolve_image_path
from caloreye.paths import get_data_root_dir
from caloreye.preprocess import load_image_rgb

from caloreye_backend.pipeline import DemoPipeline, build_default_pipeline
from caloreye_backend.schema import DemoResult

DEFAULT_SAMPLES_DIR = Path(".orchestration/demo/samples")
MULTI_ITEM_TARGET = 4
SINGLE_ITEM_TARGET = 4
MULTI_ITEM_MIN_BOXES = 3
PALETTE_BGR = (
    (60, 180, 75),
    (255, 130, 0),
    (0, 190, 255),
    (180, 60, 240),
    (75, 25, 230),
    (240, 240, 70)
)
OUTLINE_THICKNESS = 3
FONT_SCALE = 0.65
TEXT_THICKNESS = 2
JSON_INDENT = 2
MIN_POLYGON_POINTS = 3

def select_sample_images(data_root: Path) -> list[tuple[str, Path]]:
    test_crops = pl.read_parquet(
        frozen_path(data_root, "s2_test_web", FROZEN_REGISTRY_PATH),
        columns=["image_id", "path", "origin"]
    ).filter(pl.col("origin") == ORIGIN_GT_BOX)
    counts = test_crops.group_by("image_id").agg(
        pl.len().alias("box_count"),
        pl.first("path").alias("path")
    ).sort("image_id")

    multi_rows = counts.filter(pl.col("box_count") >= MULTI_ITEM_MIN_BOXES).head(MULTI_ITEM_TARGET)
    single_rows = counts.filter(pl.col("box_count") == 1).head(SINGLE_ITEM_TARGET)
    selected = []

    for row in multi_rows.iter_rows(named=True):
        selected.append(("multi", resolve_image_path(data_root, row["path"])))

    for row in single_rows.iter_rows(named=True):
        selected.append(("single", resolve_image_path(data_root, row["path"])))

    nonfood_lines = read_text_lines(
        frozen_path(data_root, FROZEN_NONFOOD_TEST, FROZEN_REGISTRY_PATH)
    )

    if nonfood_lines:
        selected.append(("nonfood", resolve_image_path(data_root, nonfood_lines[0])))

    return selected

def draw_overlay(image_rgb: np.ndarray, result: DemoResult) -> np.ndarray:
    canvas = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    for index, item in enumerate(result.items):
        color = PALETTE_BGR[index % len(PALETTE_BGR)]

        if len(item.mask_polygon) >= MIN_POLYGON_POINTS:
            points = np.array(item.mask_polygon, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [points], True, color, OUTLINE_THICKNESS)
        else:
            x0, y0, x1, y1 = [int(round(coord)) for coord in item.box]
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, OUTLINE_THICKNESS)

        anchor_x = max(4, int(round(item.box[0])))
        anchor_y = max(24, int(round(item.box[1])) + 22)
        tag = f"#{index + 1} {item.label}"

        if item.kcal is not None:
            tag = f"{tag} ({item.kcal:.0f} kcal)"

        cv2.putText(
            canvas,
            tag,
            (anchor_x, anchor_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            (0, 0, 0),
            TEXT_THICKNESS + 2,
            cv2.LINE_AA
        )
        cv2.putText(
            canvas,
            tag,
            (anchor_x, anchor_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            color,
            TEXT_THICKNESS,
            cv2.LINE_AA
        )

    return canvas

def format_sample_row(
        sample_index: int,
        kind: str,
        overlay_name: str,
        result: DemoResult
    ) -> str:
    labels = ", ".join(item.label for item in result.items) or "none"
    kcals = ", ".join(
        f"{item.kcal:.0f}" if item.kcal is not None else "unknown"
        for item in result.items
    ) or "-"
    total_kcal = result.total.get("kcal", 0.0)

    return (
        f"| {sample_index} ({kind}) | [{overlay_name}]({overlay_name}) | "
        f"{len(result.items)} | {labels} | {kcals} | {total_kcal:.0f} | pending visual check |"
    )

def run_samples(
        output_dir: Path = DEFAULT_SAMPLES_DIR,
        data_root: Path | None = None,
        pipeline: DemoPipeline | None = None,
        unknown_threshold: float = 0.0
    ) -> list[str]:
    resolved_root = data_root or get_data_root_dir()
    active_pipeline = pipeline or build_default_pipeline(
        resolved_root,
        unknown_threshold=unknown_threshold
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = select_sample_images(resolved_root)
    lines = [
        "# CalorEye Demo Samples",
        "",
        "| Sample | Overlay | Items | Labels | Item kcal | Total kcal | Visual check (visual check by agent, not ground truth) |",
        "|---|---|---|---|---|---|---|"
    ]
    report_lines = []

    for index, (kind, image_path) in enumerate(selected, start=1):
        result = active_pipeline.analyze(image_path, include_mask=True)
        overlay_name = f"{index}_overlay.png"
        result_name = f"{index}_result.json"
        image_rgb = load_image_rgb(image_path)
        overlay = draw_overlay(image_rgb, result)
        cv2.imwrite(str(output_dir / overlay_name), overlay)
        (output_dir / result_name).write_text(
            json.dumps(result.to_dict(), indent=JSON_INDENT) + "\n",
            encoding="utf-8"
        )
        lines.append(format_sample_row(index, kind, overlay_name, result))
        report_lines.append(
            f"sample {index} ({kind}): {len(result.items)} items, "
            f"total={result.total['kcal']} kcal, {result.timing_ms}"
        )

    (output_dir / "samples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return report_lines
