import argparse
import json
import random
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from caloreye.data.clean import find_latest_flags
from caloreye.data.manifest import LATEST_MANIFEST_NAME, WORK_DIR_NAME
from caloreye.paths import get_data_root_dir
from caloreye.runs import start_run

TARGET_PER_DISH = 400
HOST_CAP_FRACTION = 0.10
FOOD101_HOST = "ethz.ch"
FOOD101_MAX_FRACTION = 0.5
FLAG_BELOW_SELECTED = 150
SELECTION_SEED = 0
SELECTION_PREFIX = "sam3-selection"
STORE_IMAGES_PATH = Path("store") / "images.json"
DATE_FORMAT = "%Y-%m-%d"
JSON_INDENT = 2

def pick_non_food101(candidates: list[dict], need: int, host_cap: int) -> list[dict]:
    chosen = []
    per_host = {}

    for row in candidates:
        if len(chosen) >= need:
            break

        if per_host.get(row["host"], 0) >= host_cap:
            continue

        per_host[row["host"]] = per_host.get(row["host"], 0) + 1
        chosen.append(row)

    return chosen

def pick_food101(candidates: list[dict], need: int, total: int, food101_total: int) -> list[dict]:
    chosen = []

    for row in candidates:
        if len(chosen) >= need:
            break

        grown_total = total + len(chosen) + 1
        grown_food101 = food101_total + len(chosen) + 1

        if grown_food101 > grown_total * FOOD101_MAX_FRACTION:
            break

        chosen.append(row)

    return chosen

def select_for_dish(
        rows: list[dict],
        labelled_total: int,
        labelled_food101: int,
        target: int,
        rng: random.Random
    ) -> list[dict]:
    need = target - labelled_total

    if need <= 0:
        return []

    shuffled = []
    seen_components = set()
    ordered = list(rows)
    rng.shuffle(ordered)

    for row in ordered:
        component = row.get("component")

        if component is not None and component in seen_components:
            continue

        if component is not None:
            seen_components.add(component)

        shuffled.append(row)

    non_food101 = []
    food101 = []

    for row in shuffled:
        if row["host"] == FOOD101_HOST:
            food101.append(row)
        else:
            non_food101.append(row)

    host_cap = max(1, int(target * HOST_CAP_FRACTION))
    first = pick_non_food101(non_food101, need, host_cap)
    total = labelled_total + len(first)
    second = pick_food101(food101, need - len(first), total, labelled_food101)

    return first + second

def attach_hosts(flags: pl.DataFrame, hosts: pl.DataFrame, dishes: list[str]) -> pl.DataFrame:
    kept = flags.filter(pl.col("keep") & pl.col("source_id").is_in(dishes))

    return kept.join(hosts, on="image_id", how="left").with_columns(pl.col("host").fill_null(""))

def find_cross_dish_clusters(manifest: pl.DataFrame) -> list[int]:
    spans = manifest.group_by("dup_cluster").agg(pl.col("source_id").n_unique().alias("dishes"))

    return spans.filter(pl.col("dishes") > 1)["dup_cluster"].to_list()

def drop_cross_dish_duplicates(joined: pl.DataFrame, manifest: pl.DataFrame) -> pl.DataFrame:
    conflicted = find_cross_dish_clusters(manifest)

    return joined.filter(~pl.col("dup_cluster").is_in(conflicted))

def find_latest_nearcopy(work_dir: Path) -> Path | None:
    candidates = sorted(work_dir.glob("nearcopy-*.parquet"))

    if not candidates:
        return None

    return candidates[-1]

def apply_nearcopy(joined: pl.DataFrame, nearcopy_path: Path | None) -> pl.DataFrame:
    if nearcopy_path is None:
        return joined

    groups = pl.read_parquet(nearcopy_path).select(["image_id", "source_id", "component", "component_dishes"])
    merged = joined.join(groups, on=["image_id", "source_id"], how="left")

    return merged.filter(pl.col("component_dishes").fill_null(1) <= 1)

def build_selection(
        joined: pl.DataFrame,
        labelled_ids: set[str],
        dishes: list[str],
        target: int,
        seed: int
    ) -> tuple[pl.DataFrame, list[dict]]:
    rng = random.Random(seed)
    selected = []
    report = []

    for dish in sorted(dishes):
        dish_rows = joined.filter(pl.col("source_id") == dish)
        open_rows = dish_rows.filter(~pl.col("image_id").is_in(list(labelled_ids))).to_dicts()
        labelled_total = dish_rows.filter(pl.col("image_id").is_in(list(labelled_ids))).height
        labelled_food101 = dish_rows.filter(
            pl.col("image_id").is_in(list(labelled_ids)) & (pl.col("host") == FOOD101_HOST)
        ).height
        chosen = select_for_dish(open_rows, labelled_total, labelled_food101, target, rng)
        non_food101_open = sum(1 for row in open_rows if row["host"] != FOOD101_HOST)
        report.append(
            {
                "source_id": dish,
                "kept": dish_rows.height,
                "labelled": labelled_total,
                "selected": len(chosen),
                "total_after": labelled_total + len(chosen),
                "non_food101_open": non_food101_open,
                "needs_more": labelled_total + len(chosen) < FLAG_BELOW_SELECTED
            }
        )

        for position, row in enumerate(chosen):
            selected.append(
                {
                    "image_id": row["image_id"],
                    "source_id": dish,
                    "host": row["host"],
                    "is_food101": row["host"] == FOOD101_HOST,
                    "rank": position
                }
            )

    frame = pl.DataFrame(
        selected,
        schema={
            "image_id": pl.String,
            "source_id": pl.String,
            "host": pl.String,
            "is_food101": pl.Boolean,
            "rank": pl.Int64
        }
    )

    return frame, report

def read_labelled_ids(data_root: Path) -> set[str]:
    images = json.loads((data_root / STORE_IMAGES_PATH).read_text(encoding="utf-8"))

    return {record["image_id"] for record in images}

def run_balance(data_root: Path, dish_path: Path, target: int, seed: int) -> list[str]:
    work_dir = data_root / WORK_DIR_NAME
    flags = pl.read_parquet(find_latest_flags(work_dir))
    manifest = pl.read_parquet(
        work_dir / LATEST_MANIFEST_NAME,
        columns=["image_id", "host", "dup_cluster", "source_id"]
    )
    hosts = manifest.select(["image_id", "host", "dup_cluster"]).unique(subset=["image_id", "dup_cluster"])
    dishes = json.loads(dish_path.read_text(encoding="utf-8"))
    joined = drop_cross_dish_duplicates(attach_hosts(flags, hosts, dishes), manifest)
    joined = apply_nearcopy(joined, find_latest_nearcopy(work_dir))
    selection, report = build_selection(joined, read_labelled_ids(data_root), dishes, target, seed)
    stamp = datetime.now(UTC).strftime(DATE_FORMAT)
    output_path = work_dir / f"{SELECTION_PREFIX}-{stamp}.parquet"
    selection.write_parquet(output_path)
    report_path = work_dir / f"{SELECTION_PREFIX}-{stamp}.json"
    report_path.write_text(json.dumps(report, indent=JSON_INDENT), encoding="utf-8")
    needs_more = [row["source_id"] for row in report if row["needs_more"]]
    totals = [row["total_after"] for row in report]

    return [
        f"selected {selection.height} images for {len(dishes)} dishes, target {target} per dish",
        f"labelled after selection: min {min(totals)}, max {max(totals)}",
        f"dishes below {FLAG_BELOW_SELECTED} after selection: {needs_more}",
        f"selection {output_path}",
        f"report {report_path}"
    ]

def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(prog="caloreye data balance")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    parser.add_argument("--dishes", type=Path, required=True)
    parser.add_argument("--target", type=int, default=TARGET_PER_DISH)
    parser.add_argument("--seed", type=int, default=SELECTION_SEED)
    arguments = parser.parse_args(argv)
    start_run("data-balance", {"target": arguments.target, "seed": arguments.seed})

    return run_balance(arguments.data_root, arguments.dishes, arguments.target, arguments.seed)
