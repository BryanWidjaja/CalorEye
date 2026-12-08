import argparse
import hashlib
from pathlib import Path

import polars as pl

from caloreye.contracts import (
    EVAL_BUCKET_COUNT,
    EVAL_BUCKETS,
    GROUP_HASH_HEX_DIGITS,
    NEW_GROUP_EVAL_PERCENT,
    SPLIT_CALIB,
    SPLIT_QUARANTINE,
    SPLIT_TEST_WEB,
    SPLIT_TRAIN,
    SPLIT_VAL,
)
from caloreye.data.manifest import WORK_DIR_NAME
from caloreye.data.nearcopy import NEARCOPY_PREFIX
from caloreye.data.sam3_label import STORE_DIR_NAME
from caloreye.data.splits import compute_split_hash, find_root, load_kept_rows
from caloreye.data.store import load_image_records, store_hash
from caloreye.paths import get_data_root_dir
from caloreye.runs import start_run
from caloreye.taxonomy import PILOT_SOURCE_IDS

OUTPUT_NAME = "splits-v2.parquet"
OLD_SPLITS_PREFIX = "splits"
DATED_PATTERN = "{prefix}-????-??-??.parquet"
GROUP_ID_HEX_DIGITS = 15
PERCENT_SCALE = 100
POOL_SUFFIX = ":pool"
LINK_IMAGE = "image"
LINK_OLD_GROUP = "old_group"
LINK_COMPONENT = "component"
SPAN_SPLITS = (SPLIT_TRAIN, SPLIT_VAL, SPLIT_CALIB, SPLIT_TEST_WEB)
EVAL_SPLITS = (SPLIT_VAL, SPLIT_CALIB, SPLIT_TEST_WEB)
OUTPUT_COLUMNS = (
    "image_id",
    "path",
    "source_id",
    "host",
    "group_id",
    "group_key",
    "component",
    "old_split",
    "split",
    "is_cross_dish",
    "is_labelled"
)

def hash_text(text: str, digits: int) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:digits], 16)

def pick_eval_split(group_key: str) -> str:
    bucket = hash_text(group_key, GROUP_HASH_HEX_DIGITS) % EVAL_BUCKET_COUNT

    for split_name, buckets in EVAL_BUCKETS.items():
        if bucket in buckets:
            return split_name

    raise ValueError(f"expected bucket in {EVAL_BUCKETS}, found {bucket}")

def pick_group_split(group_key: str, old_split_names: set[str]) -> str:
    if SPLIT_TRAIN in old_split_names:
        return SPLIT_TRAIN

    if SPLIT_VAL in old_split_names:
        return pick_eval_split(group_key)

    pool_rank = hash_text(group_key + POOL_SUFFIX, GROUP_HASH_HEX_DIGITS) % PERCENT_SCALE

    if pool_rank < NEW_GROUP_EVAL_PERCENT:
        return pick_eval_split(group_key)

    return SPLIT_TRAIN

def link_rows(
        image_ids: list[str],
        old_groups: list[int | None],
        components: list[int | None]
    ) -> list[int]:
    parents = list(range(len(image_ids)))
    first_row = {}

    for row, image_id in enumerate(image_ids):
        link_keys = [(LINK_IMAGE, image_id)]

        if old_groups[row] is not None:
            link_keys.append((LINK_OLD_GROUP, old_groups[row]))

        if components[row] is not None:
            link_keys.append((LINK_COMPONENT, components[row]))

        for key in link_keys:
            if key not in first_row:
                first_row[key] = row
                continue

            root_a = find_root(parents, row)
            root_b = find_root(parents, first_row[key])

            if root_a != root_b:
                parents[max(root_a, root_b)] = min(root_a, root_b)

    return [find_root(parents, row) for row in range(len(image_ids))]

def collect_group_facts(
        roots: list[int],
        image_ids: list[str],
        old_splits: list[str | None]
    ) -> tuple[dict[int, str], dict[int, set[str]]]:
    group_keys = {}
    old_split_names = {}

    for root, image_id, old_split in zip(roots, image_ids, old_splits, strict=True):
        if root not in group_keys or image_id < group_keys[root]:
            group_keys[root] = image_id

        names = old_split_names.setdefault(root, set())

        if old_split is not None:
            names.add(old_split)

    return group_keys, old_split_names

def prepare_old_splits(old_splits: pl.DataFrame) -> pl.DataFrame:
    selected = old_splits.select(
        "image_id",
        pl.col("group_id").alias("old_group"),
        pl.col("split").alias("old_split")
    )
    ordered = selected.sort(["image_id", "old_split"])

    return ordered.unique(subset=["image_id"], keep="first", maintain_order=True)

def prepare_nearcopy(nearcopy: pl.DataFrame) -> pl.DataFrame:
    selected = nearcopy.select("image_id", "component", "component_dishes")
    ordered = selected.sort(["image_id", "component"])

    return ordered.unique(subset=["image_id"], keep="first", maintain_order=True)

def assign_rows(
        roots: list[int],
        old_splits: list[str | None],
        group_keys: dict[int, str],
        old_split_names: dict[int, set[str]]
    ) -> dict[str, list]:
    group_splits = {}

    for root, group_key in group_keys.items():
        group_splits[root] = pick_group_split(group_key, old_split_names[root])

    facts = {"group_key": [], "group_id": [], "split": []}

    for root, old_split in zip(roots, old_splits, strict=True):
        row_split = group_splits[root]

        if row_split == SPLIT_TRAIN and old_split == SPLIT_VAL:
            row_split = SPLIT_QUARANTINE

        facts["group_key"].append(group_keys[root])
        facts["group_id"].append(hash_text(group_keys[root], GROUP_ID_HEX_DIGITS))
        facts["split"].append(row_split)

    return facts

def flag_train_nearcopies(joined: pl.DataFrame) -> pl.DataFrame:
    train_rows = joined.filter((pl.col("old_split") == SPLIT_TRAIN) & pl.col("component").is_not_null())
    train_components = train_rows["component"].unique().implode()
    is_val = pl.col("old_split") == SPLIT_VAL
    touches_train = pl.col("component").is_in(train_components).fill_null(False)

    return joined.with_columns((is_val & touches_train).alias("is_quarantined"))

def mask_quarantined(values: list, is_quarantined: list[bool]) -> list:
    masked = []

    for value, quarantined in zip(values, is_quarantined, strict=True):
        if quarantined:
            masked.append(None)
        else:
            masked.append(value)

    return masked

def apply_quarantine(split_names: list[str], is_quarantined: list[bool]) -> list[str]:
    updated = []

    for split_name, quarantined in zip(split_names, is_quarantined, strict=True):
        if quarantined:
            updated.append(SPLIT_QUARANTINE)
        else:
            updated.append(split_name)

    return updated

def build_split_v2_frame(
        kept: pl.DataFrame,
        old_splits: pl.DataFrame,
        nearcopy: pl.DataFrame,
        labelled_ids: set[str]
    ) -> pl.DataFrame:
    joined = kept.select("image_id", "path", "source_id", "host")
    joined = joined.join(prepare_old_splits(old_splits), on="image_id", how="left")
    joined = joined.join(prepare_nearcopy(nearcopy), on="image_id", how="left")
    joined = joined.sort(["image_id", "path"])
    joined = flag_train_nearcopies(joined)
    image_ids = joined["image_id"].to_list()
    old_splits_column = joined["old_split"].to_list()
    is_quarantined = joined["is_quarantined"].to_list()
    link_groups = mask_quarantined(joined["old_group"].to_list(), is_quarantined)
    link_components = mask_quarantined(joined["component"].to_list(), is_quarantined)
    roots = link_rows(image_ids, link_groups, link_components)
    group_keys, old_split_names = collect_group_facts(roots, image_ids, old_splits_column)
    row_facts = assign_rows(roots, old_splits_column, group_keys, old_split_names)
    row_facts["split"] = apply_quarantine(row_facts["split"], is_quarantined)

    framed = joined.with_columns(
        pl.Series("group_key", row_facts["group_key"], dtype=pl.String),
        pl.Series("group_id", row_facts["group_id"], dtype=pl.Int64),
        pl.Series("split", row_facts["split"], dtype=pl.String),
        pl.Series("is_labelled", [image_id in labelled_ids for image_id in image_ids]),
        (pl.col("component_dishes") > 1).fill_null(False).alias("is_cross_dish")
    )

    return framed.select(list(OUTPUT_COLUMNS))

def count_spans(frame: pl.DataFrame, column: str) -> int:
    spans = frame.group_by(column).agg(pl.col("split").n_unique().alias("spans"))

    return spans.filter(pl.col("spans") > 1).height

def find_split_violations(frame: pl.DataFrame) -> list[str]:
    problems = []
    spanning = frame.filter(pl.col("split").is_in(list(SPAN_SPLITS)))
    group_spans = count_spans(spanning, "group_id")

    if group_spans:
        problems.append(f"{group_spans} groups span more than one of {SPAN_SPLITS}")

    component_spans = count_spans(spanning.filter(pl.col("component").is_not_null()), "component")

    if component_spans:
        message = f"{component_spans} near-copy components span more than one of {SPAN_SPLITS}"
        problems.append(message)

    quarantined = frame.filter(pl.col("split") == SPLIT_QUARANTINE)
    trained = frame.filter(pl.col("split") == SPLIT_TRAIN)
    by_group = quarantined.join(trained.select("group_id").unique(), on="group_id", how="semi")
    train_components = trained.filter(pl.col("component").is_not_null()).select("component").unique()
    by_component = quarantined.join(train_components, on="component", how="semi")
    explained = pl.concat([by_group.select("image_id"), by_component.select("image_id")]).unique()
    orphan_count = quarantined.height - explained.height

    if orphan_count:
        problems.append(f"{orphan_count} quarantine rows have no train group or train near-copy")

    return problems

def count_split(frame: pl.DataFrame, split_name: str) -> int:
    return frame.filter(pl.col("split") == split_name).height

def report_lines(frame: pl.DataFrame) -> list[str]:
    lines = ["rows per split"]

    for split_name, count in frame.group_by("split").len().sort("split").iter_rows():
        lines.append(f"{split_name} {count}")

    lines.append(f"quarantine total {count_split(frame, SPLIT_QUARANTINE)}")
    lines.append("labelled rows per split")
    labelled = frame.filter(pl.col("is_labelled"))

    for split_name, count in labelled.group_by("split").len().sort("split").iter_rows():
        lines.append(f"labelled {split_name} {count}")

    lines.append("pilot eval rows (val / calib / test_web)")

    for source_id in PILOT_SOURCE_IDS:
        folder = frame.filter(pl.col("source_id") == source_id)
        counts = [str(count_split(folder, split_name)) for split_name in EVAL_SPLITS]
        lines.append(f"{source_id}\t" + "\t".join(counts))

    return lines

def find_latest_dated(work_dir: Path, prefix: str) -> Path:
    candidates = sorted(work_dir.glob(DATED_PATTERN.format(prefix=prefix)))

    if not candidates:
        raise FileNotFoundError(f"expected a {prefix} parquet in {work_dir}, found none")

    return candidates[-1]

def load_inputs(data_root: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, set[str]]:
    work_dir = data_root / WORK_DIR_NAME
    kept = load_kept_rows(work_dir)
    old_splits = pl.read_parquet(find_latest_dated(work_dir, OLD_SPLITS_PREFIX))
    nearcopy = pl.read_parquet(find_latest_dated(work_dir, NEARCOPY_PREFIX))
    labelled_ids = set()

    for record in load_image_records(data_root / STORE_DIR_NAME):
        labelled_ids.add(record["image_id"])

    return kept, old_splits, nearcopy, labelled_ids

def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(prog="caloreye data split-v2")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    output_path = arguments.output

    if output_path is None:
        output_path = arguments.data_root / WORK_DIR_NAME / OUTPUT_NAME

    if output_path.exists():
        raise FileExistsError(f"expected no file at {output_path}, found an existing one")

    kept, old_splits, nearcopy, labelled_ids = load_inputs(arguments.data_root)
    frame = build_split_v2_frame(kept, old_splits, nearcopy, labelled_ids)
    problems = find_split_violations(frame)

    if problems:
        raise ValueError(f"expected no split violations, found {problems}")

    frame.write_parquet(output_path)
    split_hash = compute_split_hash(frame)
    start_run(
        "data-split-v2",
        {
            "split_hash": split_hash,
            "rows": frame.height,
            "store_hash": store_hash(arguments.data_root / STORE_DIR_NAME)
        }
    )

    return report_lines(frame) + [f"split sha256 {split_hash}", f"wrote {output_path}"]
