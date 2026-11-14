import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from caloreye.data.embed import embedding_dir_for, load_embeddings
from caloreye.data.manifest import LATEST_MANIFEST_NAME, WORK_DIR_NAME
from caloreye.paths import get_data_root_dir
from caloreye.runs import hash_file, start_run

COSINE_THRESHOLD = 0.95
CHUNK_ROWS = 256
BLOCK_COLUMNS = 8192
NORMALIZE_ROWS = 8192
NEARCOPY_PREFIX = "nearcopy"
DATE_FORMAT = "%Y-%m-%d"

def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    result = np.empty(vectors.shape, dtype=np.float16)

    for start in range(0, vectors.shape[0], NORMALIZE_ROWS):
        block = np.asarray(vectors[start:start + NORMALIZE_ROWS], dtype=np.float32)
        norms = np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-8)
        result[start:start + NORMALIZE_ROWS] = (block / norms).astype(np.float16)

    return result

def find_edges(
        vectors: np.ndarray,
        threshold: float,
        chunk_rows: int,
        block_columns: int = BLOCK_COLUMNS
    ) -> tuple[np.ndarray, np.ndarray]:
    unit = normalize_rows(vectors)
    count = unit.shape[0]
    first = []
    second = []

    for start in range(0, count, chunk_rows):
        rows_block = unit[start:start + chunk_rows].astype(np.float32)

        for column in range(start, count, block_columns):
            columns_block = unit[column:column + block_columns].astype(np.float32)
            scores = rows_block @ columns_block.T
            rows, columns = np.nonzero(scores >= threshold)
            rows = rows + start
            columns = columns + column
            keep = rows < columns
            first.append(rows[keep].astype(np.int32))
            second.append(columns[keep].astype(np.int32))

    return np.concatenate(first), np.concatenate(second)

def find_root(parents: np.ndarray, node: int) -> int:
    root = node

    while parents[root] != root:
        root = parents[root]

    while parents[node] != root:
        following = parents[node]
        parents[node] = root
        node = following

    return int(root)

def join_nodes(parents: np.ndarray, first: int, second: int) -> None:
    root_first = find_root(parents, first)
    root_second = find_root(parents, second)

    if root_first != root_second:
        parents[max(root_first, root_second)] = min(root_first, root_second)

def build_components(count: int, edges: tuple[np.ndarray, np.ndarray], base_groups: np.ndarray) -> np.ndarray:
    parents = np.arange(count, dtype=np.int64)
    first_of_group = {}

    for position, group in enumerate(base_groups.tolist()):
        if group in first_of_group:
            join_nodes(parents, first_of_group[group], position)
        else:
            first_of_group[group] = position

    for left, right in zip(edges[0].tolist(), edges[1].tolist(), strict=True):
        join_nodes(parents, left, right)

    return np.array([find_root(parents, node) for node in range(count)], dtype=np.int64)

def summarize_components(frame: pl.DataFrame) -> pl.DataFrame:
    stats = frame.group_by("component").agg(
        pl.len().alias("component_size"),
        pl.col("source_id").n_unique().alias("component_dishes")
    )

    return frame.join(stats, on="component", how="left")

def run_nearcopy(data_root: Path, threshold: float) -> list[str]:
    work_dir = data_root / WORK_DIR_NAME
    manifest_path = work_dir / LATEST_MANIFEST_NAME
    manifest = pl.read_parquet(manifest_path, columns=["image_id", "source_id", "dup_cluster"])
    image_ids, vectors = load_embeddings(embedding_dir_for(data_root, hash_file(manifest_path)))
    index = {image_id: position for position, image_id in enumerate(image_ids)}
    covered = manifest.filter(pl.col("image_id").is_in(image_ids)).unique(subset=["image_id", "source_id"])
    positions = np.array([index[image_id] for image_id in covered["image_id"]], dtype=np.int64)
    subset = vectors[positions]
    del vectors
    edges = find_edges(subset, threshold, CHUNK_ROWS)
    base = covered["dup_cluster"].to_numpy().astype(np.int64)
    components = build_components(covered.height, edges, base)
    result = summarize_components(covered.with_columns(pl.Series("component", components)))
    stamp = datetime.now(UTC).strftime(DATE_FORMAT)
    output_path = work_dir / f"{NEARCOPY_PREFIX}-{stamp}.parquet"
    result.select(["image_id", "source_id", "component", "component_size", "component_dishes"]).write_parquet(output_path)
    cross = result.filter(pl.col("component_dishes") > 1)
    multi = result.filter(pl.col("component_size") > 1)

    return [
        f"images {result.height}, edges {len(edges[0])}, threshold {threshold}",
        f"components with more than one image: {multi['component'].n_unique()} ({multi.height} images)",
        f"components spanning more than one dish: {cross['component'].n_unique()} ({cross.height} images)",
        f"nearcopy {output_path}"
    ]

def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(prog="caloreye data nearcopy")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    parser.add_argument("--threshold", type=float, default=COSINE_THRESHOLD)
    arguments = parser.parse_args(argv)
    start_run("data-nearcopy", {"threshold": arguments.threshold})

    return run_nearcopy(arguments.data_root, arguments.threshold)
