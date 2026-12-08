import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from PIL import Image
from pycocotools import mask as mask_utils

from caloreye.contracts import (
    CLASS_NOT_FOOD,
    CLASS_UNUSABLE,
    FROZEN_NONFOOD_CALIB,
    FROZEN_NONFOOD_TEST,
    FROZEN_REGISTRY_PATH,
    FROZEN_S1_CALIB,
    FROZEN_S1_TEST_WEB,
    FROZEN_S1_VAL,
    FROZEN_SPLITS,
    FROZEN_UNSEEN_CALIB,
    FROZEN_UNSEEN_TEST,
    LABEL_SOURCE_QUERY,
    LabelSpace,
)
from caloreye.data.frozen import load_frozen
from caloreye.data.instance_labels import list_food_instances
from caloreye.data.store import iter_store_images
from caloreye.evalx.pipeline import TruthInstance
from caloreye.labelspace import class_id_for_source

KIND_FOOD = "food"
KIND_NONFOOD = "nonfood"
KIND_UNSEEN = "unseen"
ACQUISITION_DIR_NAME = "acquisition"
STORE_DIR_NAME = "store"
IMAGE_COLUMNS = ("image_id", "path", "source_id", "group_id")
LABEL_COLUMNS = ["annotation_id", "image_id", "class_id", "label_source"]
GROUP_HEX_DIGITS = 15
HEX_BASE = 16
NONFOOD_SOURCE_ID = "nonfood"
EXIF_ORIENTATION_TAG = 274
EXIF_SWAP_ORIENTATIONS = (5, 6, 7, 8)
LABEL_SOURCE_SAM3 = "sam3"
LABEL_SOURCE_NONE = "none"
DROPPED_CLASS_IDS = (CLASS_NOT_FOOD, CLASS_UNUSABLE)
TEXT_FRAME_SCHEMA = {
    "image_id": pl.String,
    "path": pl.String,
    "source_id": pl.String,
    "group_id": pl.Int64
}


@dataclass(frozen=True)
class SliceSpec:
    name: str
    frozen_name: str
    kind: str
    label_source: str


SLICE_SPECS = {
    "val": SliceSpec("val", FROZEN_S1_VAL, KIND_FOOD, LABEL_SOURCE_SAM3),
    "calib": SliceSpec("calib", FROZEN_S1_CALIB, KIND_FOOD, LABEL_SOURCE_SAM3),
    "test_web": SliceSpec("test_web", FROZEN_S1_TEST_WEB, KIND_FOOD, LABEL_SOURCE_SAM3),
    "nonfood_calib": SliceSpec(
        "nonfood_calib",
        FROZEN_NONFOOD_CALIB,
        KIND_NONFOOD,
        LABEL_SOURCE_NONE
    ),
    "nonfood_test": SliceSpec(
        "nonfood_test",
        FROZEN_NONFOOD_TEST,
        KIND_NONFOOD,
        LABEL_SOURCE_NONE
    ),
    "unseen_calib": SliceSpec(
        "unseen_calib",
        FROZEN_UNSEEN_CALIB,
        KIND_UNSEEN,
        LABEL_SOURCE_QUERY
    ),
    "unseen_test": SliceSpec(
        "unseen_test",
        FROZEN_UNSEEN_TEST,
        KIND_UNSEEN,
        LABEL_SOURCE_QUERY
    )
}


def find_slice_spec(name: str) -> SliceSpec:
    spec = SLICE_SPECS.get(name)

    if spec is None:
        raise ValueError(f"expected a slice in {sorted(SLICE_SPECS)}, found {name}")

    return spec


def resolve_image_path(data_root: Path, path_text: str) -> Path:
    path = Path(path_text)

    if path.is_absolute():
        return path

    acquisition_path = data_root / ACQUISITION_DIR_NAME / path
    root_path = data_root / path

    if acquisition_path.exists() or not root_path.exists():
        return acquisition_path

    return root_path


def hash_group(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return int(digest[:GROUP_HEX_DIGITS], HEX_BASE)


def read_text_frame(lines: list[str], kind: str) -> pl.DataFrame:
    rows = []

    for line in lines:
        path = Path(line)
        source_id = path.parent.name

        if kind == KIND_NONFOOD:
            source_id = NONFOOD_SOURCE_ID

        rows.append(
            {
                "image_id": path.stem,
                "path": line,
                "source_id": source_id,
                "group_id": hash_group(path.stem)
            }
        )

    return pl.DataFrame(rows, schema=TEXT_FRAME_SCHEMA)


def attach_split_groups(data_root: Path, frame: pl.DataFrame, registry_path: Path) -> pl.DataFrame:
    try:
        splits = load_frozen(data_root, FROZEN_SPLITS, registry_path)
    except KeyError:
        return frame

    lookup = splits.select(
        "image_id",
        pl.col("source_id").alias("split_source"),
        pl.col("group_id").cast(pl.Int64).alias("split_group")
    )
    joined = frame.join(lookup, on="image_id", how="left")

    return joined.select(
        "image_id",
        "path",
        pl.coalesce("split_source", "source_id").alias("source_id"),
        pl.coalesce("split_group", "group_id").alias("group_id")
    )


def select_image_columns(frame: pl.DataFrame, frozen_name: str) -> pl.DataFrame:
    missing = sorted(set(IMAGE_COLUMNS) - set(frame.columns))

    if missing:
        raise ValueError(f"expected columns {IMAGE_COLUMNS} in {frozen_name}, missing {missing}")

    return frame.select(list(IMAGE_COLUMNS))


def load_slice_images(
        data_root: Path,
        spec: SliceSpec,
        registry_path: Path = FROZEN_REGISTRY_PATH
    ) -> pl.DataFrame:
    loaded = load_frozen(data_root, spec.frozen_name, registry_path)

    if isinstance(loaded, list):
        frame = read_text_frame(loaded, spec.kind)

        if spec.kind != KIND_NONFOOD:
            frame = attach_split_groups(data_root, frame, registry_path)
    else:
        frame = select_image_columns(loaded, spec.frozen_name)

    unique = frame.unique(subset=["image_id"], keep="first", maintain_order=True)
    paths = [
        resolve_image_path(data_root, text).as_posix()
        for text in unique.get_column("path").to_list()
    ]

    return unique.with_columns(pl.Series("path", paths, dtype=pl.String))


def read_oriented_shape(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        width, height = image.size
        orientation = image.getexif().get(EXIF_ORIENTATION_TAG)

    if orientation in EXIF_SWAP_ORIENTATIONS:
        return width, height

    return height, width


def decode_segmentation(segmentation: dict) -> np.ndarray:
    encoded = {"size": segmentation["size"], "counts": segmentation["counts"].encode("ascii")}

    return mask_utils.decode(encoded).astype(bool)


def fit_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == shape:
        return mask

    resized = cv2.resize(
        mask.astype(np.uint8),
        (shape[1], shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    return resized.astype(bool)


def read_instance_labels(labels_path: Path | None, image_ids: set[str] | None) -> dict[str, dict]:
    if labels_path is None or not labels_path.is_file():
        return {}

    frame = pl.read_parquet(labels_path, columns=LABEL_COLUMNS)

    if image_ids is not None:
        frame = frame.filter(pl.col("image_id").is_in(sorted(image_ids)))

    labels = {}

    for record in frame.iter_rows(named=True):
        labels[record["annotation_id"]] = record

    return labels


def build_instance_entry(
        instance: dict,
        record: dict,
        label: dict | None,
        label_space: LabelSpace
    ) -> dict | None:
    class_id = class_id_for_source(label_space, record["source_id"])
    label_source = LABEL_SOURCE_QUERY

    if label is not None:
        class_id = label["class_id"]
        label_source = label["label_source"]

    if class_id in DROPPED_CLASS_IDS:
        return None

    return {
        "annotation_id": instance["id"],
        "class_id": class_id,
        "label_source": label_source,
        "segmentation": instance["segmentation"]
    }


class StoreTruth:
    def __init__(self, entries: dict[str, list[dict]], paths: dict[str, Path]) -> None:
        self.entries = entries
        self.paths = paths

    def __call__(self, image_id: str) -> list[TruthInstance]:
        entries = self.entries.get(image_id, [])

        if not entries:
            return []

        shape = read_oriented_shape(self.paths[image_id])
        truths = []

        for entry in entries:
            mask = fit_mask(decode_segmentation(entry["segmentation"]), shape)
            truths.append(
                TruthInstance(
                    entry["annotation_id"],
                    entry["class_id"],
                    entry["label_source"],
                    mask
                )
            )

        return truths


def empty_truth(image_id: str) -> list[TruthInstance]:
    return []


def truth_provider(
        data_root: Path,
        instance_labels_path: Path | None,
        label_space: LabelSpace,
        image_ids: set[str] | None = None,
        *,
        use_labels: bool = True
    ) -> StoreTruth:
    labels = {}

    if use_labels:
        labels = read_instance_labels(instance_labels_path, image_ids)

    entries = {}
    paths = {}

    for image in iter_store_images(data_root / STORE_DIR_NAME, image_ids):
        image_id = image.record["image_id"]
        collected = []

        for instance in list_food_instances(image):
            entry = build_instance_entry(
                instance,
                image.record,
                labels.get(instance["id"]),
                label_space
            )

            if entry is not None:
                collected.append(entry)

        entries[image_id] = collected
        paths[image_id] = resolve_image_path(data_root, image.record["path"])

    return StoreTruth(entries, paths)


def build_slice_truth(
        data_root: Path,
        spec: SliceSpec,
        images: pl.DataFrame,
        instance_labels_path: Path | None,
        label_space: LabelSpace
    ):
    if spec.kind == KIND_NONFOOD:
        return empty_truth

    image_ids = set(images.get_column("image_id").to_list())
    use_labels = spec.kind == KIND_FOOD

    return truth_provider(
        data_root,
        instance_labels_path,
        label_space,
        image_ids,
        use_labels=use_labels
    )
