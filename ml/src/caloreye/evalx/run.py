import argparse
import json
import logging
import sys
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import polars as pl
import torch

from caloreye.artifacts import sha256_file
from caloreye.contracts import (
    EVAL_SCHEMA_VERSION,
    FROZEN_LEGACY_S1_VAL,
    FROZEN_LEGACY_S2_VAL,
    FROZEN_REGISTRY_PATH,
    ORIGIN_GT_BOX,
    LabelSpace,
    Policy,
)
from caloreye.data.export_s1 import (
    DATASETS_DIR_NAME,
    STAGE_ONE_DIR_NAME,
    decode_annotation_mask,
    group_annotations,
    load_instances,
)
from caloreye.data.frozen import frozen_path, read_registry
from caloreye.data.manifest import ACQUISITION_DIR_NAME
from caloreye.evalx.e2e import end_to_end_section
from caloreye.evalx.gates import GateInputs, build_gates
from caloreye.evalx.match import match_instances, summarize_matches
from caloreye.evalx.metrics import (
    accuracy,
    confusion_matrix,
    expected_calibration_error,
    per_class_report,
)
from caloreye.evalx.pipeline import (
    EagerStageTwoRunner,
    PteStageTwoRunner,
    crop_region,
    load_cache,
    run_pipeline,
)
from caloreye.evalx.slices import (
    KIND_FOOD,
    KIND_UNSEEN,
    build_slice_truth,
    find_slice_spec,
    load_slice_images,
    resolve_image_path,
)
from caloreye.evalx.stage1 import prepare_images, select_kept, stage_one_section_from_cache
from caloreye.evalx.stage2 import StageTwoItems, select_items, stage_two_section, unknown_section
from caloreye.labelspace import class_id_for_source, read_label_space
from caloreye.paths import get_data_root_dir
from caloreye.policy import policy_from_json
from caloreye.preprocess import load_image_rgb
from caloreye.runs import (
    compute_worktree_diff_sha256,
    create_run_id,
    read_git_dirty_status,
    start_run,
)

STAGE_ONE_CONFIDENCE = 0.25
REPORT_NAME = "eval.json"
LEGACY_REPORT_NAME = "legacy_v2.json"
JSON_INDENT = 2
SPLIT_VAL = "val"
DATA_SLICE_NOTE = (
    "web_val, not evidence for any project gate; "
    "own weighed-plate photos do not exist yet"
)
LEGACY_SLICE = "legacy_v2"
LEGACY_LABEL_SOURCE = "sam3 pseudo labels, not ground truth"
MODE_CACHE = "cache"
BACKEND_EAGER = "eager"
BACKEND_PTE = "pte"
DEFAULT_DEVICE = "cuda"
CROP_CHUNK = 256
CROP_COLUMNS = [
    "image_id",
    "path",
    "source_id",
    "group_id",
    "s2_index",
    "class_id",
    "x0",
    "y0",
    "x1",
    "y1",
    "origin",
    "label_source"
]
TEST_SLICE = "test_web"
UNSEEN_TEST_SLICE = "unseen_test"
NONFOOD_TEST_SLICE = "nonfood_test"
UNKNOWN_KNOWN_NON_ADMITTED = "known_non_admitted"
UNKNOWN_HELDOUT = "heldout_unseen"
UNKNOWN_NONFOOD = "nonfood"
UNKNOWN_LABEL_SOURCES = {
    UNKNOWN_KNOWN_NON_ADMITTED: "instance labels",
    UNKNOWN_HELDOUT: "query",
    UNKNOWN_NONFOOD: "none"
}
SPLIT_SEPARATOR = "+"
PIPELINE_RUN_NAME = "eval-run"


@dataclass(frozen=True)
class RunnerSettings:
    backend: str
    stage_one_weights: Path | None
    stage_two_weights: Path | None
    stage_one_pte: Path | None
    stage_two_pte: Path | None
    device: str


@dataclass(frozen=True)
class CacheRequest:
    data_root: Path
    registry_path: Path
    slice_name: str
    label_space_path: Path
    instance_labels_path: Path | None
    cache_dir: Path
    runners: RunnerSettings


@dataclass(frozen=True)
class EvalRequest:
    data_root: Path
    registry_path: Path
    caches: dict
    crops: dict
    label_space_path: Path
    policy_path: Path
    output_path: Path
    stage_two_weights: Path | None = None
    bundle_id: str | None = None
    allow_dirty: bool = False
    legacy_json: Path | None = None
    trained_export: Path | None = None


def read_stage_one_truth(data_root: Path, image_paths: list[str]) -> dict[str, list[dict]]:
    payload = load_instances(data_root)
    grouped = group_annotations(payload)
    wanted = set(image_paths)
    truth = {}

    for record in payload["images"]:
        image_path = (data_root / ACQUISITION_DIR_NAME / record["path"]).as_posix()

        if image_path in wanted:
            truth[image_path] = grouped.get(record["image_id"], [])

    return truth


def predict_stage_one_masks(model, image_path: str, target_shape: tuple) -> np.ndarray:
    from caloreye.stage1.train import IMAGE_SIZE

    result = model.predict(
        image_path,
        imgsz=IMAGE_SIZE,
        conf=STAGE_ONE_CONFIDENCE,
        retina_masks=True,
        verbose=False
    )[0]

    if result.masks is None:
        return np.zeros((0, *target_shape), dtype=bool)

    resized = []

    for mask in result.masks.data.cpu().numpy():
        size = (target_shape[1], target_shape[0])
        resized.append(cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST))

    return np.stack(resized).astype(bool)


def read_legacy_image_paths(list_path: Path) -> list[str]:
    image_paths = []

    for line in list_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()

        if stripped:
            image_paths.append(stripped)

    return image_paths


def read_legacy_rows(rows_path: Path) -> list[dict]:
    return pl.read_parquet(rows_path).to_dicts()


def evaluate_stage_one(data_root: Path, list_path: Path | None = None) -> dict:
    from ultralytics import YOLO

    from caloreye.stage1.train import MODEL_DIR_NAME
    from caloreye.stage1.train import TRAINED_WEIGHTS_NAME as STAGE_ONE_WEIGHTS

    if list_path is None:
        list_path = data_root / DATASETS_DIR_NAME / STAGE_ONE_DIR_NAME / "val.txt"

    image_paths = read_legacy_image_paths(list_path)
    truth = read_stage_one_truth(data_root, image_paths)
    model = YOLO(str(data_root / MODEL_DIR_NAME / STAGE_ONE_WEIGHTS))
    results = []

    for image_path in image_paths:
        truth_masks = np.stack([decode_annotation_mask(item) for item in truth[image_path]])
        predicted = predict_stage_one_masks(model, image_path, truth_masks.shape[1:])
        results.append(match_instances(predicted, truth_masks))

    summary = summarize_matches(results)
    summary["label_source"] = LEGACY_LABEL_SOURCE

    return summary


def evaluate_stage_two(data_root: Path, rows: list[dict] | None = None) -> dict:
    from caloreye.stage1.train import MODEL_DIR_NAME
    from caloreye.stage2.calibrate import CALIBRATION_NAME, softmax_matrix
    from caloreye.stage2.dataset import CropDataset, load_split_rows
    from caloreye.stage2.export import load_trained_classifier
    from caloreye.stage2.train import CLASS_NAMES, make_loader
    from caloreye.stage2.train import TRAINED_WEIGHTS_NAME as STAGE_TWO_WEIGHTS

    if rows is None:
        rows = load_split_rows(data_root, SPLIT_VAL)

    calibration_path = data_root / MODEL_DIR_NAME / CALIBRATION_NAME
    temperature = json.loads(calibration_path.read_text(encoding="utf-8"))["temperature"]
    model = load_trained_classifier(data_root / MODEL_DIR_NAME / STAGE_TWO_WEIGHTS).cuda()
    loader = make_loader(CropDataset(data_root, rows, False, 0), False, None)
    logit_parts = []
    label_parts = []

    with torch.inference_mode():
        for images, labels, _ in loader:
            logit_parts.append(model(images.cuda()).cpu().numpy())
            label_parts.append(labels.numpy())

    logits = np.concatenate(logit_parts)
    labels = np.concatenate(label_parts)
    probabilities = softmax_matrix(logits, temperature)
    matrix = confusion_matrix(labels, probabilities.argmax(axis=1), len(CLASS_NAMES))
    ece, _ = expected_calibration_error(probabilities, labels)

    return {
        "count": len(rows),
        "top1": accuracy(matrix),
        "ece_calibrated": ece,
        "per_class": per_class_report(matrix, CLASS_NAMES),
        "confusion": matrix.tolist()
    }


def evaluate_plates(plates_path: Path) -> dict:
    from caloreye.evalx.kcal import PlateItem, load_nutrition, plate_errors, summarize_plates

    table = load_nutrition()
    payload = json.loads(plates_path.read_text(encoding="utf-8"))
    plates = []

    for plate in payload:
        truth_items = [PlateItem(item["class"], item["grams"]) for item in plate["truth"]]
        matches = [(pair[0], pair[1]) for pair in plate["matches"]]
        plates.append(plate_errors(table, truth_items, plate["predicted"], matches))

    return summarize_plates(plates)


def to_builtin(value):
    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    raise TypeError(f"expected a JSON serialisable value, found {type(value).__name__}")


def write_json(output_path: Path, payload: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=JSON_INDENT, default=to_builtin)
    output_path.write_text(text + "\n", encoding="utf-8")


def flag_section(section: dict, slice_name: str, label_source: str, is_in_sample: bool) -> dict:
    flagged = dict(section)
    flagged["slice"] = slice_name
    flagged["label_source"] = label_source
    flagged["in_sample"] = is_in_sample

    return flagged


def build_legacy_section(report: dict) -> dict:
    stage_one = flag_section(report["stage_one"], LEGACY_SLICE, LEGACY_LABEL_SOURCE, False)
    stage_two = flag_section(report["stage_two"], LEGACY_SLICE, LEGACY_LABEL_SOURCE, False)

    return {"stage_one": stage_one, "stage_two": stage_two}


def fitted_slice_names(policy: Policy) -> set[str]:
    split = policy.fitted_on.get("split", "calib")

    return set(split.split(SPLIT_SEPARATOR))


def build_food_sections(caches: dict, label_space: LabelSpace, policy: Policy) -> tuple[dict, dict]:
    fitted = fitted_slice_names(policy)
    stage_one = {}
    end_to_end = {}

    for name, cache in caches.items():
        spec = find_slice_spec(name)

        if spec.kind != KIND_FOOD:
            continue

        is_in_sample = name in fitted
        section = stage_one_section_from_cache(
            cache,
            policy.tau_item_low,
            policy.tau_item,
            spec.label_source
        )
        stage_one[name] = flag_section(section, name, spec.label_source, is_in_sample)
        pipeline_section = end_to_end_section(
            cache,
            label_space,
            policy,
            temperature=policy.temperature,
            label_source=spec.label_source,
            slice_name=name
        )
        end_to_end[name] = flag_section(pipeline_section, name, spec.label_source, is_in_sample)

    return stage_one, end_to_end


def read_crop_frame(crops_path: Path) -> pl.DataFrame:
    frame = pl.read_parquet(crops_path, columns=CROP_COLUMNS)

    return frame.filter(pl.col("origin") == ORIGIN_GT_BOX).sort("image_id")


def read_image_key(row: dict) -> str:
    return row["image_id"]


def crop_image_rows(data_root: Path, image_rows: list[dict]) -> list[np.ndarray]:
    image_rgb = load_image_rgb(resolve_image_path(data_root, image_rows[0]["path"]))
    height, width = image_rgb.shape[:2]
    crops = []

    for row in image_rows:
        box = (row["x0"] * width, row["y0"] * height, row["x1"] * width, row["y1"] * height)
        crops.append(crop_region(image_rgb, box))

    return crops


def collect_crop_logits(
        runner,
        rows: list[dict],
        data_root: Path,
        class_count: int
    ) -> tuple[np.ndarray, set[str]]:
    parts = []
    pending = []
    unreadable = set()

    for image_id, group in groupby(rows, key=read_image_key):
        try:
            crops = crop_image_rows(data_root, list(group))
        except OSError:
            unreadable.add(image_id)
            continue

        pending.extend(crops)

        if len(pending) >= CROP_CHUNK:
            parts.append(np.asarray(runner.logits(pending)))
            pending = []

    if pending:
        parts.append(np.asarray(runner.logits(pending)))

    if not parts:
        return np.zeros((0, class_count), dtype=np.float32), unreadable

    return np.concatenate(parts), unreadable


def map_crop_labels(class_ids: list[str], label_space: LabelSpace) -> np.ndarray:
    index_by_class = {}

    for label_class in label_space.classes:
        index_by_class[label_class.class_id] = label_class.s2_index

    labels = []

    for class_id in class_ids:
        mapped = class_id_for_source(label_space, class_id)
        labels.append(index_by_class.get(mapped, -1))

    return np.asarray(labels, dtype=int)

def build_crop_items(
        frame: pl.DataFrame,
        runner,
        data_root: Path,
        label_space: LabelSpace,
        policy: Policy
    ) -> StageTwoItems:
    class_count = len(label_space.classes)
    logits, unreadable = collect_crop_logits(runner, frame.to_dicts(), data_root, class_count)

    if unreadable:
        logging.warning("skipped %d unreadable crop images", len(unreadable))
        frame = frame.filter(~pl.col("image_id").is_in(sorted(unreadable)))

    return StageTwoItems(
        logits=logits,
        labels=map_crop_labels(frame.get_column("class_id").to_list(), label_space),
        groups=frame.get_column("group_id").to_numpy(),
        source_ids=frame.get_column("source_id").to_numpy(),
        temperature=policy.temperature,
        label_space=label_space
    )


def build_empty_items(label_space: LabelSpace, policy: Policy) -> StageTwoItems:
    return StageTwoItems(
        logits=np.zeros((0, len(label_space.classes)), dtype=np.float32),
        labels=np.zeros(0, dtype=int),
        groups=np.zeros(0, dtype=int),
        source_ids=np.asarray([], dtype=str),
        temperature=policy.temperature,
        label_space=label_space
    )


def build_nonfood_items(cache, label_space: LabelSpace, policy: Policy) -> StageTwoItems:
    logit_rows = []
    group_rows = []
    source_rows = []

    for image in prepare_images(cache):
        for index in select_kept(image, policy.tau_item_low, policy.max_items):
            logit_rows.append(image.logits[index])
            group_rows.append(image.group_id)
            source_rows.append(image.source_id)

    if not logit_rows:
        return build_empty_items(label_space, policy)

    return StageTwoItems(
        logits=np.stack(logit_rows),
        labels=np.full(len(logit_rows), label_space.not_food_index, dtype=int),
        groups=np.asarray(group_rows),
        source_ids=np.asarray(source_rows),
        temperature=policy.temperature,
        label_space=label_space
    )


def list_non_admitted_indices(label_space: LabelSpace) -> list[int]:
    indices = []

    for label_class in label_space.classes:
        if not label_class.admitted and label_class.s2_index != label_space.not_food_index:
            indices.append(label_class.s2_index)

    return indices


def build_unknown_sections(
        crop_items: dict,
        caches: dict,
        label_space: LabelSpace,
        policy: Policy
    ) -> dict:
    known = crop_items.get(TEST_SLICE)

    if known is None:
        raise ValueError(f"expected a crops slice named {TEST_SLICE}, found {sorted(crop_items)}")

    non_admitted = np.isin(known.labels, list_non_admitted_indices(label_space))
    heldout = crop_items.get(UNSEEN_TEST_SLICE, build_empty_items(label_space, policy))
    nonfood = build_empty_items(label_space, policy)

    if NONFOOD_TEST_SLICE in caches:
        nonfood = build_nonfood_items(caches[NONFOOD_TEST_SLICE], label_space, policy)

    slices = {
        UNKNOWN_KNOWN_NON_ADMITTED: select_items(known, non_admitted),
        UNKNOWN_HELDOUT: heldout,
        UNKNOWN_NONFOOD: nonfood
    }
    section = unknown_section(known, slices, tau_dish=policy.tau_dish)
    flagged = {}

    for name, entry in section.items():
        flagged[name] = flag_section(entry, name, UNKNOWN_LABEL_SOURCES[name], False)

    return flagged


def describe_label_sources(frame: pl.DataFrame) -> str:
    sources = frame.get_column("label_source").drop_nulls().unique().to_list()

    return "+".join(sorted(sources))


def build_stage_two_sections(crop_frames: dict, crop_items: dict, fitted: set[str]) -> dict:
    sections = {}

    for name, items in crop_items.items():
        if find_slice_spec(name).kind == KIND_UNSEEN:
            continue

        label_source = describe_label_sources(crop_frames[name])
        sections[name] = flag_section(stage_two_section(items), name, label_source, name in fitted)

    return sections


def build_inputs(request: EvalRequest, caches: dict) -> dict:
    registry = read_registry(request.registry_path)
    inputs = {name: entry["sha256"] for name, entry in registry.items()}
    inputs["label_space"] = sha256_file(request.label_space_path)
    inputs["policy"] = sha256_file(request.policy_path)
    inputs["stage_two_weights"] = None

    if request.stage_two_weights is not None:
        inputs["stage_two_weights"] = sha256_file(request.stage_two_weights)

    inputs["caches"] = {name: cache.meta for name, cache in caches.items()}

    return inputs


def read_trained_export(export_path: Path | None) -> dict | None:
    if export_path is None:
        return None

    return json.loads(export_path.read_text(encoding="utf-8"))


def assemble_eval_report(request: EvalRequest, stage_two_runner) -> dict:
    label_space = read_label_space(request.label_space_path)
    policy = policy_from_json(json.loads(request.policy_path.read_text(encoding="utf-8")))
    caches = {}
    crop_frames = {}
    crop_items = {}

    for name, cache_dir in request.caches.items():
        caches[name] = load_cache(cache_dir)

    for name, crops_path in request.crops.items():
        crop_frames[name] = read_crop_frame(crops_path)
        crop_items[name] = build_crop_items(
            crop_frames[name],
            stage_two_runner,
            request.data_root,
            label_space,
            policy
        )

    stage_one, end_to_end = build_food_sections(caches, label_space, policy)
    stage_two = build_stage_two_sections(crop_frames, crop_items, fitted_slice_names(policy))
    unknown = build_unknown_sections(crop_items, caches, label_space, policy)
    dirty = read_git_dirty_status()

    report = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "bundle_id": request.bundle_id,
        "run_id": create_run_id(PIPELINE_RUN_NAME),
        "gate_eligible": dirty is False,
        "git_dirty": dirty,
        "worktree_diff_sha256": compute_worktree_diff_sha256(),
        "policy": {
            "tau_dish": policy.tau_dish,
            "tau_nf": policy.tau_nf,
            "tau_item_low": policy.tau_item_low,
            "tau_item": policy.tau_item,
            "temperature": policy.temperature
        },
        "inputs": build_inputs(request, caches),
        "stage_one": stage_one,
        "stage_two": stage_two,
        "unknown": unknown,
        "end_to_end": end_to_end,
        "kcal": None,
        "device": None,
        "export": read_trained_export(request.trained_export),
        "gates": []
    }

    if request.legacy_json is not None:
        legacy = json.loads(request.legacy_json.read_text(encoding="utf-8"))
        report["stage_one"][LEGACY_SLICE] = legacy["stage_one"]
        report["stage_two"][LEGACY_SLICE] = legacy["stage_two"]

    extras = GateInputs(trained_export=report["export"])
    report["gates"] = build_gates(report, extras=extras)

    return report


def require_path(value: Path | None, flag: str) -> Path:
    if value is None:
        raise ValueError(f"expected {flag} for this backend, found none")

    return value


def build_stage_two_runner(settings: RunnerSettings, class_count: int):
    if settings.backend == BACKEND_PTE:
        return PteStageTwoRunner(require_path(settings.stage_two_pte, "--stage-two-pte"))

    weights_path = require_path(settings.stage_two_weights, "--stage-two-weights")

    return EagerStageTwoRunner(weights_path, class_count, settings.device)


def build_stage_one_runner(settings: RunnerSettings):
    from caloreye.stage1.predict import PteStageOneRunner, load_stage_one_runner

    if settings.backend == BACKEND_PTE:
        return PteStageOneRunner(require_path(settings.stage_one_pte, "--stage-one-pte"))

    weights_path = require_path(settings.stage_one_weights, "--stage-one-weights")

    return load_stage_one_runner(weights_path, settings.device)


def pick_source_files(settings: RunnerSettings) -> tuple[Path, Path]:
    if settings.backend == BACKEND_PTE:
        return (
            require_path(settings.stage_one_pte, "--stage-one-pte"),
            require_path(settings.stage_two_pte, "--stage-two-pte")
        )

    return (
        require_path(settings.stage_one_weights, "--stage-one-weights"),
        require_path(settings.stage_two_weights, "--stage-two-weights")
    )


def build_cache_meta(request: CacheRequest, frozen_name: str) -> dict:
    registry = read_registry(request.registry_path)
    stage_one_file, stage_two_file = pick_source_files(request.runners)

    return {
        "slice": request.slice_name,
        "frozen_set": frozen_name,
        "frozen_sha256": registry[frozen_name]["sha256"],
        "label_space_sha256": sha256_file(request.label_space_path),
        "backend": request.runners.backend,
        "stage_one_sha256": sha256_file(stage_one_file),
        "stage_two_sha256": sha256_file(stage_two_file)
    }


def run_cache(request: CacheRequest) -> list[str]:
    spec = find_slice_spec(request.slice_name)
    label_space = read_label_space(request.label_space_path)
    images = load_slice_images(request.data_root, spec, request.registry_path)
    truth = build_slice_truth(
        request.data_root,
        spec,
        images,
        request.instance_labels_path,
        label_space
    )
    meta = build_cache_meta(request, spec.frozen_name)
    cache = run_pipeline(
        images,
        truth,
        build_stage_one_runner(request.runners),
        build_stage_two_runner(request.runners, len(label_space.classes)),
        request.cache_dir,
        meta=meta
    )

    return [f"slice {request.slice_name}: {cache.images.height} images, cache {request.cache_dir}"]


def parse_named_paths(items: list[str] | None) -> dict[str, Path]:
    parsed = {}

    for item in items or []:
        name, separator, text = item.partition("=")

        if not separator or not text:
            raise ValueError(f"expected NAME=PATH, found {item}")

        parsed[name] = Path(text)

    return parsed


def add_runner_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=(BACKEND_EAGER, BACKEND_PTE), default=BACKEND_EAGER)
    parser.add_argument("--stage-one-weights", type=Path)
    parser.add_argument("--stage-two-weights", type=Path)
    parser.add_argument("--stage-one-pte", type=Path)
    parser.add_argument("--stage-two-pte", type=Path)
    parser.add_argument("--device", default=DEFAULT_DEVICE)


def read_runner_settings(arguments: argparse.Namespace) -> RunnerSettings:
    return RunnerSettings(
        backend=arguments.backend,
        stage_one_weights=arguments.stage_one_weights,
        stage_two_weights=arguments.stage_two_weights,
        stage_one_pte=arguments.stage_one_pte,
        stage_two_pte=arguments.stage_two_pte,
        device=arguments.device
    )


def run_cache_command(argv: list[str]) -> list[str]:
    parser = argparse.ArgumentParser(prog="caloreye eval cache")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    parser.add_argument("--registry", type=Path, default=FROZEN_REGISTRY_PATH)
    parser.add_argument("--slice", dest="slice_name", required=True)
    parser.add_argument("--label-space", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--instance-labels", type=Path)
    add_runner_arguments(parser)
    arguments = parser.parse_args(argv)
    request = CacheRequest(
        data_root=arguments.data_root,
        registry_path=arguments.registry,
        slice_name=arguments.slice_name,
        label_space_path=arguments.label_space,
        instance_labels_path=arguments.instance_labels,
        cache_dir=arguments.cache_dir,
        runners=read_runner_settings(arguments)
    )

    return run_cache(request)


def build_run_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="caloreye eval run")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    parser.add_argument("--registry", type=Path, default=FROZEN_REGISTRY_PATH)
    parser.add_argument("--plates", type=Path)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--legacy-live", action="store_true")
    parser.add_argument("--caches", nargs="+")
    parser.add_argument("--s2-crops", nargs="+")
    parser.add_argument("--label-space", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--bundle-id")
    parser.add_argument("--legacy-json", type=Path)
    parser.add_argument("--trained-export", type=Path)
    add_runner_arguments(parser)

    return parser


def run_legacy(arguments: argparse.Namespace) -> list[str]:
    run_dir = start_run(PIPELINE_RUN_NAME, {"plates": str(arguments.plates)}).run_dir
    list_path = None
    rows = None

    if not arguments.legacy_live:
        list_path = frozen_path(arguments.data_root, FROZEN_LEGACY_S1_VAL, arguments.registry)
        rows_path = frozen_path(arguments.data_root, FROZEN_LEGACY_S2_VAL, arguments.registry)
        rows = read_legacy_rows(rows_path)

    report = {
        "data_slice": DATA_SLICE_NOTE,
        "stage_one": evaluate_stage_one(arguments.data_root, list_path),
        "stage_two": evaluate_stage_two(arguments.data_root, rows)
    }

    if arguments.plates is not None:
        report["kcal"] = evaluate_plates(arguments.plates)
    else:
        report["kcal"] = "skipped: no plates file, own weighed plates do not exist yet"

    report_path = run_dir / REPORT_NAME
    write_json(report_path, report)
    legacy_path = arguments.output
    legacy_path = legacy_path or run_dir / LEGACY_REPORT_NAME
    write_json(legacy_path, build_legacy_section(report))
    stage_one = report["stage_one"]
    stage_two = report["stage_two"]

    return [
        f"stage one recall {stage_one['recall']:.3f} precision {stage_one['precision']:.3f} "
        f"merges {stage_one['merges']} splits {stage_one['splits']} (vs sam3 labels)",
        f"stage two top1 {stage_two['top1']:.3f} ece {stage_two['ece_calibrated']:.3f}",
        f"report {report_path}",
        f"legacy section {legacy_path}"
    ]


def run_v2(arguments: argparse.Namespace, parser: argparse.ArgumentParser) -> list[str]:
    missing = []

    for flag in ("label_space", "policy", "output", "caches", "s2_crops"):
        if getattr(arguments, flag) is None:
            missing.append(flag)

    if missing:
        parser.error(f"expected {missing} unless --legacy is given")

    request = EvalRequest(
        data_root=arguments.data_root,
        registry_path=arguments.registry,
        caches=parse_named_paths(arguments.caches),
        crops=parse_named_paths(arguments.s2_crops),
        label_space_path=arguments.label_space,
        policy_path=arguments.policy,
        output_path=arguments.output,
        stage_two_weights=arguments.stage_two_weights,
        bundle_id=arguments.bundle_id,
        allow_dirty=arguments.allow_dirty,
        legacy_json=arguments.legacy_json,
        trained_export=arguments.trained_export
    )
    class_count = len(read_label_space(request.label_space_path).classes)
    runner = build_stage_two_runner(read_runner_settings(arguments), class_count)
    report = assemble_eval_report(request, runner)
    write_json(request.output_path, report)

    return [
        f"eval.json v2 run {report['run_id']} gate_eligible {report['gate_eligible']}",
        f"report {request.output_path}"
    ]


def main(argv: list[str] | None = None) -> list[str]:
    arguments_list = argv

    if arguments_list is None:
        arguments_list = sys.argv[1:]

    if arguments_list and arguments_list[0] == MODE_CACHE:
        return run_cache_command(arguments_list[1:])

    parser = build_run_parser()
    arguments = parser.parse_args(arguments_list)

    if arguments.legacy:
        return run_legacy(arguments)

    return run_v2(arguments, parser)
