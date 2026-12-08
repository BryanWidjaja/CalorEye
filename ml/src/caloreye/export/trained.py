import argparse
import json
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import timm
import torch
from ultralytics import YOLO

from caloreye import artifacts, preprocess
from caloreye.contracts import FROZEN_REGISTRY_PATH
from caloreye.data.export_s1 import DATASETS_DIR_NAME, STAGE_ONE_DIR_NAME
from caloreye.data.manifest import LATEST_MANIFEST_NAME, WORK_DIR_NAME
from caloreye.export.bundle import (
    CLASS_ROWS,
    SCHEMA_PATH,
    SCHEMA_V2_PATH,
    ManifestSpec,
    build_manifest_v2,
    build_v1_base,
    describe_asset,
    describe_stage_one,
    describe_stage_two,
    load_json,
    validate_manifest,
)
from caloreye.export.delegation import (
    ALLOWED_NON_DELEGATED,
    assert_fully_delegated,
    count_non_delegated,
    lower_to_edge,
)
from caloreye.export.parity import (
    calculate_mask_iou,
    collect_stage_one_parity,
    load_runtime_method,
    time_runtime_forward,
)
from caloreye.export.rewrite import make_delegable, verify_rewrite
from caloreye.export.spike import (
    audit_stage_one_delegation,
    export_stage_one,
    inspect_stage_one_signature,
)
from caloreye.labelspace import read_label_space
from caloreye.paths import get_data_root_dir
from caloreye.policy import policy_from_json
from caloreye.runs import collect_run_versions, finish_run, hash_file, start_run
from caloreye.stage1 import decode
from caloreye.stage1.predict import PteStageOneRunner, load_stage_one_runner, prepare_image
from caloreye.stage1.train import MODEL_DIR_NAME, TRAINED_WEIGHTS_NAME, VAL_LIST_NAME
from caloreye.stage2.calibrate import (
    CALIBRATION_NAME,
    PARITY_ABS_TOLERANCE,
    PARITY_REL_TOLERANCE,
    PROGRAM_NAME,
    check_pytorch_parity,
)
from caloreye.stage2.dataset import CropDataset, load_split_rows
from caloreye.stage2.export import MODEL_NAME, export_trained_classifier
from caloreye.stage2.train import TRAINED_WEIGHTS_NAME as STAGE_TWO_WEIGHTS

PARITY_IMAGE_COUNT = 50
FROZEN_SPLIT_NAME = "splits-frozen.json"
BUNDLE_NAME = "bundle_manifest.json"
REPORT_NAME = "trained_export.json"
STAGE_ONE_DELEGATION_NAME = "delegation_trained_stage1.json"
STAGE_TWO_DELEGATION_NAME = "delegation_trained_stage2.json"
JOINT_MODEL_VERSION = "trained-0"
NOT_FOOD_THRESHOLD = 0.5
STAGE_TWO_OUTPUT_SHAPE = [1, 7]
TIMING_RUNS = 50
BOX_ERROR_LIMIT_PX = 1.0
MASK_IOU_LIMIT = 0.95
TRAINED_CLASS_COUNT = 1
SPLIT_VAL = "val"
JSON_INDENT = 2
BUNDLE_MODE = "bundle"
STAGING_SUFFIX = ".staging"
PROGRAM_FILE_NAME = "model.pte"
SPLITS_NAME = "splits-v2.parquet"
EAGER_DEVICE = "cpu"
HOST_SCOPE = "host CPU, not a phone"
PROBE_SEED = 7
CROPS_PER_IMAGE = 2
TIMING_QUANTILE = 0.95
NANOSECONDS_PER_MILLISECOND = 1_000_000


def select_val_images(data_root: Path, image_count: int) -> list[Path]:
    list_path = data_root / DATASETS_DIR_NAME / STAGE_ONE_DIR_NAME / VAL_LIST_NAME
    val_paths = sorted(list_path.read_text(encoding="utf-8").split())
    stride = max(len(val_paths) // image_count, 1)

    return [Path(path) for path in val_paths[::stride][:image_count]]


def time_stage_two_runtime(program_path: Path, data_root: Path, rows: list[dict]) -> dict:
    method = load_runtime_method(program_path)
    dataset = CropDataset(data_root, rows[:TIMING_RUNS], False, 0)
    durations = []
    output_shape = None

    for index in range(len(dataset)):
        tensor = dataset[index][0][None].contiguous()
        outputs, duration_ms = time_runtime_forward(method, tensor)
        durations.append(duration_ms)
        output_shape = list(outputs[0].shape)

    return {
        "runs": len(durations),
        "host_cpu_ms_mean": float(np.mean(durations)),
        "host_cpu_ms_p95": float(np.quantile(durations, 0.95)),
        "output_shape": output_shape,
        "scope": "host CPU, not a phone"
    }


def compare_runtime_decode(weights_path: Path, image_paths: list[Path]) -> dict:
    program_path = weights_path.with_name(weights_path.stem + "_executorch_model") / "model.pte"
    method = load_runtime_method(program_path)
    model = YOLO(str(weights_path))
    model.model.eval()
    model.model.model[-1].end2end = False
    settings = decode.DecodeSettings(class_count=TRAINED_CLASS_COUNT, remove_contained=False)
    mismatched_counts = 0
    box_errors = []
    mask_ious = []

    for image_path in image_paths:
        tensor, params = decode.prepare_stage_one_input(decode.load_image_rgb(image_path))

        with torch.inference_mode():
            reference = model.model(tensor)[0]

        runtime = method.execute([tensor.contiguous()])
        expected = decode.decode_stage_one(reference[0], reference[1], params, settings)
        actual = decode.decode_stage_one(runtime[0], runtime[1], params, settings)

        if len(expected) != len(actual):
            mismatched_counts += 1
            continue

        for first, second in zip(expected, actual, strict=True):
            difference = np.abs(np.asarray(first.box_xyxy) - np.asarray(second.box_xyxy))
            box_errors.append(float(difference.max()))
            mask_ious.append(calculate_mask_iou(first.mask, second.mask))

    return {
        "images": len(image_paths),
        "images_with_different_instance_count": mismatched_counts,
        "instances_compared": len(box_errors),
        "max_box_error_px": max(box_errors, default=0.0),
        "min_mask_iou": min(mask_ious, default=1.0),
        "passed": (
            mismatched_counts == 0
            and max(box_errors, default=0.0) <= BOX_ERROR_LIMIT_PX
            and min(mask_ious, default=1.0) >= MASK_IOU_LIMIT
        )
    }


def build_trained_manifest(data_root: Path, run_dir: Path, signature: dict) -> dict:
    model_dir = data_root / MODEL_DIR_NAME
    program_one = Path(f"{Path(TRAINED_WEIGHTS_NAME).stem}_executorch_model") / "model.pte"
    calibration = json.loads((model_dir / CALIBRATION_NAME).read_text(encoding="utf-8"))
    frozen_path = data_root / WORK_DIR_NAME / FROZEN_SPLIT_NAME
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    base = build_v1_base()
    run_record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    classes = []

    for class_index, (source_id, name_id) in enumerate(CLASS_ROWS):
        classes.append({"index": class_index, "source_id": source_id, "name_id": name_id})

    manifest = dict(base)
    manifest["bundle_id"] = run_record["run_id"]
    manifest["joint_model_version"] = JOINT_MODEL_VERSION
    manifest["created_at_utc"] = run_record["started_at_utc"]
    manifest["code_revision"] = run_record["git_sha"]
    dataset_path = data_root / WORK_DIR_NAME / LATEST_MANIFEST_NAME
    manifest["dataset_manifest_sha256"] = hash_file(dataset_path)
    manifest["split_sha256"] = frozen["split_hash"]
    manifest["assets"] = {
        "stage_one": describe_asset(model_dir, program_one),
        "stage_two": describe_asset(model_dir, Path(PROGRAM_NAME))
    }
    environment = dict(base["environment"])
    environment.update(run_record["versions"])
    environment["python"] = sys.version.split()[0]
    manifest["environment"] = environment
    manifest["stage_one"] = describe_stage_one(signature)
    manifest["stage_two"] = describe_stage_two()
    manifest["classes"] = classes
    manifest["thresholds"] = {
        "temperature": calibration["temperature"],
        "dish_acceptance": calibration["tau"]["tau_dish"],
        "not_food": NOT_FOOD_THRESHOLD
    }

    return manifest


def run_trained_export(data_root: Path) -> list[str]:
    run_dir = start_run("export-trained", {"parity_images": PARITY_IMAGE_COUNT}).run_dir
    model_dir = data_root / MODEL_DIR_NAME
    stage_one_weights = model_dir / TRAINED_WEIGHTS_NAME
    stage_two_weights = model_dir / STAGE_TWO_WEIGHTS
    stage_two_program = model_dir / PROGRAM_NAME
    program_one = export_stage_one(stage_one_weights, "segment")
    delegation_two = export_trained_classifier(stage_two_weights, stage_two_program)
    audit_stage_one_delegation(stage_one_weights, run_dir / STAGE_ONE_DELEGATION_NAME)
    image_paths = select_val_images(data_root, PARITY_IMAGE_COUNT)
    stage_one = collect_stage_one_parity(TRAINED_WEIGHTS_NAME, image_paths)
    val_rows = load_split_rows(data_root, SPLIT_VAL)
    stage_two = check_pytorch_parity(stage_two_weights, data_root, val_rows, stage_two_program)
    timing = time_stage_two_runtime(stage_two_program, data_root, val_rows)
    decode_report = compare_runtime_decode(stage_one_weights, image_paths)
    failures = collect_failures(decode_report, stage_two, timing)

    if failures:
        raise ValueError(f"expected parity and shapes to hold, found {failures}")

    signature = inspect_stage_one_signature(stage_one_weights)
    manifest = build_trained_manifest(data_root, run_dir, signature)
    validate_manifest(manifest, json.loads(SCHEMA_PATH.read_text(encoding="utf-8")), model_dir)
    delegation_text = json.dumps(delegation_two, indent=JSON_INDENT)
    (run_dir / STAGE_TWO_DELEGATION_NAME).write_text(delegation_text, encoding="utf-8")
    report = {
        "data_slice": "web_val",
        "stage_one_raw_parity_strict": stage_one,
        "stage_one_decode_equivalence": decode_report,
        "stage_two": stage_two,
        "stage_two_timing": timing,
        "bytes": {
            "stage_one": program_one.stat().st_size,
            "stage_two": stage_two_program.stat().st_size
        }
    }
    (run_dir / REPORT_NAME).write_text(json.dumps(report, indent=JSON_INDENT), encoding="utf-8")
    bundle_text = json.dumps(manifest, indent=JSON_INDENT) + "\n"
    (model_dir / BUNDLE_NAME).write_text(bundle_text, encoding="utf-8")
    (run_dir / BUNDLE_NAME).write_text(bundle_text, encoding="utf-8")

    return summarize(report, run_dir, model_dir)


def collect_failures(decode_report: dict, stage_two: dict, timing: dict) -> list[str]:
    failures = []

    if not decode_report["passed"]:
        failures.append("stage one decoded outputs differ between pytorch and executorch")

    if not stage_two["passed"]:
        failures.append("stage two parity")

    if timing["output_shape"] != STAGE_TWO_OUTPUT_SHAPE:
        failures.append(f"stage two output shape {timing['output_shape']}")

    return failures


def summarize(report: dict, run_dir: Path, model_dir: Path) -> list[str]:
    stage_one = report["stage_one_raw_parity_strict"]
    stage_two = report["stage_two"]

    timing = report["stage_two_timing"]

    return [
        f"stage one strict raw parity detection {stage_one['detection']['passed']} "
        f"({stage_one['detection']['tolerance_violations']} violations) "
        f"prototypes {stage_one['prototypes']['passed']}, "
        f"decode equivalence {report['stage_one_decode_equivalence']['passed']}, "
        f"host cpu ms pytorch {stage_one['pytorch_host_cpu_ms_mean']:.1f} "
        f"executorch {stage_one['executorch_host_cpu_ms_mean']:.1f}",
        f"stage two parity {stage_two['passed']} max abs {stage_two['max_abs_difference']:.2e}, "
        f"host cpu ms {timing['host_cpu_ms_mean']:.1f}",
        f"bytes {report['bytes']}",
        f"bundle {model_dir / BUNDLE_NAME}",
        f"report {run_dir / REPORT_NAME}"
    ]


@dataclass(frozen=True)
class BundleRequest:
    stage_one_weights: Path
    stage_two_weights: Path
    label_space_path: Path
    policy_path: Path
    bundle_id: str
    parity_images: list[Path]
    stage_two_size: int = preprocess.STAGE_TWO_SIZE
    stage_one_run: str | None = None
    stage_two_run: str | None = None


@dataclass
class EquivalenceStats:
    image_count: int = 0
    mismatched_counts: int = 0
    box_errors: list = field(default_factory=list)
    mask_ious: list = field(default_factory=list)
    eager_ms: list = field(default_factory=list)
    program_ms: list = field(default_factory=list)
    raw_shapes: dict = field(default_factory=dict)


def read_parity_images(list_path: Path, data_root: Path) -> list[Path]:
    image_paths = []

    for line in list_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()

        if not text:
            continue

        image_path = Path(text)

        if not image_path.is_absolute():
            image_path = data_root / image_path

        image_paths.append(image_path)

    if not image_paths:
        raise ValueError(f"expected at least one image path in {list_path}, found none")

    return image_paths[:PARITY_IMAGE_COUNT]


def summarize_delegation(report: dict) -> dict:
    non_delegated = 0

    for operator_name, count in report["by_op"].items():
        if operator_name not in ALLOWED_NON_DELEGATED:
            non_delegated += count

    return {
        "non_delegated": non_delegated,
        "subgraphs": report["delegate_subgraphs"],
        "by_op": dict(report["by_op"])
    }


def read_delegation_assertion(report: dict) -> str | None:
    try:
        assert_fully_delegated(report)
    except AssertionError as error:
        return str(error)

    return None


def build_probe_input(example_input: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(PROBE_SEED)

    return torch.rand(example_input.shape, generator=generator, dtype=example_input.dtype)


def export_stage_one_program(weights_path: Path, work_dir: Path) -> tuple[Path, dict]:
    copied_weights = work_dir / weights_path.name
    shutil.copyfile(weights_path, copied_weights)
    captured_reports = []

    def lower_delegable(model, im, output_dir, metadata=None, prefix=""):
        rewritten = make_delegable(model, (im,))
        verify_rewrite(model, rewritten, (build_probe_input(im),))
        edge_program = lower_to_edge(rewritten, (im,))
        captured_reports.append(count_non_delegated(edge_program))
        program_dir = Path(output_dir)
        program_dir.mkdir(parents=True, exist_ok=True)
        (program_dir / PROGRAM_FILE_NAME).write_bytes(edge_program.to_executorch().buffer)

        return str(program_dir)

    with patch("ultralytics.utils.export.executorch.torch2executorch", lower_delegable):
        exported_dir = Path(
            YOLO(str(copied_weights)).export(
                format="executorch",
                imgsz=preprocess.INPUT_SIZE,
                batch=1,
                device="cpu"
            )
        )

    if len(captured_reports) != 1:
        raise RuntimeError(f"expected one delegable lowering, found {len(captured_reports)}")

    return exported_dir / PROGRAM_FILE_NAME, captured_reports[0]


def load_classifier(weights_path: Path, class_count: int) -> torch.nn.Module:
    classifier = timm.create_model(MODEL_NAME, pretrained=False, num_classes=class_count)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    classifier.load_state_dict(state)

    return classifier.eval()


def export_stage_two_program(
        classifier: torch.nn.Module,
        input_size: int,
        program_path: Path
    ) -> dict:
    example_input = torch.zeros(1, preprocess.CHANNEL_COUNT, input_size, input_size)
    edge_program = lower_to_edge(classifier, (example_input.contiguous(),))
    report = count_non_delegated(edge_program)
    program_path.write_bytes(edge_program.to_executorch().buffer)

    return report


def run_timed(runner, input_tensor: torch.Tensor) -> tuple:
    started_ns = time.perf_counter_ns()
    outputs = runner.run(input_tensor)
    duration_ms = (time.perf_counter_ns() - started_ns) / NANOSECONDS_PER_MILLISECOND

    return outputs, duration_ms


def compare_detections(expected: list, actual: list, stats: EquivalenceStats) -> None:
    if len(expected) != len(actual):
        stats.mismatched_counts += 1

        return

    for first, second in zip(expected, actual, strict=True):
        difference = np.abs(np.asarray(first.box_xyxy) - np.asarray(second.box_xyxy))
        stats.box_errors.append(float(difference.max()))
        stats.mask_ious.append(calculate_mask_iou(first.mask, second.mask))


def build_equivalence_report(stats: EquivalenceStats) -> dict:
    max_box_error = max(stats.box_errors, default=0.0)
    min_mask_iou = min(stats.mask_ious, default=1.0)
    is_compared = len(stats.box_errors) > 0
    is_within_limits = max_box_error <= BOX_ERROR_LIMIT_PX and min_mask_iou >= MASK_IOU_LIMIT

    return {
        "images": stats.image_count,
        "images_with_different_instance_count": stats.mismatched_counts,
        "instances_compared": len(stats.box_errors),
        "max_box_error_px": max_box_error,
        "min_mask_iou": min_mask_iou,
        "host_cpu_ms_eager_mean": float(np.mean(stats.eager_ms)),
        "host_cpu_ms_program_mean": float(np.mean(stats.program_ms)),
        "detection_shape": stats.raw_shapes["detection_shape"],
        "prototype_shape": stats.raw_shapes["prototype_shape"],
        "passed": stats.mismatched_counts == 0 and is_compared and is_within_limits
    }


def collect_stage_one_equivalence(
        eager_runner,
        program_runner,
        image_paths: list[Path],
        settings: decode.DecodeSettings
    ) -> tuple[dict, dict]:
    stats = EquivalenceStats()
    detections_by_image = {}

    for image_path in image_paths:
        input_tensor, params = prepare_image(image_path)
        reference, eager_ms = run_timed(eager_runner, input_tensor)
        runtime, program_ms = run_timed(program_runner, input_tensor)
        expected = decode.decode_stage_one(reference[0], reference[1], params, settings)
        actual = decode.decode_stage_one(runtime[0], runtime[1], params, settings)
        compare_detections(expected, actual, stats)
        detections_by_image[image_path] = expected
        stats.image_count += 1
        stats.eager_ms.append(eager_ms)
        stats.program_ms.append(program_ms)
        stats.raw_shapes = {
            "detection_shape": list(reference[0].shape),
            "prototype_shape": list(reference[1].shape)
        }

    return build_equivalence_report(stats), detections_by_image


def crop_boxes(image_rgb: np.ndarray, boxes: list, input_size: int) -> list[torch.Tensor]:
    height, width = image_rgb.shape[:2]
    crops = []

    for box in boxes:
        left, top, right, bottom = preprocess.crop_box_with_margin(box, width, height)

        if right <= left or bottom <= top:
            continue

        crop_rgb = image_rgb[top:bottom, left:right]
        crops.append(preprocess.prepare_stage_two_input(crop_rgb, input_size))

    return crops


def build_stage_two_crops(
        detections_by_image: dict,
        input_size: int
    ) -> list[torch.Tensor]:
    crops = []

    for image_path, detections in detections_by_image.items():
        image_rgb = preprocess.load_image_rgb(image_path)
        height, width = image_rgb.shape[:2]
        boxes = []

        for detection in detections[:CROPS_PER_IMAGE]:
            boxes.append(detection.box_xyxy)

        if not boxes:
            boxes.append((0, 0, width, height))

        crops.extend(crop_boxes(image_rgb, boxes, input_size))

    return crops


def collect_stage_two_parity(
        classifier: torch.nn.Module,
        program_path: Path,
        crops: list[torch.Tensor]
    ) -> dict:
    method = load_runtime_method(program_path)
    references = []
    runtimes = []
    durations = []
    output_shape = None

    for crop in crops:
        with torch.inference_mode():
            references.append(classifier(crop).numpy().reshape(-1))

        outputs, duration_ms = time_runtime_forward(method, crop.contiguous())
        runtimes.append(outputs[0].numpy().reshape(-1))
        durations.append(duration_ms)
        output_shape = list(outputs[0].shape)

    return build_stage_two_report(references, runtimes, durations, output_shape)


def build_stage_two_report(
        references: list,
        runtimes: list,
        durations: list,
        output_shape: list | None
    ) -> dict:
    if not references:
        return {
            "crops": 0,
            "passed": False,
            "output_shape": None,
            "scope": HOST_SCOPE
        }

    reference_logits = np.stack(references)
    runtime_logits = np.stack(runtimes)
    difference = np.abs(reference_logits - runtime_logits)
    allowed = PARITY_ABS_TOLERANCE + PARITY_REL_TOLERANCE * np.abs(reference_logits)

    return {
        "crops": len(references),
        "max_abs_difference": float(difference.max()),
        "violations": int((difference > allowed).sum()),
        "passed": bool((difference <= allowed).all()),
        "output_shape": output_shape,
        "host_cpu_ms_mean": float(np.mean(durations)),
        "host_cpu_ms_p95": float(np.quantile(durations, TIMING_QUANTILE)),
        "scope": HOST_SCOPE
    }


def collect_bundle_failures(
        delegation_assertions: dict,
        decode_report: dict,
        stage_two: dict,
        class_count: int
    ) -> list[str]:
    failures = []

    for stage_name, message in delegation_assertions.items():
        if message is not None:
            failures.append(f"{stage_name} delegation: {message}")

    if not decode_report["passed"]:
        failures.append("stage one decoded outputs differ between pytorch and executorch")

    if stage_two["crops"] == 0:
        failures.append("stage two parity: expected at least one crop, found none")

    if stage_two["crops"] > 0 and not stage_two["passed"]:
        failures.append("stage two parity")

    is_shape_wrong = stage_two["output_shape"] != [1, class_count]

    if stage_two["crops"] > 0 and is_shape_wrong:
        failures.append(f"stage two output shape {stage_two['output_shape']}")

    return failures


def describe_model_asset(bundle_path: Path, name: str, weights_path: Path) -> dict:
    asset = describe_asset(bundle_path, Path(name))
    asset["source_weights_sha256"] = artifacts.sha256_file(weights_path)

    return asset


def build_data_hashes(data_root: Path, label_space) -> dict:
    return {
        "splits_sha256": hash_file(data_root / WORK_DIR_NAME / SPLITS_NAME),
        "frozen_sets_sha256": hash_file(FROZEN_REGISTRY_PATH),
        "class_map_sha256": label_space.class_map_sha256
    }


def build_bundle_manifest(
        request: BundleRequest,
        context: dict,
        measurements: dict
    ) -> dict:
    bundle_path = context["staging_dir"]
    record = context["record"]
    hashes = dict(context["data_hashes"])
    hashes["dataset_manifest_sha256"] = record["manifest_sha256"]
    hashes["split_sha256"] = hashes["splits_sha256"]
    spec = ManifestSpec(
        bundle_id=request.bundle_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        code_revision=record["git_sha"],
        hashes=hashes,
        training_runs={"stage_one": request.stage_one_run, "stage_two": request.stage_two_run},
        assets={
            "stage_one": describe_model_asset(
                bundle_path,
                artifacts.STAGE_ONE_NAME,
                request.stage_one_weights
            ),
            "stage_two": describe_model_asset(
                bundle_path,
                artifacts.STAGE_TWO_NAME,
                request.stage_two_weights
            ),
            "label_space": describe_asset(bundle_path, Path(artifacts.LABEL_SPACE_NAME)),
            "policy": describe_asset(bundle_path, Path(artifacts.POLICY_NAME))
        },
        delegation=measurements["delegation"],
        environment_versions=collect_run_versions(),
        signature=measurements["signature"],
        policy=context["policy"],
        label_space=context["label_space"],
        stage_two_size=request.stage_two_size
    )

    return build_manifest_v2(spec)


def write_bundle_manifest(manifest: dict, staging_dir: Path) -> str | None:
    schema = load_json(SCHEMA_V2_PATH)

    try:
        validate_manifest(manifest, schema, staging_dir)
    except ValueError as error:
        return f"manifest validation: {error}"

    manifest_text = json.dumps(manifest, indent=JSON_INDENT) + "\n"
    (staging_dir / artifacts.BUNDLE_MANIFEST_NAME).write_text(manifest_text, encoding="utf-8")

    return None


def build_decode_settings(policy: dict) -> decode.DecodeSettings:
    return decode.DecodeSettings(
        class_count=TRAINED_CLASS_COUNT,
        score_threshold=policy["tau_item_low"],
        max_detections=policy["max_items"],
        remove_contained=False
    )


def measure_bundle(request: BundleRequest, context: dict, classifier) -> dict:
    staging_dir = context["staging_dir"]
    eager_runner = load_stage_one_runner(request.stage_one_weights, EAGER_DEVICE)
    program_runner = PteStageOneRunner(staging_dir / artifacts.STAGE_ONE_NAME)
    settings = build_decode_settings(context["policy"])
    decode_report, detections = collect_stage_one_equivalence(
        eager_runner,
        program_runner,
        request.parity_images,
        settings
    )
    crops = build_stage_two_crops(detections, request.stage_two_size)
    stage_two = collect_stage_two_parity(classifier, staging_dir / artifacts.STAGE_TWO_NAME, crops)

    return {"decode": decode_report, "stage_two": stage_two}


def produce_programs(request: BundleRequest, context: dict, classifier) -> dict:
    staging_dir = context["staging_dir"]

    with tempfile.TemporaryDirectory() as work_name:
        program_path, stage_one_report = export_stage_one_program(
            request.stage_one_weights,
            Path(work_name)
        )
        artifacts.copy_into_bundle(program_path, staging_dir, artifacts.STAGE_ONE_NAME)

    stage_two_report = export_stage_two_program(
        classifier,
        request.stage_two_size,
        staging_dir / artifacts.STAGE_TWO_NAME
    )

    return {"stage_one": stage_one_report, "stage_two": stage_two_report}


def build_bundle_report(request: BundleRequest, context: dict, measurements: dict) -> dict:
    staging_dir = context["staging_dir"]
    record = context["record"]
    stage_two = measurements["stage_two"]

    return {
        "bundle_id": request.bundle_id,
        "provenance": {
            "run_id": record["run_id"],
            "git_sha": record["git_sha"],
            "git_dirty": record["git_dirty"],
            "gate_eligible": record["gate_eligible"],
            "worktree_diff_sha256": record["worktree_diff_sha256"]
        },
        "data_slice": "parity images",
        "parity_images": len(request.parity_images),
        "stage_one_decode_equivalence": measurements["decode"],
        "stage_two": stage_two,
        "delegation": measurements["delegation"],
        "timing": {
            "stage_one_host_cpu_ms_mean": measurements["decode"]["host_cpu_ms_program_mean"],
            "stage_two_host_cpu_ms_mean": stage_two.get("host_cpu_ms_mean"),
            "stage_two_host_cpu_ms_p95": stage_two.get("host_cpu_ms_p95"),
            "scope": HOST_SCOPE
        },
        "bytes": {
            "stage_one": (staging_dir / artifacts.STAGE_ONE_NAME).stat().st_size,
            "stage_two": (staging_dir / artifacts.STAGE_TWO_NAME).stat().st_size
        },
        "failures": measurements["failures"]
    }


def check_bundle_request(data_root: Path, request: BundleRequest) -> tuple[Path, Path]:
    target_dir = artifacts.bundle_dir(data_root, request.bundle_id)
    staging_dir = target_dir.with_name(f"{target_dir.name}{STAGING_SUFFIX}")

    if target_dir.exists():
        raise FileExistsError(f"expected a new bundle directory, found {target_dir}")

    if staging_dir.exists():
        raise FileExistsError(f"expected no leftover staging directory, found {staging_dir}")

    if not request.parity_images:
        raise ValueError("expected at least one parity image, found none")

    return target_dir, staging_dir


def run_bundle_steps(request: BundleRequest, context: dict) -> dict:
    staging_dir = context["staging_dir"]
    class_count = len(context["label_space"].classes)
    artifacts.copy_into_bundle(request.label_space_path, staging_dir, artifacts.LABEL_SPACE_NAME)
    artifacts.copy_into_bundle(request.policy_path, staging_dir, artifacts.POLICY_NAME)
    classifier = load_classifier(request.stage_two_weights, class_count)
    delegation_reports = produce_programs(request, context, classifier)
    measurements = measure_bundle(request, context, classifier)
    assertions = {
        "stage one": read_delegation_assertion(delegation_reports["stage_one"]),
        "stage two": read_delegation_assertion(delegation_reports["stage_two"])
    }
    measurements["delegation"] = {
        "stage_one": summarize_delegation(delegation_reports["stage_one"]),
        "stage_two": summarize_delegation(delegation_reports["stage_two"])
    }
    measurements["signature"] = {
        "detection_shape": measurements["decode"]["detection_shape"],
        "prototype_shape": measurements["decode"]["prototype_shape"]
    }
    measurements["failures"] = collect_bundle_failures(
        assertions,
        measurements["decode"],
        measurements["stage_two"],
        class_count
    )

    return measurements


def finalize_bundle(request: BundleRequest, context: dict, measurements: dict) -> list[str]:
    staging_dir = context["staging_dir"]
    failures = measurements["failures"]

    if not failures:
        manifest = build_bundle_manifest(request, context, measurements)
        manifest_failure = write_bundle_manifest(manifest, staging_dir)

        if manifest_failure is not None:
            failures.append(manifest_failure)

    report = build_bundle_report(request, context, measurements)
    report_text = json.dumps(report, indent=JSON_INDENT) + "\n"
    (staging_dir / artifacts.TRAINED_EXPORT_NAME).write_text(report_text, encoding="utf-8")
    (context["run_dir"] / artifacts.TRAINED_EXPORT_NAME).write_text(report_text, encoding="utf-8")
    artifacts.write_sha256sums(staging_dir)

    return failures


def start_bundle_run(data_root: Path, request: BundleRequest, label_space) -> tuple:
    inputs = {
        "stage_one_weights": request.stage_one_weights,
        "stage_two_weights": request.stage_two_weights,
        "label_space": request.label_space_path,
        "policy": request.policy_path
    }
    parents = []

    for run_id in (request.stage_one_run, request.stage_two_run):
        if run_id is not None:
            parents.append(run_id)

    data_hashes = build_data_hashes(data_root, label_space)
    config = {"bundle_id": request.bundle_id, "parity_images": len(request.parity_images)}
    run = start_run(
        "export-bundle",
        config,
        inputs=inputs,
        parents=parents,
        data_hashes=data_hashes
    )
    record = json.loads((run.run_dir / "run.json").read_text(encoding="utf-8"))

    return run.run_dir, record, data_hashes


def export_bundle(data_root: Path, **options) -> list[str]:
    request = BundleRequest(**options)
    target_dir, staging_dir = check_bundle_request(data_root, request)
    label_space = read_label_space(request.label_space_path)
    policy = json.loads(request.policy_path.read_text(encoding="utf-8"))
    policy_from_json(policy)
    run_dir, record, data_hashes = start_bundle_run(data_root, request, label_space)
    context = {
        "staging_dir": staging_dir,
        "run_dir": run_dir,
        "record": record,
        "data_hashes": data_hashes,
        "label_space": label_space,
        "policy": policy
    }
    staging_dir.mkdir(parents=True)

    try:
        measurements = run_bundle_steps(request, context)
        failures = finalize_bundle(request, context, measurements)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    staging_dir.rename(target_dir)
    finish_run(run_dir, collect_bundle_outputs(target_dir))

    return failures


def collect_bundle_outputs(bundle_path: Path) -> dict[str, Path]:
    outputs = {}

    for file_path in sorted(bundle_path.iterdir()):
        outputs[file_path.name] = file_path

    return outputs


def summarize_bundle(failures: list[str], bundle_path: Path) -> list[str]:
    lines = [f"bundle {bundle_path}"]
    report_path = bundle_path / artifacts.TRAINED_EXPORT_NAME
    report = json.loads(report_path.read_text(encoding="utf-8"))
    delegation = report["delegation"]
    lines.append(
        f"delegation stage one non_delegated {delegation['stage_one']['non_delegated']} "
        f"subgraphs {delegation['stage_one']['subgraphs']}, "
        f"stage two non_delegated {delegation['stage_two']['non_delegated']} "
        f"subgraphs {delegation['stage_two']['subgraphs']}"
    )
    lines.append(
        f"stage one decode equivalence {report['stage_one_decode_equivalence']['passed']}, "
        f"stage two parity {report['stage_two']['passed']}"
    )

    for failure in failures:
        lines.append(f"FAILED {failure}")

    if not failures:
        lines.append("bundle passed every check")

    return lines


def build_bundle_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="caloreye export trained bundle")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    parser.add_argument("--bundle-id", required=True)
    parser.add_argument("--stage-one-weights", type=Path, required=True)
    parser.add_argument("--stage-two-weights", type=Path, required=True)
    parser.add_argument("--label-space", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--parity-list", type=Path, required=True)
    parser.add_argument("--stage-two-size", type=int, default=preprocess.STAGE_TWO_SIZE)
    parser.add_argument("--stage-one-run")
    parser.add_argument("--stage-two-run")

    return parser


def run_bundle_command(argv: list[str]) -> list[str]:
    arguments = build_bundle_parser().parse_args(argv)
    data_root = arguments.data_root
    image_paths = read_parity_images(arguments.parity_list, data_root)
    failures = export_bundle(
        data_root,
        stage_one_weights=arguments.stage_one_weights,
        stage_two_weights=arguments.stage_two_weights,
        label_space_path=arguments.label_space,
        policy_path=arguments.policy,
        bundle_id=arguments.bundle_id,
        parity_images=image_paths,
        stage_two_size=arguments.stage_two_size,
        stage_one_run=arguments.stage_one_run,
        stage_two_run=arguments.stage_two_run
    )

    return summarize_bundle(failures, artifacts.bundle_dir(data_root, arguments.bundle_id))


def main(argv: list[str] | None = None) -> list[str]:
    if argv and argv[0] == BUNDLE_MODE:
        return run_bundle_command(argv[1:])

    parser = argparse.ArgumentParser(prog="caloreye export trained")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    arguments = parser.parse_args(argv)

    return run_trained_export(arguments.data_root)
