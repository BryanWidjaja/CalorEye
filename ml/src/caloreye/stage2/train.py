import argparse
import csv
import json
import logging
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import timm
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from caloreye.artifacts import publish_file, sha256_file
from caloreye.contracts import (
    CONTRACTS_DIR,
    LABEL_SPACE_MODES,
    SPLIT_CALIB,
    SPLIT_TEST_WEB,
    LabelSpace,
)
from caloreye.data.export_s2 import CLASS_SOURCE_IDS, NOT_FOOD_INDEX, ORIGIN_GT_BOX, ORIGIN_WHOLE
from caloreye.data.manifest import WORK_DIR_NAME
from caloreye.data.nonfood import IMPORTED_SOURCE_ID, SCRAPED_SOURCE_ID, VAL_SPLIT_NAME
from caloreye.evalx.metrics import (
    accuracy,
    confusion_matrix,
    macro_f1,
    per_class_report,
    safe_divide,
)
from caloreye.evalx.stage2 import (
    StageTwoItems,
    build_confusion,
    build_family_lookup,
    compute_macro_f1,
    list_admitted_indices,
    stage_two_section,
)
from caloreye.export.bundle import CLASS_ROWS
from caloreye.labelspace import (
    MODE_GROUPS,
    MODE_OTHER,
    MODE_PILOT,
    MODE_WIDE,
    build_groups_label_space,
    build_other_label_space,
    build_pilot_label_space,
    build_wide_label_space,
    compute_admission,
    write_label_space,
)
from caloreye.paths import get_data_root_dir
from caloreye.preprocess import prepare_stage_two_input
from caloreye.runs import publishweights, set_seed, start_run
from caloreye.stage2.dataset import (
    LOADER_WARMUP_BATCHES,
    LOOKALIKE_SOURCE_IDS,
    SPLIT_TRAIN,
    SPLIT_VAL,
    CropDataset,
    CropDatasetV2,
    augment_image,
    build_cache,
    build_uncleaned_rows,
    build_unseen_rows,
    ensure_cache,
    load_crop_rows_v2,
    load_split_rows,
    make_crop_v2,
    measure_loader_speed,
    origin_mix_weights,
    read_cached_image,
    sampler_weights,
)
from caloreye.taxonomy import group_id_for_source, read_class_map

MODEL_NAME = "efficientnet_b0.ra4_e3600_r224_in1k"
MODEL_DIR_NAME = "models"
TRAINED_WEIGHTS_NAME = "efficientnet-b0-seven-trained.pt"
CLASS_NAMES = [name for _, name in CLASS_ROWS]
CLASS_COUNT = len(CLASS_NAMES)
SEED = 0
BATCH_SIZE = 64
WORKER_COUNT = 8
HEAD_EPOCHS = 2
FULL_EPOCHS = 14
HEAD_LEARNING_RATE = 1e-3
BACKBONE_LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.02
LABEL_SMOOTHING = 0.1
WARMUP_EPOCHS = 1
TOP_LOSS_COUNT = 20
CONFIDENCE_CUTS = (0.5, 0.7, 0.9)
QUANTILES = (0.1, 0.5, 0.9)
GEPREK_INDEX = CLASS_SOURCE_IDS.index("6")
FRIED_CHICKEN_INDEX = CLASS_SOURCE_IDS.index("5")
VARIANT_CLEANED = "cleaned"
VARIANT_UNCLEANED = "uncleaned"
METRICS_NAME = "stage2_metrics.json"
BEST_NAME = "best.pt"
LAST_NAME = "last.pt"
JSON_INDENT = 2
EVAL_BATCH_SIZE = 128
CANDIDATES_DIR_NAME = "v3-candidates"
CLASS_MAP_PATH = CONTRACTS_DIR / "class_map.csv"
LABEL_SPACE_NAME = "label_space.json"
OUTPUT_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
IMAGE_SIZES = (224, 256)
DEFAULT_IMAGE_SIZE = 224
EPOCH_SAMPLES = 60000
COMPACT_ROW_KEYS = (
    "image_id",
    "path",
    "origin",
    "s2_index",
    "class_id",
    "sample_weight",
    "x0",
    "y0",
    "x1",
    "y1",
    "source_id",
    "group_id"
)
HEAD_EPOCH_SHARE = 0.125
FIXRES_EPOCHS = 3
FIXRES_BACKBONE_LEARNING_RATE = 2e-5
FIXRES_HEAD_LEARNING_RATE = 1e-4
LOADER_SPEED_BATCHES = 20
V2_WORKER_COUNT = 4
V2_RUN_NAME = "stage2-train-v2"
ADMISSION_SPLITS = (SPLIT_TRAIN, SPLIT_CALIB, SPLIT_TEST_WEB)
ADMISSION_READ_COLUMNS = ["class_id", "split", "host", "origin"]
ADMISSION_COLUMNS = ["class_id", "split", "host"]
VAL_LABEL_SOURCE = "query/teacher instance labels, web val"
SELECTION_METRIC = "val_admitted_macro_f1"
DEVICE_AUTO = "auto"
DEVICE_CUDA = "cuda"
BYTES_PER_MEGABYTE = 1024 * 1024

@dataclass
class TrainState:
    optimizer: torch.optim.Optimizer
    scheduler: object
    scaler: torch.amp.GradScaler

@dataclass
class RunSetup:
    data_root: Path
    run_dir: Path
    train_rows: list
    val_rows: list
    unseen_rows: list
    publish: bool

def create_model(class_count: int = CLASS_COUNT) -> torch.nn.Module:
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=class_count)

    return model.cuda()

def make_loader(dataset: CropDataset, is_train: bool, weights: list[float] | None) -> DataLoader:
    if is_train:
        generator = torch.Generator().manual_seed(SEED)
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset), generator=generator)

        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=WORKER_COUNT,
            drop_last=True,
            pin_memory=True,
            persistent_workers=True
        )

    return DataLoader(
        dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=WORKER_COUNT,
        pin_memory=True
    )

def collect_logits(model: torch.nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logit_parts = []
    label_parts = []

    with torch.inference_mode():
        for images, labels, _ in loader:
            logit_parts.append(model(images.cuda(non_blocking=True)).cpu().numpy())
            label_parts.append(labels.numpy())

    return np.concatenate(logit_parts), np.concatenate(label_parts)

def set_phase_mode(model: torch.nn.Module, is_head_only: bool) -> None:
    model.train()

    if is_head_only:
        model.eval()
        model.get_classifier().train()

def train_one_epoch(
        model: torch.nn.Module,
        loader: DataLoader,
        state: TrainState,
        is_head_only: bool
    ) -> float:
    set_phase_mode(model, is_head_only)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    total_loss = 0.0
    batch_count = 0

    for images, labels, _ in loader:
        images = images.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)
        state.optimizer.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.float16):
            loss = criterion(model(images), labels)

        state.scaler.scale(loss).backward()
        state.scaler.step(state.optimizer)
        state.scaler.update()

        if state.scheduler is not None:
            state.scheduler.step()

        total_loss += float(loss)
        batch_count += 1

    return total_loss / max(batch_count, 1)

def build_full_optimizer(model: torch.nn.Module, iterations_per_epoch: int):
    head_parameters = list(model.get_classifier().parameters())
    head_ids = {id(parameter) for parameter in head_parameters}
    backbone_parameters = []

    for parameter in model.parameters():
        parameter.requires_grad = True

        if id(parameter) not in head_ids:
            backbone_parameters.append(parameter)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": BACKBONE_LEARNING_RATE},
            {"params": head_parameters, "lr": HEAD_LEARNING_RATE}
        ],
        weight_decay=WEIGHT_DECAY
    )
    warmup_iterations = WARMUP_EPOCHS * iterations_per_epoch
    total_iterations = FULL_EPOCHS * iterations_per_epoch

    def schedule(iteration: int) -> float:
        if iteration < warmup_iterations:
            return (iteration + 1) / warmup_iterations

        progress = (iteration - warmup_iterations) / max(total_iterations - warmup_iterations, 1)

        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

def build_head_optimizer(model: torch.nn.Module):
    for parameter in model.parameters():
        parameter.requires_grad = False

    head_parameters = list(model.get_classifier().parameters())

    for parameter in head_parameters:
        parameter.requires_grad = True

    return torch.optim.AdamW(head_parameters, lr=HEAD_LEARNING_RATE, weight_decay=WEIGHT_DECAY)

def evaluate_split(logits: np.ndarray, labels: np.ndarray, rows: list[dict]) -> dict:
    predictions = logits.argmax(axis=1)
    matrix = confusion_matrix(labels, predictions, CLASS_COUNT)
    result = {
        "count": len(rows),
        "accuracy": accuracy(matrix),
        "macro_f1": macro_f1(matrix),
        "per_class": per_class_report(matrix, CLASS_NAMES),
        "confusion": matrix.tolist(),
        "geprek_as_fried_chicken": int(matrix[GEPREK_INDEX, FRIED_CHICKEN_INDEX]),
        "fried_chicken_as_geprek": int(matrix[FRIED_CHICKEN_INDEX, GEPREK_INDEX])
    }

    return result

def evaluate_by_origin(logits: np.ndarray, labels: np.ndarray, rows: list[dict]) -> dict:
    summary = {"combined": evaluate_split(logits, labels, rows)}

    for origin in (ORIGIN_WHOLE, ORIGIN_GT_BOX, "bukan_makanan"):
        positions = [index for index, row in enumerate(rows) if row["origin"] == origin]

        if not positions:
            continue

        subset_rows = [rows[index] for index in positions]
        summary[origin] = evaluate_split(logits[positions], labels[positions], subset_rows)

    return summary

def evaluate_real_nonfood(
        model: torch.nn.Module,
        data_root: Path,
        val_rows: list[dict],
        val_logits: np.ndarray,
        val_labels: np.ndarray
    ) -> dict:
    real_rows = load_split_rows(data_root, VAL_SPLIT_NAME)

    if not real_rows:
        return {}

    build_cache(data_root, real_rows)
    real_logits, real_labels = collect_logits(
        model,
        make_loader(CropDataset(data_root, real_rows, False, SEED), False, None)
    )
    dish_positions = [index for index, row in enumerate(val_rows) if row["origin"] != "bukan_makanan"]
    mixed_rows = [val_rows[index] for index in dish_positions] + real_rows
    mixed_logits = np.concatenate([val_logits[dish_positions], real_logits])
    mixed_labels = np.concatenate([val_labels[dish_positions], real_labels])
    predicted_not_food = real_logits.argmax(axis=1) == NOT_FOOD_INDEX
    sources = np.array([row["source_id"] for row in real_rows])
    summary = {
        "count": len(real_rows),
        "not_food_recall": float(predicted_not_food.mean()),
        "mixed_with_dish_val": evaluate_split(mixed_logits, mixed_labels, mixed_rows)
    }

    for source_id in (IMPORTED_SOURCE_ID, SCRAPED_SOURCE_ID):
        mask = sources == source_id

        if mask.any():
            summary[f"not_food_recall_{source_id}"] = float(predicted_not_food[mask].mean())
            summary[f"count_{source_id}"] = int(mask.sum())

    return summary

def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)

    return exponentials / exponentials.sum(axis=1, keepdims=True)

def describe_unseen(logits: np.ndarray, rows: list[dict]) -> dict:
    probabilities = softmax_numpy(logits)
    maxima = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    sources = np.array([row["source_id"] for row in rows])
    groups = {"all_unseen": np.ones(len(rows), dtype=bool)}

    for source_id in LOOKALIKE_SOURCE_IDS:
        groups[f"lookalike_{source_id}"] = sources == source_id

    summary = {}

    for name, mask in groups.items():
        if not mask.any():
            continue

        group_max = maxima[mask]
        distribution = np.bincount(predictions[mask], minlength=CLASS_COUNT) / mask.sum()
        summary[name] = {
            "count": int(mask.sum()),
            "max_softmax_quantiles": {
                str(cut): float(np.quantile(group_max, cut)) for cut in QUANTILES
            },
            "share_above": {str(cut): float((group_max >= cut).mean()) for cut in CONFIDENCE_CUTS},
            "predicted_distribution": {
                CLASS_NAMES[index]: float(share) for index, share in enumerate(distribution)
            }
        }

    return summary

def write_top_loss(
        logits: np.ndarray,
        labels: np.ndarray,
        rows: list[dict],
        output_path: Path
    ) -> None:
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_norm = np.log(np.exp(shifted).sum(axis=1))
    losses = log_norm - shifted[np.arange(len(labels)), labels]
    predictions = logits.argmax(axis=1)

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["class", "image_id", "path", "origin", "loss", "predicted"])

        for class_index in range(CLASS_COUNT):
            positions = np.flatnonzero(labels == class_index)
            ordered = positions[np.argsort(-losses[positions])][:TOP_LOSS_COUNT]

            for position in ordered:
                row = rows[position]
                writer.writerow(
                    [
                        CLASS_NAMES[class_index],
                        row["image_id"],
                        row["path"],
                        row["origin"],
                        f"{losses[position]:.4f}",
                        CLASS_NAMES[predictions[position]]
                    ]
                )

def prepare_rows(data_root: Path, variant: str) -> tuple[list[dict], list[dict], list[dict]]:
    train_rows = load_split_rows(data_root, SPLIT_TRAIN)

    if variant == VARIANT_UNCLEANED:
        train_rows = train_rows + build_uncleaned_rows(data_root)

    val_rows = load_split_rows(data_root, SPLIT_VAL)
    unseen_rows = build_unseen_rows(data_root)
    build_cache(data_root, train_rows + val_rows + unseen_rows)

    return train_rows, val_rows, unseen_rows

def fit_model(
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        run_dir: Path,
        class_count: int
    ) -> list[dict]:
    scaler = torch.amp.GradScaler("cuda")
    history = []
    best_f1 = -1.0
    head_optimizer = build_head_optimizer(model)

    for epoch in range(HEAD_EPOCHS + FULL_EPOCHS):
        is_head_only = epoch < HEAD_EPOCHS

        if epoch == HEAD_EPOCHS:
            optimizer, scheduler = build_full_optimizer(model, len(train_loader))
            state = TrainState(optimizer, scheduler, scaler)

        if is_head_only:
            state = TrainState(head_optimizer, None, scaler)

        loss = train_one_epoch(model, train_loader, state, is_head_only)
        logits, labels = collect_logits(model, val_loader)
        matrix = confusion_matrix(labels, logits.argmax(axis=1), class_count)
        epoch_f1 = macro_f1(matrix)
        history.append({"epoch": epoch + 1, "train_loss": loss, "val_macro_f1": epoch_f1})
        logging.warning("epoch %d loss %.4f val macro f1 %.4f", epoch + 1, loss, epoch_f1)
        torch.save(model.state_dict(), run_dir / LAST_NAME)

        if epoch_f1 > best_f1:
            best_f1 = epoch_f1
            torch.save(model.state_dict(), run_dir / BEST_NAME)

    return history

def run_training(data_root: Path, variant: str, publish: bool) -> list[str]:
    set_seed(SEED)
    torch.backends.cudnn.benchmark = True
    run_dir = start_run("stage2-train", {"variant": variant, "seed": SEED}).run_dir
    train_rows, val_rows, unseen_rows = prepare_rows(data_root, variant)
    train_dataset = CropDataset(data_root, train_rows, True, SEED)
    train_weights = sampler_weights(train_rows, CLASS_COUNT, NOT_FOOD_INDEX)
    train_loader = make_loader(train_dataset, True, train_weights)
    val_loader = make_loader(CropDataset(data_root, val_rows, False, SEED), False, None)
    model = create_model()
    setup = RunSetup(data_root, run_dir, train_rows, val_rows, unseen_rows, publish)
    started = time.time()
    history = fit_model(model, train_loader, val_loader, run_dir, CLASS_COUNT)

    return finish_run(model, setup, history, started)

def finish_run(
        model: torch.nn.Module,
        setup: RunSetup,
        history: list[dict],
        started: float
    ) -> list[str]:
    data_root = setup.data_root
    run_dir = setup.run_dir
    train_rows = setup.train_rows
    val_rows = setup.val_rows
    unseen_rows = setup.unseen_rows
    model.load_state_dict(torch.load(run_dir / BEST_NAME))
    val_logits, val_labels = collect_logits(
        model,
        make_loader(CropDataset(data_root, val_rows, False, SEED), False, None)
    )
    unseen_logits, _ = collect_logits(
        model,
        make_loader(CropDataset(data_root, unseen_rows, False, SEED), False, None)
    )
    train_logits, train_labels = collect_logits(
        model,
        make_loader(CropDataset(data_root, train_rows, False, SEED), False, None)
    )
    top_loss_path = data_root / WORK_DIR_NAME / f"s2_toploss-{run_dir.name}.csv"
    write_top_loss(train_logits, train_labels, train_rows, top_loss_path)
    report = {
        "data_slice": "web_val",
        "wall_seconds": time.time() - started,
        "history": history,
        "val": evaluate_by_origin(val_logits, val_labels, val_rows),
        "val_real": evaluate_real_nonfood(model, data_root, val_rows, val_logits, val_labels),
        "unseen": describe_unseen(unseen_logits, unseen_rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "top_loss_csv": str(top_loss_path),
        "not_food_index": NOT_FOOD_INDEX
    }
    (run_dir / METRICS_NAME).write_text(json.dumps(report, indent=JSON_INDENT), encoding="utf-8")

    if setup.publish:
        publishweights(run_dir / BEST_NAME, data_root / MODEL_DIR_NAME / TRAINED_WEIGHTS_NAME)

    combined = report["val"]["combined"]

    return [
        f"val combined accuracy {combined['accuracy']:.4f} macro f1 {combined['macro_f1']:.4f}",
        f"report {run_dir / METRICS_NAME}"
    ]

@dataclass(frozen=True)
class TrainSettings:
    data_root: Path
    crops_path: Path
    mode: str
    image_size: int
    epochs: int
    epoch_samples: int
    init_weights_path: Path | None
    output_name: str
    workers: int
    batch_size: int
    device_name: str

@dataclass(frozen=True)
class PhasePlan:
    head_epochs: int
    full_epochs: int
    backbone_learning_rate: float
    head_learning_rate: float
    warmup_epochs: int

@dataclass(frozen=True)
class ScoreContext:
    class_count: int
    admitted: np.ndarray
    family_of_class: np.ndarray

@dataclass
class FitInputs:
    model: torch.nn.Module
    train_loader: DataLoader
    val_loader: DataLoader
    device: torch.device
    context: ScoreContext
    run_dir: Path

@dataclass
class FitResult:
    history: list
    best_epoch: int
    best_logits: np.ndarray
    best_labels: np.ndarray

@dataclass
class V2Setup:
    label_space: LabelSpace
    train_rows: list
    val_rows: list
    train_loader: DataLoader
    val_loader: DataLoader

class SizedCropDataset(CropDatasetV2):
    def __init__(self, data_root: Path, rows: list[dict], is_train: bool, image_size: int):
        super().__init__(data_root, rows, is_train, SEED)
        self.image_size = image_size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows[index]
        rng = random.Random()

        if not self.is_train:
            rng = random.Random(self.seed + index)

        image = read_cached_image(self.data_root, row["image_id"])
        crop = make_crop_v2(image, row, self.is_train, rng, self.pred_extra_jitter)

        if self.is_train:
            crop = augment_image(crop, rng)

        tensor = prepare_stage_two_input(np.ascontiguousarray(crop), self.image_size)[0]

        return tensor, int(row["s2_index"]), index

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="caloreye stage2 train")
    parser.add_argument("--data-root", type=Path, default=get_data_root_dir())
    variants = [VARIANT_CLEANED, VARIANT_UNCLEANED]
    parser.add_argument("--variant", choices=variants, default=VARIANT_CLEANED)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--crops", type=Path, default=None)
    parser.add_argument("--label-space", choices=list(LABEL_SPACE_MODES), default=MODE_WIDE)
    parser.add_argument("--image-size", type=int, choices=IMAGE_SIZES, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--epoch-samples", type=int, default=EPOCH_SAMPLES)
    parser.add_argument("--init-weights", type=Path, default=None)
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--workers", type=int, default=V2_WORKER_COUNT)
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default=DEVICE_AUTO)

    return parser

def resolve_epochs(arguments: argparse.Namespace) -> int:
    if arguments.epochs is not None:
        return arguments.epochs

    if arguments.init_weights is not None:
        return FIXRES_EPOCHS

    return HEAD_EPOCHS + FULL_EPOCHS

def resolve_output_name(arguments: argparse.Namespace) -> str:
    if arguments.output_name is not None:
        return arguments.output_name

    return f"s2-{arguments.label_space}-{arguments.image_size}"

def settings_from_arguments(arguments: argparse.Namespace) -> TrainSettings:
    return TrainSettings(
        data_root=arguments.data_root,
        crops_path=arguments.crops,
        mode=arguments.label_space,
        image_size=arguments.image_size,
        epochs=resolve_epochs(arguments),
        epoch_samples=arguments.epoch_samples,
        init_weights_path=arguments.init_weights,
        output_name=resolve_output_name(arguments),
        workers=arguments.workers,
        batch_size=arguments.batch,
        device_name=arguments.device
    )

def describe_settings(settings: TrainSettings) -> dict:
    return {
        "seed": SEED,
        "mode": settings.mode,
        "crops": str(settings.crops_path),
        "image_size": settings.image_size,
        "epochs": settings.epochs,
        "epoch_samples": settings.epoch_samples,
        "init_weights": str(settings.init_weights_path),
        "output_name": settings.output_name,
        "batch_size": settings.batch_size
    }

def check_output_name(output_name: str) -> None:
    if OUTPUT_NAME_PATTERN.fullmatch(output_name) is None:
        raise ValueError(
            f"expected an output name of letters, digits, dot, dash and underscore, "
            f"found {output_name!r}"
        )

    if output_name == Path(TRAINED_WEIGHTS_NAME).stem:
        raise ValueError(f"expected a name other than the v2 weights {TRAINED_WEIGHTS_NAME}")

def resolve_device(device_name: str) -> torch.device:
    if device_name == DEVICE_AUTO:
        if torch.cuda.is_available():
            return torch.device(DEVICE_CUDA)

        return torch.device("cpu")

    return torch.device(device_name)

def plan_phases(settings: TrainSettings) -> PhasePlan:
    if settings.init_weights_path is not None:
        return PhasePlan(
            head_epochs=0,
            full_epochs=settings.epochs,
            backbone_learning_rate=FIXRES_BACKBONE_LEARNING_RATE,
            head_learning_rate=FIXRES_HEAD_LEARNING_RATE,
            warmup_epochs=0
        )

    head_epochs = min(HEAD_EPOCHS, int(settings.epochs * HEAD_EPOCH_SHARE))

    return PhasePlan(
        head_epochs=head_epochs,
        full_epochs=settings.epochs - head_epochs,
        backbone_learning_rate=BACKBONE_LEARNING_RATE,
        head_learning_rate=HEAD_LEARNING_RATE,
        warmup_epochs=WARMUP_EPOCHS
    )

def read_admission_frame(crops_path: Path) -> pl.DataFrame:
    frame = pl.read_parquet(crops_path, columns=ADMISSION_READ_COLUMNS)
    is_gt_box = pl.col("origin") == ORIGIN_GT_BOX
    is_admission_split = pl.col("split").is_in(list(ADMISSION_SPLITS))
    selected = frame.filter(is_gt_box & is_admission_split)

    return selected.select(ADMISSION_COLUMNS)

def build_group_admission(frame: pl.DataFrame) -> dict:
    admission = compute_admission(frame)
    mapping = {}

    for class_id in frame.get_column("class_id").unique().to_list():
        mapping[class_id] = group_id_for_source(class_id)

    grouped = frame.with_columns(pl.col("class_id").replace(mapping))
    admission.update(compute_admission(grouped))

    return admission

def build_label_space(settings: TrainSettings, admission_frame: pl.DataFrame) -> LabelSpace:
    class_rows = read_class_map(CLASS_MAP_PATH)
    class_map_sha256 = sha256_file(CLASS_MAP_PATH)

    if settings.mode == MODE_PILOT:
        return build_pilot_label_space(class_rows, class_map_sha256)

    if settings.mode == MODE_OTHER:
        return build_other_label_space(class_rows, class_map_sha256)

    if settings.mode == MODE_WIDE:
        admission = compute_admission(admission_frame)

        return build_wide_label_space(class_rows, admission, class_map_sha256)

    if settings.mode == MODE_GROUPS:
        admission = build_group_admission(admission_frame)

        return build_groups_label_space(class_rows, admission, class_map_sha256)

    raise ValueError(f"expected a label space mode in {LABEL_SPACE_MODES}, found {settings.mode}")

def compact_rows(rows: list[dict]) -> list[dict]:
    compact = []

    for row in rows:
        kept = {}

        for key in COMPACT_ROW_KEYS:
            if key in row:
                kept[key] = row[key]

        compact.append(kept)

    return compact

def select_known_rows(rows: list[dict]) -> list[dict]:
    known = []

    for row in rows:
        if row["s2_index"] >= 0:
            known.append(row)

    return known

def load_training_rows(
        settings: TrainSettings,
        label_space: LabelSpace
    ) -> tuple[list[dict], list[dict]]:
    train_rows = compact_rows(load_crop_rows_v2(settings.crops_path, SPLIT_TRAIN, label_space))
    val_rows = load_crop_rows_v2(
        settings.crops_path,
        SPLIT_VAL,
        label_space,
        origins=(ORIGIN_GT_BOX,)
    )
    val_rows = compact_rows(select_known_rows(val_rows))

    if not train_rows or not val_rows:
        raise ValueError(
            f"expected train and val rows, found {len(train_rows)} train and {len(val_rows)} val"
        )

    ensure_cache(settings.data_root, train_rows + val_rows)

    return train_rows, val_rows

def make_v2_train_loader(
        settings: TrainSettings,
        rows: list[dict],
        label_space: LabelSpace
    ) -> DataLoader:
    if settings.epoch_samples < settings.batch_size:
        raise ValueError(
            f"expected epoch samples of at least {settings.batch_size}, "
            f"found {settings.epoch_samples}"
        )

    dataset = SizedCropDataset(settings.data_root, rows, True, settings.image_size)
    weights = origin_mix_weights(rows, len(label_space.classes), label_space.not_food_index)
    generator = torch.Generator().manual_seed(SEED)
    sampler = WeightedRandomSampler(
        weights,
        num_samples=settings.epoch_samples,
        replacement=True,
        generator=generator
    )

    return DataLoader(
        dataset,
        batch_size=settings.batch_size,
        sampler=sampler,
        num_workers=settings.workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=settings.workers > 0
    )

def make_v2_eval_loader(settings: TrainSettings, rows: list[dict]) -> DataLoader:
    dataset = SizedCropDataset(settings.data_root, rows, False, settings.image_size)

    return DataLoader(
        dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=settings.workers,
        pin_memory=torch.cuda.is_available()
    )

def measure_train_speed(settings: TrainSettings, dataset: SizedCropDataset) -> float:
    available = len(dataset) // settings.batch_size
    batches = max(min(LOADER_SPEED_BATCHES, available - LOADER_WARMUP_BATCHES), 1)

    return measure_loader_speed(dataset, settings.batch_size, settings.workers, batches)

def build_model(class_count: int, is_pretrained: bool) -> torch.nn.Module:
    return timm.create_model(MODEL_NAME, pretrained=is_pretrained, num_classes=class_count)

def create_v2_model(
        settings: TrainSettings,
        class_count: int,
        device: torch.device
    ) -> torch.nn.Module:
    is_pretrained = settings.init_weights_path is None
    model = build_model(class_count, is_pretrained)

    if settings.init_weights_path is not None:
        state = torch.load(settings.init_weights_path, map_location="cpu")
        model.load_state_dict(state)

    return model.to(device)

def make_cosine_schedule(warmup_iterations: int, total_iterations: int):
    def schedule(iteration: int) -> float:
        if iteration < warmup_iterations:
            return (iteration + 1) / warmup_iterations

        progress = (iteration - warmup_iterations) / max(total_iterations - warmup_iterations, 1)

        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return schedule

def build_phase_optimizer(model: torch.nn.Module, plan: PhasePlan, iterations_per_epoch: int):
    head_parameters = list(model.get_classifier().parameters())
    head_ids = {id(parameter) for parameter in head_parameters}
    backbone_parameters = []

    for parameter in model.parameters():
        parameter.requires_grad = True

        if id(parameter) not in head_ids:
            backbone_parameters.append(parameter)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": plan.backbone_learning_rate},
            {"params": head_parameters, "lr": plan.head_learning_rate}
        ],
        weight_decay=WEIGHT_DECAY
    )
    schedule = make_cosine_schedule(
        plan.warmup_epochs * iterations_per_epoch,
        plan.full_epochs * iterations_per_epoch
    )

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

def train_epoch_on_device(
        model: torch.nn.Module,
        loader: DataLoader,
        state: TrainState,
        device: torch.device,
        is_head_only: bool
    ) -> float:
    set_phase_mode(model, is_head_only)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    is_cuda = device.type == DEVICE_CUDA
    total_loss = 0.0
    batch_count = 0

    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        state.optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device.type, dtype=torch.float16, enabled=is_cuda):
            loss = criterion(model(images), labels)

        state.scaler.scale(loss).backward()
        state.scaler.step(state.optimizer)
        state.scaler.update()

        if state.scheduler is not None:
            state.scheduler.step()

        total_loss += float(loss)
        batch_count += 1

    return total_loss / max(batch_count, 1)

def collect_logits_on_device(
        model: torch.nn.Module,
        loader: DataLoader,
        device: torch.device
    ) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logit_parts = []
    label_parts = []

    with torch.inference_mode():
        for images, labels, _ in loader:
            logit_parts.append(model(images.to(device, non_blocking=True)).cpu().numpy())
            label_parts.append(labels.numpy())

    return np.concatenate(logit_parts), np.concatenate(label_parts)

def build_score_context(label_space: LabelSpace) -> ScoreContext:
    family_of_class, _ = build_family_lookup(label_space)

    return ScoreContext(
        class_count=len(label_space.classes),
        admitted=list_admitted_indices(label_space),
        family_of_class=family_of_class
    )

def compute_admitted_macro_f1(matrix: np.ndarray, admitted: np.ndarray) -> float:
    true_positives = np.diag(matrix).astype(float)
    supports = matrix.sum(axis=1).astype(float)
    predicted_totals = matrix.sum(axis=0).astype(float)
    scores = []

    for index in admitted:
        if supports[index] == 0:
            continue

        precision = safe_divide(true_positives[index], predicted_totals[index])
        recall = safe_divide(true_positives[index], supports[index])
        scores.append(safe_divide(2 * precision * recall, precision + recall))

    if not scores:
        return 0.0

    return float(np.mean(scores))

def score_epoch(logits: np.ndarray, labels: np.ndarray, context: ScoreContext) -> dict:
    predictions = logits.argmax(axis=1)
    matrix = build_confusion(labels, predictions, context.class_count)
    family_correct = context.family_of_class[predictions] == context.family_of_class[labels]

    return {
        "val_top1": float((predictions == labels).mean()),
        "val_macro_f1": compute_macro_f1(matrix),
        "val_admitted_macro_f1": compute_admitted_macro_f1(matrix, context.admitted),
        "val_family_top1": float(family_correct.mean())
    }

def is_better_epoch(candidate: dict, incumbent: dict | None) -> bool:
    if incumbent is None:
        return True

    candidate_key = (candidate[SELECTION_METRIC], candidate["val_top1"])
    incumbent_key = (incumbent[SELECTION_METRIC], incumbent["val_top1"])

    return candidate_key > incumbent_key

def select_best_epoch(history: list[dict]) -> int:
    best = None

    for entry in history:
        if is_better_epoch(entry, best):
            best = entry

    return best["epoch"]

def build_full_state(inputs: FitInputs, plan: PhasePlan, scaler: torch.amp.GradScaler) -> TrainState:
    optimizer, scheduler = build_phase_optimizer(
        inputs.model,
        plan,
        len(inputs.train_loader)
    )

    return TrainState(optimizer, scheduler, scaler)

def run_one_epoch(
        inputs: FitInputs,
        state: TrainState,
        epoch: int,
        is_head_only: bool
    ) -> tuple[dict, np.ndarray, np.ndarray]:
    loss = train_epoch_on_device(
        inputs.model,
        inputs.train_loader,
        state,
        inputs.device,
        is_head_only
    )
    logits, labels = collect_logits_on_device(inputs.model, inputs.val_loader, inputs.device)
    entry = {"epoch": epoch + 1, "train_loss": loss}
    entry.update(score_epoch(logits, labels, inputs.context))

    return entry, logits, labels

def fit_v2(inputs: FitInputs, plan: PhasePlan) -> FitResult:
    scaler = torch.amp.GradScaler(DEVICE_CUDA, enabled=inputs.device.type == DEVICE_CUDA)
    state = None

    if plan.head_epochs > 0:
        state = TrainState(build_head_optimizer(inputs.model), None, scaler)

    history = []
    best_entry = None
    best_logits = None
    best_labels = None

    for epoch in range(plan.head_epochs + plan.full_epochs):
        if epoch == plan.head_epochs:
            state = build_full_state(inputs, plan, scaler)

        entry, logits, labels = run_one_epoch(inputs, state, epoch, epoch < plan.head_epochs)
        history.append(entry)
        logging.warning("epoch %d %s", epoch + 1, entry)
        torch.save(inputs.model.state_dict(), inputs.run_dir / LAST_NAME)

        if is_better_epoch(entry, best_entry):
            best_entry = entry
            best_logits = logits
            best_labels = labels
            torch.save(inputs.model.state_dict(), inputs.run_dir / BEST_NAME)

    return FitResult(history, best_entry["epoch"], best_logits, best_labels)

def build_items(
        rows: list[dict],
        logits: np.ndarray,
        labels: np.ndarray,
        label_space: LabelSpace
    ) -> StageTwoItems:
    groups = []
    source_ids = []

    for row in rows:
        groups.append(row["group_id"])
        source_ids.append(row["source_id"])

    return StageTwoItems(
        logits=logits,
        labels=labels,
        groups=np.asarray(groups),
        source_ids=np.asarray(source_ids),
        temperature=1.0,
        label_space=label_space
    )

def read_peak_vram_mb(device: torch.device) -> float | None:
    if device.type != DEVICE_CUDA:
        return None

    return torch.cuda.max_memory_allocated(device) / BYTES_PER_MEGABYTE

def describe_v2_report(settings: TrainSettings, result: FitResult, items: StageTwoItems) -> dict:
    section = stage_two_section(items)
    section["label_source"] = VAL_LABEL_SOURCE

    return {
        "data_slice": "web_val",
        "label_source": VAL_LABEL_SOURCE,
        "label_space_mode": settings.mode,
        "class_count": len(items.label_space.classes),
        "image_size": settings.image_size,
        "init_weights": str(settings.init_weights_path),
        "selection_metric": SELECTION_METRIC,
        "best_epoch": result.best_epoch,
        "history": result.history,
        "stage_two": section
    }

def publish_candidate(settings: TrainSettings, run_dir: Path) -> Path:
    candidates_dir = settings.data_root / MODEL_DIR_NAME / CANDIDATES_DIR_NAME
    target_path = candidates_dir / f"{settings.output_name}.pt"

    return publish_file(run_dir / BEST_NAME, target_path)

def prepare_v2(settings: TrainSettings, run_dir: Path) -> V2Setup:
    admission_frame = read_admission_frame(settings.crops_path)
    label_space = build_label_space(settings, admission_frame)
    write_label_space(run_dir / LABEL_SPACE_NAME, label_space)
    train_rows, val_rows = load_training_rows(settings, label_space)

    return V2Setup(
        label_space=label_space,
        train_rows=train_rows,
        val_rows=val_rows,
        train_loader=make_v2_train_loader(settings, train_rows, label_space),
        val_loader=make_v2_eval_loader(settings, val_rows)
    )

def run_training_v2(settings: TrainSettings) -> list[str]:
    check_output_name(settings.output_name)
    set_seed(SEED)
    torch.backends.cudnn.benchmark = True
    device = resolve_device(settings.device_name)
    started = time.time()

    if device.type == DEVICE_CUDA:
        torch.cuda.reset_peak_memory_stats(device)

    run_dir = start_run(V2_RUN_NAME, describe_settings(settings)).run_dir
    setup = prepare_v2(settings, run_dir)
    speed = measure_train_speed(settings, setup.train_loader.dataset)
    model = create_v2_model(settings, len(setup.label_space.classes), device)
    context = build_score_context(setup.label_space)
    inputs = FitInputs(model, setup.train_loader, setup.val_loader, device, context, run_dir)
    result = fit_v2(inputs, plan_phases(settings))
    items = build_items(setup.val_rows, result.best_logits, result.best_labels, setup.label_space)
    report = describe_v2_report(settings, result, items)
    report["train_rows"] = len(setup.train_rows)
    report["val_rows"] = len(setup.val_rows)
    report["loader_crops_per_second"] = speed
    report["wall_seconds"] = time.time() - started
    report["peak_vram_mb"] = read_peak_vram_mb(device)
    report["published_path"] = str(publish_candidate(settings, run_dir))
    (run_dir / METRICS_NAME).write_text(json.dumps(report, indent=JSON_INDENT), encoding="utf-8")

    return [
        f"best epoch {result.best_epoch} admitted macro f1 "
        f"{result.history[result.best_epoch - 1][SELECTION_METRIC]:.4f}",
        f"report {run_dir / METRICS_NAME}",
        f"candidate {report['published_path']}"
    ]

def main(argv: list[str] | None = None) -> list[str]:
    arguments = build_parser().parse_args(argv)

    if arguments.crops is None:
        return run_training(arguments.data_root, arguments.variant, arguments.publish)

    return run_training_v2(settings_from_arguments(arguments))
