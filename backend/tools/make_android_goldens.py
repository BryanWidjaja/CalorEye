import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import torch
from caloreye.contracts import FROZEN_NONFOOD_TEST, FROZEN_REGISTRY_PATH, ORIGIN_GT_BOX
from caloreye.data.frozen import frozen_path, read_text_lines
from caloreye.evalx.pipeline import crop_region
from caloreye.evalx.slices import resolve_image_path
from caloreye.export.parity import load_runtime_method, require_contiguous
from caloreye.paths import get_data_root_dir
from caloreye.policy import apply_temperature, decide, label_space_from_json, policy_from_json
from caloreye.preprocess import (
    crop_box_with_margin,
    load_image_rgb,
    prepare_stage_one_input,
    prepare_stage_two_input,
)
from caloreye.stage1.decode import DecodeSettings, decode_stage_one
from PIL import Image

from caloreye_backend.nutrition import compute_item_nutrition, load_nutrition_v1
from caloreye_backend.schema import STATUS_MISSING, DemoItem, DemoResult, LabelScore, build_total

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDENS_DIR = REPO_ROOT / "android" / "app" / "src" / "test" / "resources" / "goldens"
BUNDLE_DIR_NAME = "baseline-v3-wide"
POLICY_GOLDENS_SRC = REPO_ROOT / "ml" / "contracts" / "goldens" / "policy_v1.json"
MULTI_COUNT = 3
SINGLE_COUNT = 2
SAMPLE_VALUES_COUNT = 64
TOP_K_COUNT = 3
SCORE_THRESHOLD = 0.05
MAX_ITEMS = 12
JSON_INDENT = 2
ROUND_DIGITS = 4

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def sample_tensor_values(tensor: torch.Tensor) -> tuple[list[int], list[float]]:
    flat = tensor.detach().cpu().contiguous().reshape(-1).numpy().astype(np.float32)
    step = max(1, len(flat) // SAMPLE_VALUES_COUNT)
    indices = list(range(0, len(flat), step))[:SAMPLE_VALUES_COUNT]
    values = [float(flat[index]) for index in indices]

    return indices, values

def select_golden_images(data_root: Path) -> list[tuple[str, Path]]:
    crops = pl.read_parquet(
        frozen_path(data_root, "s2_test_web", FROZEN_REGISTRY_PATH),
        columns=["image_id", "path", "origin"]
    ).filter(pl.col("origin") == ORIGIN_GT_BOX)
    counts = crops.group_by("image_id").agg(
        pl.len().alias("box_count"),
        pl.first("path").alias("path")
    ).sort("image_id")

    multi = counts.filter(pl.col("box_count") >= 3).head(MULTI_COUNT)
    single = counts.filter(pl.col("box_count") == 1).head(SINGLE_COUNT)
    selected = []

    for row in multi.iter_rows(named=True):
        selected.append(("multi", resolve_image_path(data_root, row["path"])))

    for row in single.iter_rows(named=True):
        selected.append(("single", resolve_image_path(data_root, row["path"])))

    nonfood_lines = read_text_lines(
        frozen_path(data_root, FROZEN_NONFOOD_TEST, FROZEN_REGISTRY_PATH)
    )
    selected.append(("nonfood", resolve_image_path(data_root, nonfood_lines[0])))

    return selected

def write_float32_bin(tensor: torch.Tensor, output_path: Path) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw = tensor.detach().cpu().contiguous().numpy().astype("<f4").tobytes()
    output_path.write_bytes(raw)

    return sha256_bytes(raw)

def build_demo_result_for_image(
        image_rgb: np.ndarray,
        kept_detections: list,
        stage_two_logits: np.ndarray,
        label_space,
        policy,
        nutrition_table: dict
    ) -> tuple[DemoResult, list[dict]]:
    height, width = image_rgb.shape[:2]
    items = []
    policy_records = []

    for item_id, detection in enumerate(kept_detections):
        logits_row = stage_two_logits[item_id]
        probs = apply_temperature(logits_row, policy.temperature)
        decision = decide(float(detection.score), probs, label_space, policy)
        ranked = np.argsort(-probs)[:TOP_K_COUNT]
        top3 = []

        for class_idx in ranked:
            label_class = label_space.classes[int(class_idx)]
            top3.append(
                LabelScore(
                    class_id=label_class.class_id,
                    label=label_class.name_id,
                    score=round(float(probs[int(class_idx)]), ROUND_DIGITS)
                )
            )

        top_class = label_space.classes[int(ranked[0])]
        entry = nutrition_table.get(top_class.class_id)
        grams = entry.default_portion_g if entry is not None else None
        nutrition = compute_item_nutrition(entry, grams)
        label_en = entry.name_en if entry is not None else top_class.name_id
        is_not_food = int(ranked[0]) == label_space.not_food_index

        if is_not_food:
            nutrition = {
                "kcal": None,
                "grams": None,
                "protein_g": None,
                "carbs_g": None,
                "fat_g": None,
                "nutrition_status": STATUS_MISSING
            }

        policy_records.append(
            {
                "s1_score": float(detection.score),
                "state": decision.state,
                "class_id": decision.class_id,
                "chips": list(decision.chips),
                "confidence": float(decision.confidence),
                "top1_index": int(ranked[0]),
                "top1_class_id": top_class.class_id,
                "top1_prob": float(probs[int(ranked[0])])
            }
        )
        items.append(
            DemoItem(
                item_id=item_id,
                box=[round(float(coord), 2) for coord in detection.box_xyxy],
                mask_polygon=[],
                class_id=top_class.class_id,
                label=top_class.name_id,
                label_en=label_en,
                score=round(float(probs[int(ranked[0])]), ROUND_DIGITS),
                top3=top3,
                kcal=nutrition["kcal"],
                grams=nutrition["grams"],
                protein_g=nutrition["protein_g"],
                carbs_g=nutrition["carbs_g"],
                fat_g=nutrition["fat_g"],
                nutrition_status=str(nutrition["nutrition_status"]),
                is_unknown=is_not_food
            )
        )

    result = DemoResult(
        image_width=width,
        image_height=height,
        items=items,
        total=build_total(items),
        model_versions={"stage_one": "yolo26n-seg", "stage_two": "efficientnet-b0-wide"},
        timing_ms={}
    )

    return result, policy_records

def generate_goldens() -> None:
    data_root = get_data_root_dir()
    bundle_dir = data_root / "models" / BUNDLE_DIR_NAME
    stage_one_method = load_runtime_method(bundle_dir / "stage_one.pte")
    stage_two_method = load_runtime_method(bundle_dir / "stage_two.pte")
    label_space = label_space_from_json(
        json.loads((bundle_dir / "label_space.json").read_text(encoding="utf-8"))
    )
    policy = policy_from_json(
        json.loads((bundle_dir / "policy.json").read_text(encoding="utf-8"))
    )
    nutrition_table = load_nutrition_v1()
    decode_settings = DecodeSettings(class_count=1, score_threshold=SCORE_THRESHOLD)

    GOLDENS_DIR.mkdir(parents=True, exist_ok=True)
    images_out = GOLDENS_DIR / "images"
    raw_out = GOLDENS_DIR / "raw"
    images_out.mkdir(parents=True, exist_ok=True)
    raw_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(POLICY_GOLDENS_SRC, GOLDENS_DIR / "policy_v1.json")

    selected = select_golden_images(data_root)
    index_entries = []

    for position, (kind, source_path) in enumerate(selected, start=1):
        case_name = f"image_{position:02d}"
        image_rgb = load_image_rgb(source_path)
        png_name = f"{case_name}.png"
        Image.fromarray(image_rgb).save(images_out / png_name, format="PNG")

        s1_tensor, letterbox = prepare_stage_one_input(image_rgb)
        require_contiguous(s1_tensor)
        s1_indices, s1_values = sample_tensor_values(s1_tensor)
        s1_sha = sha256_bytes(s1_tensor.numpy().astype("<f4").tobytes())

        s1_outputs = stage_one_method.execute([s1_tensor])
        raw_det = s1_outputs[0]
        raw_proto = s1_outputs[1]
        det_bin_name = f"{case_name}_det.bin"
        proto_bin_name = f"{case_name}_proto.bin"
        write_float32_bin(raw_det, raw_out / det_bin_name)
        write_float32_bin(raw_proto, raw_out / proto_bin_name)

        detections = decode_stage_one(raw_det, raw_proto, letterbox, decode_settings)
        kept = sorted(detections, key=lambda det: -det.score)[:MAX_ITEMS]

        decoded_records = []
        crop_boxes = []
        s2_samples = []
        s2_logits_list = []

        for det_index, det in enumerate(kept):
            mask_flat = det.mask.reshape(-1)
            mask_step = max(1, len(mask_flat) // SAMPLE_VALUES_COUNT)
            mask_sample_idx = list(range(0, len(mask_flat), mask_step))[:SAMPLE_VALUES_COUNT]
            mask_sample_bits = [int(mask_flat[idx] > 0) for idx in mask_sample_idx]
            decoded_records.append(
                {
                    "box_xyxy": [float(coord) for coord in det.box_xyxy],
                    "score": float(det.score),
                    "class_id": int(det.class_id),
                    "anchor_index": int(det.anchor_index),
                    "mask_area": int(np.count_nonzero(det.mask)),
                    "mask_sample_indices": mask_sample_idx,
                    "mask_sample_bits": mask_sample_bits
                }
            )
            crop_box = crop_box_with_margin(
                det.box_xyxy,
                letterbox.original_width_px,
                letterbox.original_height_px
            )
            crop_boxes.append([int(coord) for coord in crop_box])
            crop_rgb = crop_region(image_rgb, det.box_xyxy)
            s2_tensor = prepare_stage_two_input(crop_rgb).contiguous()
            require_contiguous(s2_tensor)
            s2_idx, s2_val = sample_tensor_values(s2_tensor)
            s2_sha = sha256_bytes(s2_tensor.numpy().astype("<f4").tobytes())
            s2_out = stage_two_method.execute([s2_tensor])[0].numpy().reshape(-1)
            s2_logits_list.append([float(value) for value in s2_out])
            s2_samples.append(
                {
                    "crop_index": det_index,
                    "sha256": s2_sha,
                    "sample_indices": s2_idx,
                    "sample_values": s2_val
                }
            )

        s2_logits_arr = (
            np.array(s2_logits_list, dtype=np.float32)
            if s2_logits_list
            else np.zeros((0, len(label_space.classes)), dtype=np.float32)
        )
        demo_result, policy_records = build_demo_result_for_image(
            image_rgb,
            kept,
            s2_logits_arr,
            label_space,
            policy,
            nutrition_table
        )

        payload = {
            "case": case_name,
            "kind": kind,
            "image_file": f"images/{png_name}",
            "image_width": int(image_rgb.shape[1]),
            "image_height": int(image_rgb.shape[0]),
            "letterbox": {
                "original_width_px": letterbox.original_width_px,
                "original_height_px": letterbox.original_height_px,
                "input_width_px": letterbox.input_width_px,
                "input_height_px": letterbox.input_height_px,
                "resized_width_px": letterbox.resized_width_px,
                "resized_height_px": letterbox.resized_height_px,
                "pad_left_px": letterbox.pad_left_px,
                "pad_top_px": letterbox.pad_top_px,
                "scale": float(letterbox.scale)
            },
            "stage_one_input": {
                "sha256": s1_sha,
                "sample_indices": s1_indices,
                "sample_values": s1_values
            },
            "stage_one_raw": {
                "det_file": f"raw/{det_bin_name}",
                "det_shape": list(raw_det.shape),
                "proto_file": f"raw/{proto_bin_name}",
                "proto_shape": list(raw_proto.shape)
            },
            "decoded_detections": decoded_records,
            "crop_boxes": crop_boxes,
            "stage_two_inputs": s2_samples,
            "stage_two_logits": s2_logits_list,
            "policy_decisions": policy_records,
            "demo_result": demo_result.to_dict()
        }
        (GOLDENS_DIR / f"{case_name}.json").write_text(
            json.dumps(payload, indent=JSON_INDENT) + "\n",
            encoding="utf-8"
        )
        index_entries.append({"case": case_name, "kind": kind, "items": len(kept)})
        print(f"wrote {case_name} ({kind}): {len(kept)} items")

    (GOLDENS_DIR / "index.json").write_text(
        json.dumps({"cases": index_entries}, indent=JSON_INDENT) + "\n",
        encoding="utf-8"
    )

if __name__ == "__main__":
    generate_goldens()
