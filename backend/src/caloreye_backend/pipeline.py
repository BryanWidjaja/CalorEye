import io
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from caloreye.data.sam3_label import (
    MAX_LONG_SIDE,
    ROLE_FOOD,
    build_predictor,
    filter_masks,
    mask_bounds,
    mask_to_polygons,
    predict_masks,
)
from caloreye.evalx.pipeline import crop_region
from caloreye.paths import get_data_root_dir
from caloreye.preprocess import load_image_rgb
from PIL import Image, ImageOps

from caloreye_backend.nutrition import (
    NutritionEntry,
    compute_item_nutrition,
    estimate_portion_grams,
    load_nutrition_v1,
)
from caloreye_backend.schema import (
    STATUS_UNKNOWN_ITEM,
    DemoItem,
    DemoResult,
    LabelScore,
    build_total,
)

SIGLIP_MODEL_NAME = "google/siglip2-base-patch16-384"
HF_CACHE_DIR_NAME = "hf_cache"
HF_HUB_DIR_NAME = "hub"
SIGLIP_IMAGE_SIZE = 384
SIGLIP_MEAN = 0.5
SIGLIP_STD = 0.5
PIXEL_SCALE = 255.0
SIGLIP_MAX_LENGTH = 64
DEFAULT_UNKNOWN_THRESHOLD = 0.0
TOP_K_COUNT = 3
COORD_ROUND_DIGITS = 1
SCORE_ROUND_DIGITS = 4
TIMING_ROUND_DIGITS = 1
SEGMENTER_VERSION = "sam3"
CLASSIFIER_VERSION = "siglip2-base-patch16-384"
UNKNOWN_LABEL = "unknown"
NEGATIVE_PROMPTS = (
    "an empty plate",
    "a bowl",
    "a table",
    "a drink",
    "packaged food"
)

@dataclass(frozen=True)
class DishVocabulary:
    class_ids: list[str]
    names_id: list[str]
    names_en: list[str]
    entries: dict[str, NutritionEntry]

@dataclass(frozen=True)
class ScoringConfig:
    logit_scale: float = 1.0
    logit_bias: float = 0.0
    unknown_threshold: float = DEFAULT_UNKNOWN_THRESHOLD

@dataclass(frozen=True)
class ClassificationMatch:
    class_id: str
    label: str
    label_en: str
    score: float
    top3: list[LabelScore]
    is_unknown: bool
    best_dish_sim: float
    best_neg_sim: float

def build_dish_vocabulary(entries: dict[str, NutritionEntry]) -> DishVocabulary:
    class_ids = sorted(entries)
    names_id = []
    names_en = []

    for class_id in class_ids:
        entry = entries[class_id]
        names_id.append(entry.name_id)
        names_en.append(entry.name_en or entry.name_id)

    return DishVocabulary(
        class_ids=class_ids,
        names_id=names_id,
        names_en=names_en,
        entries=entries
    )

def build_dish_templates(name_id: str, name_en: str) -> list[str]:
    clean_id = name_id.strip().lower()
    clean_en = name_en.strip().lower()

    if not clean_en:
        clean_en = clean_id

    return [
        f"a photo of {clean_en}",
        f"a plate of {clean_en}",
        f"foto {clean_id}, makanan",
        f"{clean_id}, indonesian food"
    ]

def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, 1e-12)

    return (vectors / safe_norms).astype(np.float32)

def softmax_scores(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)

    return exponentials / np.sum(exponentials, axis=1, keepdims=True)

def load_rgb_from_source(image_source: Path | str | bytes) -> np.ndarray:
    if isinstance(image_source, bytes):
        with Image.open(io.BytesIO(image_source)) as source:
            upright = ImageOps.exif_transpose(source)

            return np.asarray(upright.convert("RGB"))

    return load_image_rgb(Path(image_source))

def resize_for_sam3(image_rgb: np.ndarray) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    scale = MAX_LONG_SIDE / max(height, width)

    if scale < 1.0:
        resized_size = (round(width * scale), round(height * scale))
        resized = cv2.resize(image_rgb, resized_size, interpolation=cv2.INTER_AREA)

        return cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)

    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

def extract_mask_polygon(
        mask: np.ndarray,
        scale_x: float,
        scale_y: float
    ) -> list[list[float]]:
    raw_polygons = mask_to_polygons(mask)

    if not raw_polygons:
        return []

    largest = max(raw_polygons, key=len)
    points = []

    for offset in range(0, len(largest), 2):
        coord_x = round(largest[offset] * scale_x, COORD_ROUND_DIGITS)
        coord_y = round(largest[offset + 1] * scale_y, COORD_ROUND_DIGITS)
        points.append([coord_x, coord_y])

    return points

def extract_box_xyxy(
        mask: np.ndarray,
        scale_x: float,
        scale_y: float
    ) -> list[float]:
    left, top, box_width, box_height = mask_bounds(mask)

    return [
        round(left * scale_x, COORD_ROUND_DIGITS),
        round(top * scale_y, COORD_ROUND_DIGITS),
        round((left + box_width) * scale_x, COORD_ROUND_DIGITS),
        round((top + box_height) * scale_y, COORD_ROUND_DIGITS)
    ]

class SiglipZeroShotClassifier:
    def __init__(
            self,
            vocabulary: DishVocabulary,
            text_encoder,
            image_encoder,
            config: ScoringConfig | None = None
    ) -> None:
        settings = config or ScoringConfig()
        self.vocabulary = vocabulary
        self.image_encoder = image_encoder
        self.logit_scale = float(settings.logit_scale)
        self.logit_bias = float(settings.logit_bias)
        self.unknown_threshold = float(settings.unknown_threshold)
        self.dish_embeddings = self.build_dish_embeddings(text_encoder)
        self.negative_embeddings = normalize_rows(text_encoder(list(NEGATIVE_PROMPTS)))

    def build_dish_embeddings(self, text_encoder) -> np.ndarray:
        all_templates = []
        template_counts = []

        for name_id, name_en in zip(
            self.vocabulary.names_id,
            self.vocabulary.names_en,
            strict=True
        ):
            templates = build_dish_templates(name_id, name_en)
            template_counts.append(len(templates))
            all_templates.extend(templates)

        encoded = normalize_rows(text_encoder(all_templates))
        prototypes = []
        cursor = 0

        for count in template_counts:
            averaged = encoded[cursor:cursor + count].mean(axis=0, keepdims=True)
            prototypes.append(averaged)
            cursor += count

        return normalize_rows(np.concatenate(prototypes, axis=0))

    def classify_crops(self, crops: list[np.ndarray]) -> list[ClassificationMatch]:
        if not crops:
            return []

        image_embeddings = normalize_rows(self.image_encoder(crops))
        dish_sims = image_embeddings @ self.dish_embeddings.T
        neg_sims = image_embeddings @ self.negative_embeddings.T
        logits = dish_sims * self.logit_scale + self.logit_bias
        probs = softmax_scores(logits)
        matches = []

        for row_index in range(len(crops)):
            matches.append(
                self.build_match(
                    dish_sims[row_index],
                    neg_sims[row_index],
                    probs[row_index]
                )
            )

        return matches

    def build_match(
            self,
            dish_sim_row: np.ndarray,
            neg_sim_row: np.ndarray,
            prob_row: np.ndarray
    ) -> ClassificationMatch:
        best_dish_idx = int(np.argmax(dish_sim_row))
        best_dish_sim = float(dish_sim_row[best_dish_idx])
        best_neg_sim = float(np.max(neg_sim_row)) if len(neg_sim_row) else -1.0
        is_unknown = best_neg_sim >= best_dish_sim or best_dish_sim < self.unknown_threshold
        ranked_indices = np.argsort(-prob_row)[:TOP_K_COUNT]
        top3 = []

        for dish_idx in ranked_indices:
            idx_int = int(dish_idx)
            top3.append(
                LabelScore(
                    class_id=self.vocabulary.class_ids[idx_int],
                    label=self.vocabulary.names_id[idx_int],
                    score=round(float(prob_row[idx_int]), SCORE_ROUND_DIGITS)
                )
            )

        if is_unknown:
            return ClassificationMatch(
                class_id=UNKNOWN_LABEL,
                label=UNKNOWN_LABEL,
                label_en=UNKNOWN_LABEL,
                score=round(float(prob_row[best_dish_idx]), SCORE_ROUND_DIGITS),
                top3=top3,
                is_unknown=True,
                best_dish_sim=best_dish_sim,
                best_neg_sim=best_neg_sim
            )

        return ClassificationMatch(
            class_id=self.vocabulary.class_ids[best_dish_idx],
            label=self.vocabulary.names_id[best_dish_idx],
            label_en=self.vocabulary.names_en[best_dish_idx],
            score=round(float(prob_row[best_dish_idx]), SCORE_ROUND_DIGITS),
            top3=top3,
            is_unknown=False,
            best_dish_sim=best_dish_sim,
            best_neg_sim=best_neg_sim
        )

def load_siglip_classifier(
        data_root: Path,
        vocabulary: DishVocabulary,
        device: str = "cuda",
        unknown_threshold: float = DEFAULT_UNKNOWN_THRESHOLD
) -> SiglipZeroShotClassifier:
    import torch
    from transformers import AutoModel, AutoTokenizer

    cache_dir = data_root / HF_CACHE_DIR_NAME / HF_HUB_DIR_NAME
    model = AutoModel.from_pretrained(
        SIGLIP_MODEL_NAME,
        cache_dir=cache_dir,
        local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        SIGLIP_MODEL_NAME,
        cache_dir=cache_dir,
        local_files_only=True
    )
    use_half = device.startswith("cuda")
    model = model.to(device)

    if use_half:
        model = model.half()

    model.eval()
    logit_scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 1.0
    logit_bias = float(model.logit_bias.item()) if hasattr(model, "logit_bias") else 0.0

    def encode_text(texts: list[str]) -> np.ndarray:
        tokens = tokenizer(
            texts,
            padding="max_length",
            max_length=SIGLIP_MAX_LENGTH,
            truncation=True,
            return_tensors="pt"
        )
        input_ids = tokens["input_ids"].to(device)

        with torch.inference_mode():
            features = model.get_text_features(input_ids=input_ids)

            if hasattr(features, "pooler_output"):
                features = features.pooler_output

        return features.float().cpu().numpy()

    def encode_images(crops: list[np.ndarray]) -> np.ndarray:
        resized = []

        for crop in crops:
            pil_crop = Image.fromarray(crop).resize(
                (SIGLIP_IMAGE_SIZE, SIGLIP_IMAGE_SIZE),
                Image.BILINEAR
            )
            resized.append(np.asarray(pil_crop, dtype=np.uint8))

        batch = np.stack(resized)
        tensor = torch.from_numpy(batch).to(device)

        if use_half:
            tensor = tensor.half()
        else:
            tensor = tensor.float()

        scaled = (tensor / PIXEL_SCALE - SIGLIP_MEAN) / SIGLIP_STD
        channels_first = scaled.permute(0, 3, 1, 2).contiguous()

        with torch.inference_mode():
            features = model.get_image_features(pixel_values=channels_first)

            if hasattr(features, "pooler_output"):
                features = features.pooler_output

        return features.float().cpu().numpy()

    return SiglipZeroShotClassifier(
        vocabulary=vocabulary,
        text_encoder=encode_text,
        image_encoder=encode_images,
        config=ScoringConfig(
            logit_scale=logit_scale,
            logit_bias=logit_bias,
            unknown_threshold=unknown_threshold
        )
    )

class DemoPipeline:
    def __init__(
            self,
            predictor,
            classifier: SiglipZeroShotClassifier,
            vocabulary: DishVocabulary
    ) -> None:
        self.predictor = predictor
        self.classifier = classifier
        self.vocabulary = vocabulary

    def analyze(
            self,
            image_source: Path | str | bytes,
            *,
            include_mask: bool = True
    ) -> DemoResult:
        started_total = time.perf_counter()
        image_rgb = load_rgb_from_source(image_source)
        original_height, original_width = image_rgb.shape[:2]
        pixels = resize_for_sam3(image_rgb)
        proc_height, proc_width = pixels.shape[:2]
        scale_x = original_width / proc_width
        scale_y = original_height / proc_height

        started_sam = time.perf_counter()
        masks, confs, class_ids = predict_masks(self.predictor, pixels)
        kept, _ = filter_masks(masks, confs, class_ids)
        sam_ms = (time.perf_counter() - started_sam) * 1000.0

        food_kept = [item for item in kept if item.role == ROLE_FOOD]
        boxes = []
        polygons = []
        crops = []
        area_fractions = []

        for item in food_kept:
            mask = masks[item.index]
            box = extract_box_xyxy(mask, scale_x, scale_y)
            boxes.append(box)
            area_fractions.append(item.area_fraction)
            crops.append(crop_region(image_rgb, tuple(box)))

            if include_mask:
                polygons.append(extract_mask_polygon(mask, scale_x, scale_y))
            else:
                polygons.append([])

        started_cls = time.perf_counter()
        matches = self.classifier.classify_crops(crops)
        cls_ms = (time.perf_counter() - started_cls) * 1000.0

        items = []

        for item_id, match in enumerate(matches):
            items.append(
                self.build_demo_item(
                    item_id=item_id,
                    box=boxes[item_id],
                    polygon=polygons[item_id],
                    area_fraction=area_fractions[item_id],
                    match=match
                )
            )

        total_ms = (time.perf_counter() - started_total) * 1000.0

        return DemoResult(
            image_width=original_width,
            image_height=original_height,
            items=items,
            total=build_total(items),
            model_versions={
                "segmenter": SEGMENTER_VERSION,
                "classifier": CLASSIFIER_VERSION
            },
            timing_ms={
                "sam3": round(sam_ms, TIMING_ROUND_DIGITS),
                "siglip2": round(cls_ms, TIMING_ROUND_DIGITS),
                "total": round(total_ms, TIMING_ROUND_DIGITS)
            }
        )

    def build_demo_item(
            self,
            *,
            item_id: int,
            box: list[float],
            polygon: list[list[float]],
            area_fraction: float,
            match: ClassificationMatch
    ) -> DemoItem:
        if match.is_unknown:
            return DemoItem(
                item_id=item_id,
                box=box,
                mask_polygon=polygon,
                class_id=UNKNOWN_LABEL,
                label=UNKNOWN_LABEL,
                label_en=UNKNOWN_LABEL,
                score=match.score,
                top3=match.top3,
                kcal=None,
                grams=None,
                protein_g=None,
                carbs_g=None,
                fat_g=None,
                nutrition_status=STATUS_UNKNOWN_ITEM,
                is_unknown=True
            )

        entry = self.vocabulary.entries.get(match.class_id)
        grams = estimate_portion_grams(entry, area_fraction)
        nutrition = compute_item_nutrition(entry, grams)

        return DemoItem(
            item_id=item_id,
            box=box,
            mask_polygon=polygon,
            class_id=match.class_id,
            label=match.label,
            label_en=match.label_en,
            score=match.score,
            top3=match.top3,
            kcal=nutrition["kcal"],
            grams=nutrition["grams"],
            protein_g=nutrition["protein_g"],
            carbs_g=nutrition["carbs_g"],
            fat_g=nutrition["fat_g"],
            nutrition_status=str(nutrition["nutrition_status"]),
            is_unknown=False
        )

def build_default_pipeline(
        data_root: Path | None = None,
        device: str = "cuda",
        unknown_threshold: float = DEFAULT_UNKNOWN_THRESHOLD
) -> DemoPipeline:
    resolved_root = data_root or get_data_root_dir()
    entries = load_nutrition_v1()
    vocabulary = build_dish_vocabulary(entries)
    predictor = build_predictor()
    classifier = load_siglip_classifier(
        resolved_root,
        vocabulary,
        device=device,
        unknown_threshold=unknown_threshold
    )

    return DemoPipeline(predictor, classifier, vocabulary)
