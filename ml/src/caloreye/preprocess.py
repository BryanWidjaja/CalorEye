from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

INPUT_SIZE = 640
LETTERBOX_FILL = 114
PIXEL_SCALE = 255
ROUNDING_BIAS = 0.1
CHANNEL_COUNT = 3
STAGE_TWO_SIZE = 224
STAGE_TWO_PADDING = 128
STAGE_TWO_MEAN = 0.5
STAGE_TWO_STD = 0.5
CROP_MARGIN_FRACTION = 0.2
CROP_MARGIN_PERCENT = 20

@dataclass(frozen=True)
class LetterboxParams:
    original_width_px: int
    original_height_px: int
    input_width_px: int
    input_height_px: int
    resized_width_px: int
    resized_height_px: int
    pad_left_px: int
    pad_top_px: int
    scale: float

def load_image_rgb(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as source:
        image_rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))

    return image_rgb

def calculate_letterbox(original_width_px: int, original_height_px: int) -> LetterboxParams:
    scale = min(INPUT_SIZE / original_width_px, INPUT_SIZE / original_height_px)
    resized_width_px = round(original_width_px * scale)
    resized_height_px = round(original_height_px * scale)
    horizontal_padding = (INPUT_SIZE - resized_width_px) / 2
    vertical_padding = (INPUT_SIZE - resized_height_px) / 2

    return LetterboxParams(
        original_width_px=original_width_px,
        original_height_px=original_height_px,
        input_width_px=INPUT_SIZE,
        input_height_px=INPUT_SIZE,
        resized_width_px=resized_width_px,
        resized_height_px=resized_height_px,
        pad_left_px=round(horizontal_padding - ROUNDING_BIAS),
        pad_top_px=round(vertical_padding - ROUNDING_BIAS),
        scale=scale
    )

def prepare_stage_one_input(image_rgb: np.ndarray) -> tuple[torch.Tensor, LetterboxParams]:
    original_height_px, original_width_px = image_rgb.shape[:2]
    params = calculate_letterbox(original_width_px, original_height_px)
    resized = cv2.resize(
        image_rgb,
        (params.resized_width_px, params.resized_height_px),
        interpolation=cv2.INTER_LINEAR
    )
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, CHANNEL_COUNT), LETTERBOX_FILL, dtype=np.uint8)
    bottom_px = params.pad_top_px + params.resized_height_px
    right_px = params.pad_left_px + params.resized_width_px
    canvas[params.pad_top_px:bottom_px, params.pad_left_px:right_px] = resized

    channels_first = np.ascontiguousarray(canvas.transpose(2, 0, 1))
    input_tensor = torch.from_numpy(channels_first).float().div(PIXEL_SCALE).unsqueeze(0)

    return input_tensor.contiguous(), params

def crop_box_with_margin(box: tuple, image_width: int, image_height: int) -> tuple:
    left, top, right, bottom = box
    horizontal_margin = (right - left) * CROP_MARGIN_FRACTION
    vertical_margin = (bottom - top) * CROP_MARGIN_FRACTION

    return (
        max(0, int(np.floor(left - horizontal_margin))),
        max(0, int(np.floor(top - vertical_margin))),
        min(image_width, int(np.ceil(right + horizontal_margin))),
        min(image_height, int(np.ceil(bottom + vertical_margin)))
    )

def prepare_stage_two_input(image_rgb: np.ndarray, size: int = STAGE_TWO_SIZE) -> torch.Tensor:
    original_height, original_width = image_rgb.shape[:2]
    square_size = max(original_height, original_width)
    top_padding = (square_size - original_height) // 2
    left_padding = (square_size - original_width) // 2
    square_shape = (square_size, square_size, CHANNEL_COUNT)
    square_image = np.full(square_shape, STAGE_TWO_PADDING, dtype=np.uint8)
    square_image[
        top_padding:top_padding + original_height,
        left_padding:left_padding + original_width
    ] = image_rgb
    resized_image = cv2.resize(
        square_image,
        (size, size),
        interpolation=cv2.INTER_LINEAR
    )
    channels_first = np.ascontiguousarray(resized_image.transpose(2, 0, 1))
    input_tensor = torch.from_numpy(channels_first).float().div(PIXEL_SCALE)
    input_tensor = (input_tensor - STAGE_TWO_MEAN) / STAGE_TWO_STD

    return input_tensor.unsqueeze(0).contiguous()

def describe_pixels() -> dict:
    return {
        "exif_orientation": "apply once before geometry, orientations 1-8",
        "color": "RGB uint8",
        "alpha": "convert to RGB",
        "grayscale": "convert to RGB",
        "metadata": "discard after decoding"
    }

def describe_stage_one_input() -> dict:
    return {
        "input_shape": [1, CHANNEL_COUNT, INPUT_SIZE, INPUT_SIZE],
        "input_layout": "NCHW",
        "input_dtype": "float32 contiguous",
        "channel_order": "RGB",
        "scale": f"uint8 / {PIXEL_SCALE}",
        "letterbox": {
            "resize": "OpenCV INTER_LINEAR",
            "fill_rgb": [LETTERBOX_FILL] * CHANNEL_COUNT,
            "scale": f"min({INPUT_SIZE} / width, {INPUT_SIZE} / height)",
            "resized_size": "round(original_size * scale)",
            "left_top_pad": f"round(({INPUT_SIZE} - resized_size) / 2 - {ROUNDING_BIAS})",
            "inverse": "subtract pad, divide by scale, clip to original bounds"
        }
    }

def describe_stage_two_input(size: int) -> dict:
    return {
        "input_shape": [1, CHANNEL_COUNT, size, size],
        "input_dtype": "float32 contiguous",
        "crop_rule": (
            f"provisional: original-image box plus {CROP_MARGIN_PERCENT}% margin, "
            "clipped to image bounds"
        ),
        "padding": f"center pad to square with RGB {STAGE_TWO_PADDING}",
        "resize": f"OpenCV INTER_LINEAR to {size} x {size}",
        "mean": [STAGE_TWO_MEAN] * CHANNEL_COUNT,
        "std": [STAGE_TWO_STD] * CHANNEL_COUNT
    }

def describe(stage_two_size: int = STAGE_TWO_SIZE) -> dict:
    return {
        "pixels": describe_pixels(),
        "stage_one": describe_stage_one_input(),
        "stage_two": describe_stage_two_input(stage_two_size)
    }
