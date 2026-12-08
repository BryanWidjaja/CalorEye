from collections.abc import Iterable, Iterator
from itertools import batched
from pathlib import Path

import torch
from ultralytics import YOLO

from caloreye import preprocess
from caloreye.stage1.decode import DecodeSettings, Detection, LetterboxParams, decode_stage_one

DEFAULT_DEVICE = "cuda"
DEFAULT_BATCH_SIZE = 16
LOW_SCORE_THRESHOLD = 0.05
HEAD_OUTPUT_INDEX = 0

class StageOneRunner:
    def __init__(self, network: torch.nn.Module, device: str = DEFAULT_DEVICE) -> None:
        network.eval()
        network.model[-1].end2end = False
        self.device = device
        self.network = network.to(device)

    def run(self, input_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            outputs = self.network(input_batch.to(self.device))

        raw_detections, raw_prototypes = outputs[HEAD_OUTPUT_INDEX]

        return raw_detections.float().cpu(), raw_prototypes.float().cpu()

class PteStageOneRunner:
    def __init__(self, program_path: Path) -> None:
        from caloreye.export.parity import load_runtime_method

        self.method = load_runtime_method(program_path)

    def run(self, input_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        detections = []
        prototypes = []

        for image_index in range(input_batch.shape[0]):
            single_input = input_batch[image_index:image_index + 1].contiguous()
            outputs = self.method.execute([single_input])
            detections.append(outputs[0])
            prototypes.append(outputs[1])

        return torch.cat(detections), torch.cat(prototypes)

def load_stage_one_runner(weights_path: Path, device: str = DEFAULT_DEVICE) -> StageOneRunner:
    model = YOLO(str(weights_path))

    return StageOneRunner(model.model, device)

def low_threshold_settings(score_threshold: float = LOW_SCORE_THRESHOLD) -> DecodeSettings:
    return DecodeSettings(score_threshold=score_threshold)

def prepare_image(image_path: Path) -> tuple[torch.Tensor, LetterboxParams]:
    image_rgb = preprocess.load_image_rgb(image_path)

    return preprocess.prepare_stage_one_input(image_rgb)

def decode_batch(
        raw_detections: torch.Tensor,
        raw_prototypes: torch.Tensor,
        params_by_image: list[LetterboxParams],
        settings: DecodeSettings
    ) -> list[list[Detection]]:
    decoded = []

    for image_index, params in enumerate(params_by_image):
        detections = decode_stage_one(
            raw_detections[image_index:image_index + 1],
            raw_prototypes[image_index:image_index + 1],
            params,
            settings
        )
        decoded.append(detections)

    return decoded

def predict_image(
        runner: StageOneRunner | PteStageOneRunner,
        image_path: Path,
        settings: DecodeSettings
    ) -> list[Detection]:
    input_tensor, params = prepare_image(image_path)
    raw_detections, raw_prototypes = runner.run(input_tensor)

    return decode_stage_one(raw_detections, raw_prototypes, params, settings)

def predict_images(
        runner: StageOneRunner | PteStageOneRunner,
        image_paths: Iterable[Path],
        settings: DecodeSettings,
        batch_size: int = DEFAULT_BATCH_SIZE
    ) -> Iterator[tuple[Path, list[Detection]]]:
    if batch_size < 1:
        raise ValueError(f"Expected batch_size of at least 1, found {batch_size}")

    for batch_paths in batched(image_paths, batch_size):
        tensors = []
        params_by_image = []

        for image_path in batch_paths:
            input_tensor, params = prepare_image(image_path)
            tensors.append(input_tensor)
            params_by_image.append(params)

        raw_detections, raw_prototypes = runner.run(torch.cat(tensors))
        decoded = decode_batch(raw_detections, raw_prototypes, params_by_image, settings)

        yield from zip(batch_paths, decoded, strict=True)
