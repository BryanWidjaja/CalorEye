import copy
import types

import torch
from torch import nn
from ultralytics.nn.modules import C2PSA, Attention, Detect
from ultralytics.nn.modules.block import C2f, Proto, Proto26
from ultralytics.utils.tal import make_anchors

EXACT_TOLERANCE = 0.0
NEAREST_MODE = "nearest"
ANCHOR_GRID_OFFSET = 0.5
PROTO_SCALE_BASE = 2
IDENTITY_ATTRIBUTES = ("f", "i", "type", "np")
SPATIAL_DIMENSIONS = 2
HALF = 0.5
DECODE_METHOD_NAME = "_get_decode_boxes"

def flatten_outputs(outputs) -> list[torch.Tensor]:
    if isinstance(outputs, torch.Tensor):
        return [outputs]

    flat = []

    for item in outputs:
        flat.extend(flatten_outputs(item))

    return flat

def check_same_layout(index: int, expected: torch.Tensor, actual: torch.Tensor) -> None:
    if expected.shape != actual.shape:
        raise ValueError(
            f"expected output {index} shape {tuple(expected.shape)}, found {tuple(actual.shape)}"
        )

    if expected.dtype != actual.dtype:
        raise ValueError(f"expected output {index} dtype {expected.dtype}, found {actual.dtype}")

def calculate_max_difference(expected: torch.Tensor, actual: torch.Tensor) -> float:
    if expected.numel() == 0:
        return 0.0

    difference = (expected.double() - actual.double()).abs()

    return difference.nan_to_num(nan=float("inf")).max().item()

def verify_rewrite(
        original: nn.Module,
        rewritten: nn.Module,
        example_inputs: tuple,
        atol: float = EXACT_TOLERANCE
    ) -> float:
    with torch.no_grad():
        expected = flatten_outputs(original(*example_inputs))
        actual = flatten_outputs(rewritten(*example_inputs))

    if len(expected) != len(actual):
        raise ValueError(f"expected {len(expected)} output tensors, found {len(actual)}")

    max_difference = 0.0

    for index, (first, second) in enumerate(zip(expected, actual, strict=True)):
        check_same_layout(index, first, second)
        max_difference = max(max_difference, calculate_max_difference(first, second))

    if not max_difference <= atol:
        raise ValueError(f"expected max abs difference <= {atol}, found {max_difference}")

    return max_difference

def read_integer_scale(module: nn.Upsample) -> int:
    scale = module.scale_factor

    if isinstance(scale, tuple):
        scale = scale[0]

    is_supported = module.mode == NEAREST_MODE and module.size is None and scale is not None

    if is_supported and float(scale).is_integer() and scale >= 1:
        return int(scale)

    raise ValueError(
        f"expected a nearest upsample with an integer scale factor, found "
        f"mode={module.mode} size={module.size} scale_factor={module.scale_factor}"
    )

def build_nearest_upsampler(channels: int, scale: int) -> nn.ConvTranspose2d:
    upsampler = nn.ConvTranspose2d(
        channels,
        channels,
        scale,
        stride=scale,
        groups=channels,
        bias=False
    )
    nn.init.ones_(upsampler.weight)
    upsampler.requires_grad_(False)

    return upsampler

def make_channel_recorder(name: str, channels: dict):
    def record(module, arguments):
        channels[name] = arguments[0].shape[1]

    return record

def record_upsample_channels(model: nn.Module, example_inputs: tuple) -> dict:
    channels = {}
    handles = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Upsample):
            handles.append(module.register_forward_pre_hook(make_channel_recorder(name, channels)))

    try:
        with torch.no_grad():
            model(*example_inputs)
    finally:
        for handle in handles:
            handle.remove()

    return channels

def forward_proto_nearest(self, feats):
    feat = feats[0]

    for index, refine in enumerate(self.feat_refine):
        up_feat = self.nearest_upsamplers[index](refine(feats[index + 1]))
        feat = feat + up_feat

    return Proto.forward(self, self.feat_fuse(feat))

def replace_proto_upsamples(model: nn.Module) -> None:
    for module in model.modules():
        if not isinstance(module, Proto26):
            continue

        upsamplers = []

        for index, refine in enumerate(module.feat_refine):
            scale = PROTO_SCALE_BASE ** (index + 1)
            upsamplers.append(build_nearest_upsampler(refine.conv.out_channels, scale))

        module.nearest_upsamplers = nn.ModuleList(upsamplers)
        module.forward = types.MethodType(forward_proto_nearest, module)

def replace_nearest_upsamples(model: nn.Module, example_inputs: tuple) -> nn.Module:
    rewritten = copy.deepcopy(model)
    channels = record_upsample_channels(rewritten, example_inputs)
    targets = {}

    for name, module in rewritten.named_modules():
        if isinstance(module, nn.Upsample):
            targets[name] = module

    for name, module in targets.items():
        replacement = build_nearest_upsampler(channels[name], read_integer_scale(module))

        for attribute in IDENTITY_ATTRIBUTES:
            if hasattr(module, attribute):
                setattr(replacement, attribute, getattr(module, attribute))

        rewritten.set_submodule(name, replacement)

    replace_proto_upsamples(rewritten)

    return rewritten

def forward_c2f_slices(self, image):
    projected = self.cv1(image)
    outputs = [projected[:, : self.c], projected[:, self.c : 2 * self.c]]
    outputs.extend(block(outputs[-1]) for block in self.m)

    return self.cv2(torch.cat(outputs, 1))

def forward_psa_slices(self, image):
    projected = self.cv1(image)
    first = projected[:, : self.c]
    second = self.m(projected[:, self.c : 2 * self.c])

    return self.cv2(torch.cat((first, second), 1))

def replace_splits_with_slices(model: nn.Module, example_inputs: tuple) -> nn.Module:
    rewritten = copy.deepcopy(model)

    for module in rewritten.modules():
        if isinstance(module, C2f) and type(module).forward_split is C2f.forward_split:
            module.forward = types.MethodType(forward_c2f_slices, module)

        if isinstance(module, C2PSA):
            module.forward = types.MethodType(forward_psa_slices, module)

    return rewritten

def forward_attention_bmm(self, image):
    batch, channels, height, width = image.shape
    tokens = height * width
    packed = self.qkv(image).view(batch, self.num_heads, self.key_dim * 2 + self.head_dim, tokens)
    queries = packed[:, :, : self.key_dim]
    keys = packed[:, :, self.key_dim : 2 * self.key_dim]
    values = packed[:, :, 2 * self.key_dim :]
    groups = batch * self.num_heads
    queries_flat = (queries * self.scale).reshape(groups, self.key_dim, tokens)
    keys_flat = keys.reshape(groups, self.key_dim, tokens)
    values_flat = values.reshape(groups, self.head_dim, tokens)
    scores = torch.bmm(queries_flat.transpose(1, 2), keys_flat)
    weights = scores.softmax(dim=-1)
    mixed = torch.bmm(values_flat, weights.transpose(1, 2))
    local = self.pe(values.reshape(batch, channels, height, width))

    return self.proj(mixed.view(batch, channels, height, width) + local)

def rewrite_attention(model: nn.Module, example_inputs: tuple) -> nn.Module:
    rewritten = copy.deepcopy(model)

    for module in rewritten.modules():
        if type(module) is Attention:
            module.forward = types.MethodType(forward_attention_bmm, module)

    return rewritten

def make_anchor_recorder(name: str, anchors: dict):
    def record(module, arguments):
        points, strides = make_anchors(arguments[0], module.stride, ANCHOR_GRID_OFFSET)
        anchors[name] = (
            points.transpose(0, 1).unsqueeze(0).clone(),
            strides.transpose(0, 1).unsqueeze(0).clone()
        )

    return record

def record_head_anchors(model: nn.Module, example_inputs: tuple) -> dict:
    anchors = {}
    handles = []

    for name, module in model.named_modules():
        if isinstance(module, Detect):
            handles.append(module.register_forward_pre_hook(make_anchor_recorder(name, anchors)))

    try:
        with torch.no_grad():
            model(*example_inputs)
    finally:
        for handle in handles:
            handle.remove()

    return anchors

def decode_boxes_with_constants(self, preds):
    distances = self.dfl(preds["boxes"])
    left_top = distances[:, :SPATIAL_DIMENSIONS]
    right_bottom = distances[:, SPATIAL_DIMENSIONS : 2 * SPATIAL_DIMENSIONS]
    corner_min = self.anchor_points - left_top
    corner_max = self.anchor_points + right_bottom

    if self.end2end or self.xyxy:
        boxes = torch.cat((corner_min, corner_max), 1)
    else:
        center = (corner_min + corner_max) * HALF
        size = corner_max - corner_min
        boxes = torch.cat([center, size], 1)

    return boxes * self.stride_values

def rewrite_detection_decode(model: nn.Module, example_inputs: tuple) -> nn.Module:
    rewritten = copy.deepcopy(model)
    anchors = record_head_anchors(rewritten, example_inputs)

    for name, module in rewritten.named_modules():
        if not isinstance(module, Detect):
            continue

        points, strides = anchors[name]
        module.register_buffer("anchor_points", points)
        module.register_buffer("stride_values", strides)
        decoder = types.MethodType(decode_boxes_with_constants, module)
        setattr(module, DECODE_METHOD_NAME, decoder)

    return rewritten

REWRITES = (
    (replace_nearest_upsamples, EXACT_TOLERANCE),
    (replace_splits_with_slices, EXACT_TOLERANCE),
    (rewrite_attention, EXACT_TOLERANCE),
    (rewrite_detection_decode, EXACT_TOLERANCE)
)

def make_delegable(model: nn.Module, example_inputs: tuple) -> nn.Module:
    current = model

    for rewrite, tolerance in REWRITES:
        rewritten = rewrite(current, example_inputs)
        verify_rewrite(current, rewritten, example_inputs, tolerance)
        current = rewritten

    return current
