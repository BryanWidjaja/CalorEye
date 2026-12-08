import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ITERATION_PATTERN = re.compile(
    r"Iteration\s+\d+(?:\s+of\s+\d+)?\s*[:,-]?\s*(?:finished in\s+)?([0-9]+(?:\.[0-9]+)?)\s*ms",
    re.IGNORECASE
)
AGGREGATE_PATTERN = re.compile(
    r"executed successfully\s+(\d+)\s+time\(s\)\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*ms",
    re.IGNORECASE
)
VMHWM_PATTERN = re.compile(r"VmHWM:\s*(\d+)\s*kB")
PSS_PATTERN = re.compile(r"TOTAL PSS:\s*(\d+)")
MODEL_PATTERN = re.compile(r"^model=(.*)$", re.MULTILINE)
ANDROID_PATTERN = re.compile(r"^android=(.*)$", re.MULTILINE)
STAGE_NAMES = ("stage_one", "stage_two")
DEFAULT_WARMUP_RUNS = 10
DEFAULT_ITEMS_PER_PHOTO = 4
MEDIAN_QUANTILE = 0.5
TAIL_QUANTILE = 0.95
KB_PER_MB = 1024
NOTE = "measured on Android 14, not on API 37"
DEVICE_FILE_NAME = "device.txt"
OUTPUT_NAME = "phone_bench.json"
JSON_INDENT = 2
UNKNOWN_DEVICE = "unknown"
LINE_END = "\n"

def parse_runner_log(text: str) -> list[float]:
    values = []

    for match in ITERATION_PATTERN.findall(text):
        values.append(float(match))

    return values

def parse_aggregate_log(text: str) -> float | None:
    match = AGGREGATE_PATTERN.search(text)

    if match is None:
        return None

    return float(match.group(2)) / int(match.group(1))

def drop_warmup(values: list[float], warmup_runs: int) -> list[float]:
    timed = values[warmup_runs:]

    if not timed:
        raise ValueError(f"expected timed runs after {warmup_runs} warm-up runs, found none")

    return timed

def parse_vmhwm_kb(text: str) -> int | None:
    match = VMHWM_PATTERN.search(text)

    if match is None:
        return None

    return int(match.group(1))

def parse_pss_kb(text: str) -> int | None:
    match = PSS_PATTERN.search(text)

    if match is None:
        return None

    return int(match.group(1))

def describe_timings(values: list[float], label: str) -> dict:
    if not values:
        raise ValueError(f"expected {label} timings, found none")

    return {
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.quantile(values, MEDIAN_QUANTILE)),
        "p95_ms": float(np.quantile(values, TAIL_QUANTILE))
    }

def summarize_bench(
        stage_one_ms: list[float],
        stage_two_ms: list[float],
        *,
        items_per_photo: int = DEFAULT_ITEMS_PER_PHOTO,
        memory: dict
    ) -> dict:
    stage_one = describe_timings(stage_one_ms, "stage one")
    stage_two = describe_timings(stage_two_ms, "stage two")
    item_cost_ms = items_per_photo * stage_two["mean_ms"]
    pipeline_p50 = stage_one["p50_ms"] + items_per_photo * stage_two["p50_ms"]
    pipeline_p95 = stage_one["p95_ms"] + items_per_photo * stage_two["p95_ms"]

    return {
        "device": memory.get("device", UNKNOWN_DEVICE),
        "android_version": memory.get("android_version", UNKNOWN_DEVICE),
        "runs": len(stage_one_ms),
        "items_per_photo": items_per_photo,
        "stage_one": stage_one,
        "stage_two": stage_two,
        "stage_one_ms_mean": stage_one["mean_ms"],
        "stage_two_ms_mean": stage_two["mean_ms"],
        "item_cost_ms_mean": item_cost_ms,
        "pipeline_p50_ms": pipeline_p50,
        "pipeline_p95_ms": pipeline_p95,
        "p50_ms": pipeline_p50,
        "p95_ms": pipeline_p95,
        "peak_pss_mb": memory.get("peak_pss_mb"),
        "vmhwm_mb": memory.get("vmhwm_mb"),
        "note": NOTE
    }

def write_phone_bench(path: Path, summary: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=JSON_INDENT) + "\n", encoding="utf-8")

    return path

def read_device(bench_dir: Path) -> dict:
    device_path = bench_dir / DEVICE_FILE_NAME
    device = {"device": UNKNOWN_DEVICE, "android_version": UNKNOWN_DEVICE}

    if not device_path.is_file():
        return device

    text = device_path.read_text(encoding="utf-8")
    model_match = MODEL_PATTERN.search(text)
    android_match = ANDROID_PATTERN.search(text)

    if model_match is not None:
        device["device"] = model_match.group(1).strip()

    if android_match is not None:
        device["android_version"] = android_match.group(1).strip()

    return device

def read_stage_series(bench_dir: Path, stage: str, warmup_runs: int) -> tuple[list, bool]:
    series = []
    is_aggregate = False

    for log_path in sorted(bench_dir.glob(f"{stage}_run*.log")):
        text = log_path.read_text(encoding="utf-8")
        values = parse_runner_log(text)

        if values:
            series.extend(drop_warmup(values, warmup_runs))
            continue

        mean_ms = parse_aggregate_log(text)

        if mean_ms is None:
            raise ValueError(f"expected executor_runner timings in {log_path}, found none")

        series.append(mean_ms)
        is_aggregate = True

    if not series:
        raise ValueError(f"expected {stage}_run*.log files in {bench_dir}, found none")

    return series, is_aggregate

def read_peak_memory_kb(bench_dir: Path) -> tuple[int, int]:
    peak_vmhwm = 0
    peak_pss = 0

    for memory_path in sorted(bench_dir.glob("*_run*.mem")):
        text = memory_path.read_text(encoding="utf-8")
        peak_vmhwm = max(peak_vmhwm, parse_vmhwm_kb(text) or 0)
        peak_pss = max(peak_pss, parse_pss_kb(text) or 0)

    return peak_vmhwm, peak_pss

def summarize_bench_dir(bench_dir: Path, warmup_runs: int = DEFAULT_WARMUP_RUNS) -> dict:
    stage_one, one_is_aggregate = read_stage_series(bench_dir, STAGE_NAMES[0], warmup_runs)
    stage_two, two_is_aggregate = read_stage_series(bench_dir, STAGE_NAMES[1], warmup_runs)
    peak_vmhwm, peak_pss = read_peak_memory_kb(bench_dir)
    memory = read_device(bench_dir)
    memory["vmhwm_mb"] = peak_vmhwm / KB_PER_MB
    memory["peak_pss_mb"] = peak_pss / KB_PER_MB
    summary = summarize_bench(stage_one, stage_two, memory=memory)
    summary["percentiles_are_means"] = one_is_aggregate or two_is_aggregate

    return summary

def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(prog="caloreye.export.bench")
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--warmup-runs", type=int, default=DEFAULT_WARMUP_RUNS)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args(argv)
    summary = summarize_bench_dir(arguments.bench_dir, arguments.warmup_runs)
    output_path = arguments.output or arguments.bench_dir / OUTPUT_NAME
    write_phone_bench(output_path, summary)

    return [
        f"phone bench {output_path}",
        f"pipeline p50 {summary['p50_ms']:.0f} ms p95 {summary['p95_ms']:.0f} ms",
        f"peak pss {summary['peak_pss_mb']:.0f} MB vmhwm {summary['vmhwm_mb']:.0f} MB"
    ]

if __name__ == "__main__":
    for line in main():
        sys.stdout.write(line + LINE_END)
