import argparse
import json
from pathlib import Path

import uvicorn

from caloreye_backend.measure import DEFAULT_EVAL_DIR, run_measurement
from caloreye_backend.pipeline import DEFAULT_UNKNOWN_THRESHOLD, build_default_pipeline
from caloreye_backend.samples import DEFAULT_SAMPLES_DIR, run_samples
from caloreye_backend.server import create_app

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
DEFAULT_DEVICE = "cuda"

def run_serve(args: argparse.Namespace) -> None:
    app = create_app(
        pipeline_factory=lambda: build_default_pipeline(
            device=args.device,
            unknown_threshold=args.unknown_threshold
        ),
        load_on_startup=True
    )
    uvicorn.run(app, host=args.host, port=args.port)

def run_analyze_command(args: argparse.Namespace) -> None:
    pipeline = build_default_pipeline(
        device=args.device,
        unknown_threshold=args.unknown_threshold
    )
    result = pipeline.analyze(args.image, include_mask=not args.no_mask)
    print(json.dumps(result.to_dict(), indent=2))

def run_samples_command(args: argparse.Namespace) -> None:
    lines = run_samples(
        output_dir=args.output_dir,
        unknown_threshold=args.unknown_threshold
    )

    for line in lines:
        print(line)

def run_measure_command(args: argparse.Namespace) -> None:
    report = run_measurement(
        output_dir=args.output_dir,
        device=args.device,
        limit=args.limit
    )
    print(
        json.dumps(
            {
                "unknown_threshold_calib": report["unknown_threshold_calib"],
                "s2_val_head": report["s2_val_head"],
                "s2_test_web_head": report["s2_test_web_head"],
                "s2_test_web_pilot_6": report["s2_test_web_pilot_6"]
            },
            indent=2
        )
    )

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="caloreye-backend")
    commands = parser.add_subparsers(dest="command", required=True)

    serve_cmd = commands.add_parser("serve", help="start HTTP inference server")
    serve_cmd.add_argument("--host", default=DEFAULT_HOST)
    serve_cmd.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve_cmd.add_argument("--device", default=DEFAULT_DEVICE)
    serve_cmd.add_argument("--unknown-threshold", type=float, default=DEFAULT_UNKNOWN_THRESHOLD)

    analyze_cmd = commands.add_parser("analyze", help="run inference on one image")
    analyze_cmd.add_argument("image", type=Path)
    analyze_cmd.add_argument("--device", default=DEFAULT_DEVICE)
    analyze_cmd.add_argument("--unknown-threshold", type=float, default=DEFAULT_UNKNOWN_THRESHOLD)
    analyze_cmd.add_argument("--no-mask", action="store_true")

    samples_cmd = commands.add_parser("samples", help="generate 8+1 demo samples")
    samples_cmd.add_argument("--output-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    samples_cmd.add_argument("--unknown-threshold", type=float, default=DEFAULT_UNKNOWN_THRESHOLD)

    measure_cmd = commands.add_parser("measure", help="evaluate zero-shot namer on frozen splits")
    measure_cmd.add_argument("--output-dir", type=Path, default=DEFAULT_EVAL_DIR)
    measure_cmd.add_argument("--device", default=DEFAULT_DEVICE)
    measure_cmd.add_argument("--limit", type=int)

    arguments = parser.parse_args(argv)

    if arguments.command == "serve":
        run_serve(arguments)
    elif arguments.command == "analyze":
        run_analyze_command(arguments)
    elif arguments.command == "samples":
        run_samples_command(arguments)
    elif arguments.command == "measure":
        run_measure_command(arguments)

if __name__ == "__main__":
    main()
