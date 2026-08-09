#!/usr/bin/env python3
"""Create a Core ML palettized Parakeet encoder benchmark variant."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import coremltools as ct
from coremltools.optimize.coreml import (
    OpPalettizerConfig,
    OptimizationConfig,
    palettize_weights,
)


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument(
        "--granularity",
        choices=("per_tensor", "per_grouped_channel"),
        default="per_grouped_channel",
    )
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--per-channel-scale", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    model = ct.models.MLModel(
        str(args.input),
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    palettizer = OpPalettizerConfig(
        mode="kmeans",
        nbits=args.bits,
        granularity=args.granularity,
        group_size=args.group_size,
        enable_per_channel_scale=args.per_channel_scale,
        num_kmeans_workers=args.workers,
    )

    started = time.perf_counter()
    quantized = palettize_weights(
        model,
        OptimizationConfig(global_config=palettizer),
    )
    elapsed_seconds = time.perf_counter() - started

    variant = f"enc{args.bits}bit-{args.granularity}"
    quantized.short_description = f"{variant} quantized - encoder"
    quantized.author = "Fluid Inference / benchmark variant"
    quantized.save(str(args.output))

    metadata = {
        "source": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "mode": "kmeans",
        "nbits": args.bits,
        "granularity": args.granularity,
        "groupSize": args.group_size,
        "enablePerChannelScale": args.per_channel_scale,
        "workers": args.workers,
        "elapsedSeconds": elapsed_seconds,
        "sizeBytes": directory_size(args.output),
        "coremltoolsVersion": ct.__version__,
    }
    metadata_path = args.output.parent / "quantization_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
