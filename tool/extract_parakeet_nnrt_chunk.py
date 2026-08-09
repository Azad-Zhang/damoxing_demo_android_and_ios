#!/usr/bin/env python3
"""Extract consecutive Parakeet Conformer layers as an NNRT chunk model."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx.utils import Extractor


def layer_output(layer: int) -> str:
    return f"/layers.{layer}/norm_out/LayerNormalization_output_0"


def chunk_input(start_layer: int) -> str:
    if start_layer == 0:
        return "InsertedPrecisionFreeCast_/pre_encode/out/Add_output_0"
    return layer_output(start_layer - 1)


def extract(source_path: Path, output_path: Path, start: int, end: int) -> None:
    if not 0 <= start < end <= 24:
        raise RuntimeError(f"invalid layer range [{start}, {end})")
    model = onnx.load(source_path, load_external_data=False)
    extracted = Extractor(model).extract_model(
        [chunk_input(start)], [layer_output(end - 1)]
    )
    del extracted.graph.value_info[:]
    extracted = onnx.shape_inference.infer_shapes(
        extracted, strict_mode=False, data_prop=False
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(extracted, output_path)
    onnx.checker.check_model(output_path, full_check=True)
    print(
        f"extracted layers [{start}, {end}) with "
        f"{len(extracted.graph.node)} nodes and "
        f"{len(extracted.graph.initializer)} initializers; wrote {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start-layer", type=int, required=True)
    parser.add_argument("--end-layer", type=int, required=True)
    args = parser.parse_args()
    extract(args.source, args.output, args.start_layer, args.end_layer)


if __name__ == "__main__":
    main()
