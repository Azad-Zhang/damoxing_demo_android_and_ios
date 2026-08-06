#!/usr/bin/env python3
"""Prepare the quantized Parakeet encoder for ONNX-to-TFLite conversion.

The ONNX Runtime quantizer expands convolution bias into explicit Reshape/Add
nodes using NCHW/NCL shapes. onnx2tf converts those convolutions to NHWC/NLC,
but does not transpose the explicit bias shape. This script creates a build
artifact with static 20-second inputs and channel-last bias reshape constants.
The source ONNX model is never modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def prepare(input_path: Path, output_path: Path, replacements_path: Path) -> None:
    model = onnx.load(input_path)
    input_shapes = {"audio_signal": [1, 128, 2001]}
    for graph_input in model.graph.input:
        shape = input_shapes.get(graph_input.name)
        if shape is None:
            continue
        dimensions = graph_input.type.tensor_type.shape.dim
        del dimensions[:]
        for size in shape:
            dimensions.add().dim_value = size

    runtime_inputs = [
        graph_input for graph_input in model.graph.input
        if graph_input.name != "length"
    ]
    if len(runtime_inputs) == len(model.graph.input):
        raise RuntimeError("Expected a runtime length input")
    del model.graph.input[:]
    model.graph.input.extend(runtime_inputs)
    model.graph.initializer.append(
        numpy_helper.from_array(np.asarray([2001], dtype=np.int64), "length"),
    )

    initializers = {
        initializer.name: numpy_helper.to_array(initializer)
        for initializer in model.graph.initializer
    }
    replacements: list[dict[str, object]] = []
    for node in model.graph.node:
        if node.op_type != "Reshape" or len(node.input) < 2:
            continue
        shape_name = node.input[1]
        if "bias_reshape_shape" not in shape_name or shape_name not in initializers:
            continue
        shape = initializers[shape_name]
        replacement: np.ndarray | None = None
        if np.array_equal(shape, np.asarray([1, -1, 1, 1], dtype=shape.dtype)):
            replacement = np.asarray([1, 1, 1, -1], dtype=shape.dtype)
        elif np.array_equal(shape, np.asarray([1, -1, 1], dtype=shape.dtype)):
            replacement = np.asarray([1, 1, -1], dtype=shape.dtype)
        if replacement is None:
            continue
        if not node.name:
            node.name = f"{node.output[0]}_reshape"
        replacements.append(
            {
                "op_name": node.name,
                "param_target": "inputs",
                "param_name": shape_name,
                "values": replacement.tolist(),
            },
        )

    if not replacements:
        raise RuntimeError("No convolution bias reshape constants were updated")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    replacements_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.checker.check_model(model)
    onnx.save(model, output_path)
    replacements_path.write_text(
        json.dumps({"operations": replacements}, indent=2),
        encoding="utf-8",
    )
    print(
        f"Prepared {output_path} and {replacements_path} with "
        f"{len(replacements)} channel-last bias replacements",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("replacements", type=Path)
    arguments = parser.parse_args()
    prepare(arguments.input, arguments.output, arguments.replacements)


if __name__ == "__main__":
    main()
