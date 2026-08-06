#!/usr/bin/env python3
"""Route Parakeet encoder layer 0's unreliable 4096->1024 FC to Vulkan."""

from __future__ import annotations

import argparse
from pathlib import Path

import flatbuffers
import numpy as np
from tensorflow.lite.python import schema_py_generated as schema


VULKAN_FULLY_CONNECTED = b"MTKEXT_VULKAN_FULLY_CONNECTED"
VULKAN_LAYER_NORM = b"MTKEXT_VULKAN_LAYER_NORM"


def patch(input_path: Path, output_path: Path) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    if len(model.subgraphs) != 1:
        raise RuntimeError("Expected exactly one TFLite subgraph")
    subgraph = model.subgraphs[0]
    if not subgraph.operators:
        raise RuntimeError("Layer 0 graph has no operators")
    projection = subgraph.operators[0]
    source_code = model.operatorCodes[projection.opcodeIndex]
    if source_code.builtinCode != schema.BuiltinOperator.FULLY_CONNECTED:
        raise RuntimeError("Layer 0 operator 0 is not FullyConnected")
    input_shape = list(subgraph.tensors[projection.inputs[0]].shape)
    weights_shape = list(subgraph.tensors[projection.inputs[1]].shape)
    output_shape = list(subgraph.tensors[projection.outputs[0]].shape)
    if input_shape != [1, 251, 4096] or weights_shape != [1024, 4096] or \
            output_shape != [1, 251, 1024] or len(projection.inputs) != 3:
        raise RuntimeError(
            f"Unexpected layer 0 projection shapes: {input_shape}, "
            f"{weights_shape}, {output_shape}"
        )

    custom_code = schema.OperatorCodeT()
    custom_code.builtinCode = schema.BuiltinOperator.CUSTOM
    custom_code.deprecatedBuiltinCode = schema.BuiltinOperator.CUSTOM
    custom_code.customCode = VULKAN_FULLY_CONNECTED
    custom_code.version = 1
    projection.opcodeIndex = len(model.operatorCodes)
    projection.builtinOptionsType = schema.BuiltinOptions.NONE
    projection.builtinOptions = None
    projection.customOptions = np.empty(0, dtype=np.uint8)
    projection.customOptionsFormat = schema.CustomOptionsFormat.FLEXBUFFERS
    model.operatorCodes.append(custom_code)

    operators = subgraph.operators
    layer_norm_starts = [1, 16, 52, 78, 93]
    if len(operators) <= layer_norm_starts[-1] + 9:
        raise RuntimeError("Layer 0 graph is missing expected LayerNorm operators")
    layer_norm_opcode_index = len(model.operatorCodes)
    layer_norm_code = schema.OperatorCodeT()
    layer_norm_code.builtinCode = schema.BuiltinOperator.CUSTOM
    layer_norm_code.deprecatedBuiltinCode = schema.BuiltinOperator.CUSTOM
    layer_norm_code.customCode = VULKAN_LAYER_NORM
    layer_norm_code.version = 1
    model.operatorCodes.append(layer_norm_code)
    for start in layer_norm_starts:
        layer_norm = operators[start]
        layer_norm.opcodeIndex = layer_norm_opcode_index
        layer_norm.inputs = np.asarray(
            [
                operators[start].inputs[0],
                operators[start + 5].inputs[1],
                operators[start + 8].inputs[0],
                operators[start + 3].inputs[1],
            ],
            dtype=np.int32,
        )
        layer_norm.outputs = np.asarray(
            [operators[start + 9].outputs[0]], dtype=np.int32
        )
        layer_norm.builtinOptionsType = schema.BuiltinOptions.NONE
        layer_norm.builtinOptions = None
        layer_norm.customOptions = np.empty(0, dtype=np.uint8)
        layer_norm.customOptionsFormat = schema.CustomOptionsFormat.FLEXBUFFERS
    removed = {
        index
        for start in layer_norm_starts
        for index in range(start + 1, start + 10)
    }
    subgraph.operators = [
        operator for index, operator in enumerate(operators) if index not in removed
    ]

    builder = flatbuffers.Builder(len(source))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    print(f"Patched layer 0 projection and LayerNorms to Vulkan in {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    patch(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
