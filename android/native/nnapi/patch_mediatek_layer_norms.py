#!/usr/bin/env python3
"""Replace expanded float32 LayerNorm sequences with a Vulkan custom op."""

from __future__ import annotations

import argparse
from pathlib import Path

import flatbuffers
import numpy as np
from tensorflow.lite.python import schema_py_generated as schema


VULKAN_LAYER_NORM = b"MTKEXT_VULKAN_LAYER_NORM"
LAYER_NORM_CODES = [
    schema.BuiltinOperator.MEAN,
    schema.BuiltinOperator.SQUARED_DIFFERENCE,
    schema.BuiltinOperator.MEAN,
    schema.BuiltinOperator.ADD,
    schema.BuiltinOperator.RSQRT,
    schema.BuiltinOperator.MUL,
    schema.BuiltinOperator.MUL,
    schema.BuiltinOperator.MUL,
    schema.BuiltinOperator.SUB,
    schema.BuiltinOperator.ADD,
]


def patch(input_path: Path, output_path: Path) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    if len(model.subgraphs) != 1:
        raise RuntimeError("Expected exactly one TFLite subgraph")
    subgraph = model.subgraphs[0]
    operators = subgraph.operators
    builtin_codes = [
        model.operatorCodes[operator.opcodeIndex].builtinCode
        for operator in operators
    ]
    starts = [
        index
        for index in range(len(operators) - len(LAYER_NORM_CODES) + 1)
        if builtin_codes[index:index + len(LAYER_NORM_CODES)] == LAYER_NORM_CODES
    ]
    if len(starts) != 5:
        raise RuntimeError(f"Expected five expanded LayerNorms, found {len(starts)}")

    layer_norm_code = schema.OperatorCodeT()
    layer_norm_code.builtinCode = schema.BuiltinOperator.CUSTOM
    layer_norm_code.deprecatedBuiltinCode = schema.BuiltinOperator.CUSTOM
    layer_norm_code.customCode = VULKAN_LAYER_NORM
    layer_norm_code.version = 1
    layer_norm_opcode_index = len(model.operatorCodes)
    model.operatorCodes.append(layer_norm_code)

    for start in starts:
        layer_norm = operators[start]
        input_tensor = operators[start].inputs[0]
        scale_tensor = operators[start + 5].inputs[1]
        bias_tensor = operators[start + 8].inputs[0]
        epsilon_tensor = operators[start + 3].inputs[1]
        output_tensor = operators[start + 9].outputs[0]
        input_shape = list(subgraph.tensors[input_tensor].shape)
        output_shape = list(subgraph.tensors[output_tensor].shape)
        channels = input_shape[-1]
        if input_shape != output_shape or list(subgraph.tensors[scale_tensor].shape) != [channels] \
                or list(subgraph.tensors[bias_tensor].shape) != [channels] \
                or list(subgraph.tensors[epsilon_tensor].shape) != []:
            raise RuntimeError(f"Unexpected LayerNorm tensors at operator {start}")
        layer_norm.opcodeIndex = layer_norm_opcode_index
        layer_norm.inputs = np.asarray(
            [input_tensor, scale_tensor, bias_tensor, epsilon_tensor],
            dtype=np.int32,
        )
        layer_norm.outputs = np.asarray([output_tensor], dtype=np.int32)
        layer_norm.builtinOptionsType = schema.BuiltinOptions.NONE
        layer_norm.builtinOptions = None
        layer_norm.customOptions = np.empty(0, dtype=np.uint8)
        layer_norm.customOptionsFormat = schema.CustomOptionsFormat.FLEXBUFFERS

    removed = {
        index
        for start in starts
        for index in range(start + 1, start + len(LAYER_NORM_CODES))
    }
    subgraph.operators = [
        operator for index, operator in enumerate(operators) if index not in removed
    ]

    builder = flatbuffers.Builder(len(source))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    print(f"Patched five LayerNorms to Vulkan in {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    patch(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
