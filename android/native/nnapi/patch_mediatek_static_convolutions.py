#!/usr/bin/env python3
"""Rewrite Conformer Conv2D nodes into NNAPI-friendly static operators.

The two 1x1 convolutions are ordinary channel projections and can be expressed
as FullyConnected while preserving leading dimensions. The middle grouped
1x9 convolution is a depthwise convolution; onnx2tf emits it as grouped
Conv2D, which the MT6878 NNAPI delegate leaves on the CPU path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import flatbuffers
import numpy as np
from tensorflow.lite.python import schema_py_generated as schema


def _shape(tensor: schema.TensorT) -> tuple[int, ...]:
    return tuple(int(value) for value in tensor.shape)


def patch(input_path: Path, output_path: Path) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    if len(model.subgraphs) != 1:
        raise RuntimeError("Expected one TFLite subgraph")
    subgraph = model.subgraphs[0]

    fully_connected_opcode = next(
        (
            index
            for index, code in enumerate(model.operatorCodes)
            if code.builtinCode == schema.BuiltinOperator.FULLY_CONNECTED
        ),
        None,
    )
    if fully_connected_opcode is None:
        raise RuntimeError("Model has no FullyConnected opcode")

    depthwise_opcode = next(
        (
            index
            for index, code in enumerate(model.operatorCodes)
            if code.builtinCode == schema.BuiltinOperator.DEPTHWISE_CONV_2D
        ),
        None,
    )
    if depthwise_opcode is None:
        code = schema.OperatorCodeT()
        code.deprecatedBuiltinCode = schema.BuiltinOperator.DEPTHWISE_CONV_2D
        code.builtinCode = schema.BuiltinOperator.DEPTHWISE_CONV_2D
        code.version = 1
        model.operatorCodes.append(code)
        depthwise_opcode = len(model.operatorCodes) - 1

    conv_opcodes = {
        index
        for index, code in enumerate(model.operatorCodes)
        if code.builtinCode == schema.BuiltinOperator.CONV_2D
    }
    pointwise_count = 0
    depthwise_count = 0
    for operator in subgraph.operators:
        if operator.opcodeIndex not in conv_opcodes:
            continue
        input_tensor = subgraph.tensors[operator.inputs[0]]
        weight_tensor = subgraph.tensors[operator.inputs[1]]
        output_tensor = subgraph.tensors[operator.outputs[0]]
        input_shape = _shape(input_tensor)
        weight_shape = _shape(weight_tensor)
        output_shape = _shape(output_tensor)
        if len(input_shape) != 4 or len(weight_shape) != 4 or len(output_shape) != 4:
            raise RuntimeError(
                f"Unsupported convolution ranks: {input_shape}, {weight_shape}, {output_shape}",
            )

        output_channels, kernel_h, kernel_w, filter_channels = weight_shape
        input_channels = input_shape[-1]
        if kernel_h == kernel_w == 1 and filter_channels == input_channels:
            weight_tensor.shape = np.asarray(
                [output_channels, input_channels], dtype=np.int32,
            )
            if weight_tensor.shapeSignature is not None:
                weight_tensor.shapeSignature = weight_tensor.shape.copy()
            options = schema.FullyConnectedOptionsT()
            options.fusedActivationFunction = schema.ActivationFunctionType.NONE
            options.weightsFormat = schema.FullyConnectedOptionsWeightsFormat.DEFAULT
            options.keepNumDims = True
            operator.opcodeIndex = fully_connected_opcode
            operator.builtinOptionsType = schema.BuiltinOptions.FullyConnectedOptions
            operator.builtinOptions = options
            pointwise_count += 1
            continue

        if (
            filter_channels == 1
            and output_channels == input_channels
            and kernel_h == 1
            and kernel_w > 1
        ):
            if weight_tensor.type != schema.TensorType.FLOAT32:
                raise RuntimeError("Depthwise rewrite currently requires float32 weights")
            buffer = model.buffers[weight_tensor.buffer]
            values = np.frombuffer(bytes(buffer.data), dtype=np.float32).reshape(weight_shape)
            # TFLite grouped Conv2D: [O, H, W, 1]. DepthwiseConv2D expects
            # [1, H, W, O], with channel as the fastest-changing dimension.
            values = np.ascontiguousarray(values.transpose(1, 3, 2, 0))
            buffer.data = np.frombuffer(values.tobytes(), dtype=np.uint8)
            weight_tensor.shape = np.asarray(values.shape, dtype=np.int32)
            if weight_tensor.shapeSignature is not None:
                weight_tensor.shapeSignature = weight_tensor.shape.copy()

            old_options = operator.builtinOptions
            options = schema.DepthwiseConv2DOptionsT()
            options.padding = old_options.padding
            options.strideW = old_options.strideW
            options.strideH = old_options.strideH
            options.depthMultiplier = 1
            options.fusedActivationFunction = old_options.fusedActivationFunction
            options.dilationWFactor = old_options.dilationWFactor
            options.dilationHFactor = old_options.dilationHFactor
            operator.opcodeIndex = depthwise_opcode
            operator.builtinOptionsType = schema.BuiltinOptions.DepthwiseConv2DOptions
            operator.builtinOptions = options
            depthwise_count += 1
            continue

        raise RuntimeError(f"Unsupported convolution shape: {weight_shape}")

    if pointwise_count != 2 or depthwise_count != 1:
        raise RuntimeError(
            f"Expected two pointwise and one depthwise convolution, got "
            f"{pointwise_count} and {depthwise_count}",
        )

    builder = flatbuffers.Builder(len(source))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    print(
        f"Rewrote {pointwise_count} pointwise and {depthwise_count} depthwise "
        f"convolutions in {output_path}",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    patch(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
