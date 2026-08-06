#!/usr/bin/env python3
"""Route large float TFLite FullyConnected ops to Vulkan GGML Q4_0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import flatbuffers
import numpy as np

try:
    from tensorflow.lite.python import schema_py_generated as schema
except ModuleNotFoundError:
    import schema_py_generated as schema


VULKAN_FULLY_CONNECTED = b"MTKEXT_VULKAN_FULLY_CONNECTED"
Q4_BLOCK_VALUES = 32
Q4_BLOCK_BYTES = 18


def _buffer_bytes(buffer: schema.BufferT) -> bytes:
    if buffer.data is None:
        return b""
    return bytes(buffer.data)


def _quantize_q4_0(values: np.ndarray) -> tuple[bytes, float, float]:
    if values.size % Q4_BLOCK_VALUES != 0:
        raise RuntimeError("Q4_0 value count must be divisible by 32")
    blocks = np.asarray(values, dtype=np.float32).reshape(-1, Q4_BLOCK_VALUES)
    absolute = np.abs(blocks)
    maximum_indices = np.argmax(absolute, axis=1)
    signed_maximum = blocks[np.arange(blocks.shape[0]), maximum_indices]
    scales = signed_maximum / np.float32(-8.0)
    inverse_scales = np.zeros_like(scales)
    nonzero = scales != 0
    inverse_scales[nonzero] = np.float32(1.0) / scales[nonzero]
    scaled = blocks * inverse_scales[:, None]
    quantized = np.minimum(15, scaled + np.float32(8.5)).astype(np.uint8)
    packed_nibbles = quantized[:, :16] | (quantized[:, 16:] << 4)

    packed = np.empty((blocks.shape[0], Q4_BLOCK_BYTES), dtype=np.uint8)
    packed[:, :2] = scales.astype("<f2").view(np.uint8).reshape(-1, 2)
    packed[:, 2:] = packed_nibbles

    restored = np.empty_like(blocks)
    restored[:, :16] = (packed_nibbles & 0x0F).astype(np.float32) - 8.0
    restored[:, 16:] = (packed_nibbles >> 4).astype(np.float32) - 8.0
    restored *= scales[:, None]
    error = restored - blocks
    signal_rms = float(np.sqrt(np.mean(np.square(blocks, dtype=np.float64))))
    error_rms = float(np.sqrt(np.mean(np.square(error, dtype=np.float64))))
    return (
        packed.tobytes(),
        error_rms / signal_rms if signal_rms else 0.0,
        float(np.max(np.abs(error))),
    )


def _custom_opcode(model: schema.ModelT) -> int:
    for index, code in enumerate(model.operatorCodes):
        if (
            code.builtinCode == schema.BuiltinOperator.CUSTOM
            and code.customCode == VULKAN_FULLY_CONNECTED
        ):
            return index
    code = schema.OperatorCodeT()
    code.builtinCode = schema.BuiltinOperator.CUSTOM
    code.deprecatedBuiltinCode = schema.BuiltinOperator.CUSTOM
    code.customCode = VULKAN_FULLY_CONNECTED
    code.version = 1
    model.operatorCodes.append(code)
    return len(model.operatorCodes) - 1


def _zero_bias(
    model: schema.ModelT,
    subgraph: schema.SubGraphT,
    output_channels: int,
    name: bytes,
) -> int:
    buffer = schema.BufferT()
    buffer.data = np.zeros(output_channels * 4, dtype=np.uint8)
    model.buffers.append(buffer)
    tensor = schema.TensorT()
    tensor.shape = np.asarray([output_channels], dtype=np.int32)
    tensor.shapeSignature = tensor.shape.copy()
    tensor.type = schema.TensorType.FLOAT32
    tensor.buffer = len(model.buffers) - 1
    tensor.name = name + b"__q4_zero_bias"
    tensor.isVariable = False
    tensor.hasRank = True
    subgraph.tensors.append(tensor)
    return len(subgraph.tensors) - 1


def quantize(
    input_path: Path,
    output_path: Path,
    report_path: Path | None,
    minimum_elements: int,
) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    custom_opcode = _custom_opcode(model)
    report: list[dict[str, object]] = []

    for subgraph_index, subgraph in enumerate(model.subgraphs):
        for operator_index, operator in enumerate(subgraph.operators):
            code = model.operatorCodes[operator.opcodeIndex]
            if code.builtinCode != schema.BuiltinOperator.FULLY_CONNECTED:
                continue
            if len(operator.inputs) < 2:
                raise RuntimeError("FullyConnected operator has no weight input")
            input_tensor = subgraph.tensors[int(operator.inputs[0])]
            weight_tensor = subgraph.tensors[int(operator.inputs[1])]
            output_tensor = subgraph.tensors[int(operator.outputs[0])]
            input_shape = [int(value) for value in input_tensor.shape]
            weight_shape = [int(value) for value in weight_tensor.shape]
            output_shape = [int(value) for value in output_tensor.shape]
            if (
                input_tensor.type != schema.TensorType.FLOAT32
                or output_tensor.type != schema.TensorType.FLOAT32
                or weight_tensor.type != schema.TensorType.FLOAT32
                or len(input_shape) != 3
                or len(output_shape) != 3
                or len(weight_shape) != 2
            ):
                continue
            element_count = int(np.prod(weight_shape, dtype=np.int64))
            if element_count < minimum_elements:
                continue
            output_channels, inner = weight_shape
            if (
                input_shape[-1] != inner
                or output_shape[-1] != output_channels
                or input_shape[:-1] != output_shape[:-1]
                or inner % Q4_BLOCK_VALUES != 0
            ):
                raise RuntimeError(
                    f"Unexpected FullyConnected shapes at {operator_index}: "
                    f"{input_shape}, {weight_shape}, {output_shape}"
                )
            if weight_tensor.buffer <= 0 or weight_tensor.buffer >= len(model.buffers):
                raise RuntimeError("FullyConnected weights are not constant")
            buffer = model.buffers[weight_tensor.buffer]
            raw = _buffer_bytes(buffer)
            expected_bytes = element_count * 4
            if len(raw) != expected_bytes:
                raise RuntimeError(
                    f"Unexpected weight bytes at {operator_index}: "
                    f"{len(raw)} != {expected_bytes}"
                )
            packed, relative_rmse, maximum_error = _quantize_q4_0(
                np.frombuffer(raw, dtype="<f4")
            )
            buffer.data = np.frombuffer(packed, dtype=np.uint8)
            weight_tensor.type = schema.TensorType.UINT8
            weight_tensor.shape = np.asarray([len(packed)], dtype=np.int32)
            weight_tensor.shapeSignature = weight_tensor.shape.copy()
            weight_tensor.quantization = None

            inputs = [int(value) for value in operator.inputs]
            if len(inputs) < 3 or inputs[2] < 0:
                bias_index = _zero_bias(
                    model,
                    subgraph,
                    output_channels,
                    weight_tensor.name or b"vulkan_fc",
                )
                inputs = [inputs[0], inputs[1], bias_index]
            else:
                bias_tensor = subgraph.tensors[inputs[2]]
                if (
                    bias_tensor.type != schema.TensorType.FLOAT32
                    or [int(value) for value in bias_tensor.shape]
                    != [output_channels]
                ):
                    raise RuntimeError("Vulkan Q4 FullyConnected bias must be FLOAT32")

            operator.opcodeIndex = custom_opcode
            operator.inputs = np.asarray(inputs, dtype=np.int32)
            operator.builtinOptionsType = schema.BuiltinOptions.NONE
            operator.builtinOptions = None
            operator.customOptions = np.empty(0, dtype=np.uint8)
            operator.customOptionsFormat = schema.CustomOptionsFormat.FLEXBUFFERS
            report.append(
                {
                    "subgraph": subgraph_index,
                    "operator": operator_index,
                    "weightShape": weight_shape,
                    "floatBytes": len(raw),
                    "q4Bytes": len(packed),
                    "relativeWeightRmse": relative_rmse,
                    "maximumWeightAbsoluteError": maximum_error,
                }
            )

    if not report:
        raise RuntimeError("No eligible float FullyConnected operators were found")
    builder = flatbuffers.Builder(max(len(source), 1024))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "operatorCount": len(report),
        "inputBytes": len(source),
        "outputBytes": output_path.stat().st_size,
        "floatWeightBytes": sum(int(item["floatBytes"]) for item in report),
        "q4WeightBytes": sum(int(item["q4Bytes"]) for item in report),
        "operators": report,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--minimum-elements", type=int, default=4_194_304)
    arguments = parser.parse_args()
    if arguments.minimum_elements <= 0:
        parser.error("--minimum-elements must be positive")
    quantize(
        arguments.input,
        arguments.output,
        arguments.report,
        arguments.minimum_elements,
    )


if __name__ == "__main__":
    main()
