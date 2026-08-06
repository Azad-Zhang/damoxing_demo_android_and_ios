#!/usr/bin/env python3
"""Replace calibrated INT8 FC islands with float-boundary Vulkan Q4 FC ops.

The MediaTek INT8 encoder uses this repeated pattern:

    FLOAT32 -> QUANTIZE -> FullyConnected(INT8) -> DEQUANTIZE -> FLOAT32

This converter preserves the float graph boundaries and any remaining INT8
operators, but replaces eligible rank-3 FullyConnected islands with the
MTKEXT_VULKAN_FULLY_CONNECTED custom op backed by GGML Q4_0 weights. Keeping
the convolution-style rank-4 FC islands on Neuron reduces model size without
forcing those tensors through an unsupported Vulkan custom-op shape.
"""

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
    return b"" if buffer.data is None else bytes(buffer.data)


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


def _quant_values(tensor: schema.TensorT) -> tuple[float, int]:
    quantization = tensor.quantization
    if (
        quantization is None
        or quantization.scale is None
        or len(quantization.scale) != 1
    ):
        raise RuntimeError("Expected per-tensor quantization")
    zero_points = quantization.zeroPoint
    zero_point = 0 if zero_points is None or len(zero_points) == 0 else int(zero_points[0])
    return float(quantization.scale[0]), zero_point


def _pack_q4(values: np.ndarray) -> tuple[bytes, float, float]:
    if values.size % Q4_BLOCK_VALUES != 0:
        raise RuntimeError("Q4_0 value count must be divisible by 32")
    blocks = np.asarray(values, dtype=np.float32).reshape(-1, Q4_BLOCK_VALUES)
    maximum_indices = np.argmax(np.abs(blocks), axis=1)
    signed_maximum = blocks[np.arange(blocks.shape[0]), maximum_indices]
    scales = signed_maximum / np.float32(-8.0)
    inverse_scales = np.zeros_like(scales)
    nonzero = scales != 0
    inverse_scales[nonzero] = np.float32(1.0) / scales[nonzero]
    quantized = np.minimum(15, blocks * inverse_scales[:, None] + 8.5).astype(
        np.uint8
    )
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


def _append_float_bias(
    model: schema.ModelT,
    subgraph: schema.SubGraphT,
    source: schema.TensorT | None,
    output_channels: int,
    name: bytes,
) -> int:
    if source is None:
        values = np.zeros(output_channels, dtype="<f4")
    else:
        if source.type != schema.TensorType.INT32:
            raise RuntimeError("INT8 FullyConnected bias must be INT32")
        raw = _buffer_bytes(model.buffers[source.buffer])
        quantization = source.quantization
        if quantization is None or quantization.scale is None:
            raise RuntimeError("INT32 bias has no quantization scale")
        scales = np.asarray(quantization.scale, dtype=np.float32)
        if scales.size not in (1, output_channels):
            raise RuntimeError("Unexpected INT32 bias scale count")
        values = np.frombuffer(raw, dtype="<i4").astype(np.float32)
        if values.size != output_channels:
            raise RuntimeError("Unexpected INT32 bias size")
        values *= scales if scales.size > 1 else scales[0]

    buffer = schema.BufferT()
    buffer.data = np.frombuffer(values.astype("<f4").tobytes(), dtype=np.uint8)
    model.buffers.append(buffer)
    tensor = schema.TensorT()
    tensor.shape = np.asarray([output_channels], dtype=np.int32)
    tensor.shapeSignature = tensor.shape.copy()
    tensor.type = schema.TensorType.FLOAT32
    tensor.buffer = len(model.buffers) - 1
    tensor.name = name + b"__vulkan_q4_bias"
    tensor.isVariable = False
    tensor.hasRank = True
    subgraph.tensors.append(tensor)
    return len(subgraph.tensors) - 1


def convert(input_path: Path, output_path: Path, report_path: Path | None) -> None:
    source_bytes = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source_bytes, 0))
    if len(model.subgraphs) != 1:
        raise RuntimeError("Expected one TFLite subgraph")
    subgraph = model.subgraphs[0]

    producer: dict[int, int] = {}
    consumers: dict[int, list[int]] = {}
    for operator_index, operator in enumerate(subgraph.operators):
        for tensor_index in operator.outputs:
            if tensor_index >= 0:
                producer[int(tensor_index)] = operator_index
        for tensor_index in operator.inputs:
            if tensor_index >= 0:
                consumers.setdefault(int(tensor_index), []).append(operator_index)

    candidates: dict[int, tuple[int, int, int, int]] = {}
    for operator_index, operator in enumerate(subgraph.operators):
        code = model.operatorCodes[operator.opcodeIndex]
        if code.builtinCode != schema.BuiltinOperator.FULLY_CONNECTED:
            continue
        if len(operator.inputs) < 2 or len(operator.outputs) != 1:
            continue
        input_index = int(operator.inputs[0])
        weight_index = int(operator.inputs[1])
        output_index = int(operator.outputs[0])
        input_producer = producer.get(input_index)
        output_consumers = consumers.get(output_index, [])
        if input_producer is None or len(output_consumers) != 1:
            continue
        quantize = subgraph.operators[input_producer]
        dequantize_index = output_consumers[0]
        dequantize = subgraph.operators[dequantize_index]
        quantize_code = model.operatorCodes[quantize.opcodeIndex]
        dequantize_code = model.operatorCodes[dequantize.opcodeIndex]
        if (
            quantize_code.builtinCode != schema.BuiltinOperator.QUANTIZE
            or dequantize_code.builtinCode != schema.BuiltinOperator.DEQUANTIZE
            or len(quantize.inputs) != 1
            or len(dequantize.outputs) != 1
        ):
            continue
        float_input_index = int(quantize.inputs[0])
        float_output_index = int(dequantize.outputs[0])
        float_input = subgraph.tensors[float_input_index]
        float_output = subgraph.tensors[float_output_index]
        weight = subgraph.tensors[weight_index]
        input_shape = [int(value) for value in float_input.shape]
        output_shape = [int(value) for value in float_output.shape]
        if (
            float_input.type != schema.TensorType.FLOAT32
            or float_output.type != schema.TensorType.FLOAT32
            or weight.type != schema.TensorType.INT8
            or len(input_shape) < 2
            or len(output_shape) != len(input_shape)
            or len(weight.shape) != 2
            or input_shape[:-1] != output_shape[:-1]
            or input_shape[-1] != int(weight.shape[1])
            or output_shape[-1] != int(weight.shape[0])
        ):
            continue
        candidates[operator_index] = (
            input_producer,
            dequantize_index,
            float_input_index,
            float_output_index,
        )

    if not candidates:
        raise RuntimeError("No calibrated rank-3 INT8 FullyConnected islands found")

    removable_quantize = {
        quantize_index
        for quantize_index in {item[0] for item in candidates.values()}
        if all(consumer in candidates for consumer in consumers[int(subgraph.operators[quantize_index].outputs[0])])
    }
    removable_dequantize = {item[1] for item in candidates.values()}
    custom_opcode = _custom_opcode(model)
    converted: list[dict[str, object]] = []
    rewritten: list[schema.OperatorT] = []

    for operator_index, operator in enumerate(subgraph.operators):
        if operator_index in removable_quantize or operator_index in removable_dequantize:
            continue
        candidate = candidates.get(operator_index)
        if candidate is None:
            rewritten.append(operator)
            continue

        _, _, float_input_index, float_output_index = candidate
        weight_index = int(operator.inputs[1])
        weight = subgraph.tensors[weight_index]
        weight_shape = [int(value) for value in weight.shape]
        output_channels, inner = weight_shape
        raw = _buffer_bytes(model.buffers[weight.buffer])
        if len(raw) != output_channels * inner:
            raise RuntimeError("Unexpected INT8 FC weight byte count")
        scale, zero_point = _quant_values(weight)
        values = (
            np.frombuffer(raw, dtype=np.int8).astype(np.float32) - zero_point
        ) * np.float32(scale)
        packed, relative_rmse, maximum_error = _pack_q4(values)
        model.buffers[weight.buffer].data = np.frombuffer(packed, dtype=np.uint8)
        weight.type = schema.TensorType.UINT8
        weight.shape = np.asarray([len(packed)], dtype=np.int32)
        weight.shapeSignature = weight.shape.copy()
        weight.quantization = None

        bias_source = None
        if len(operator.inputs) >= 3 and int(operator.inputs[2]) >= 0:
            bias_source = subgraph.tensors[int(operator.inputs[2])]
        bias_index = _append_float_bias(
            model,
            subgraph,
            bias_source,
            output_channels,
            weight.name or b"vulkan_q4_fc",
        )
        custom = schema.OperatorT()
        custom.opcodeIndex = custom_opcode
        custom.inputs = np.asarray(
            [float_input_index, weight_index, bias_index], dtype=np.int32
        )
        custom.outputs = np.asarray([float_output_index], dtype=np.int32)
        custom.builtinOptionsType = schema.BuiltinOptions.NONE
        custom.builtinOptions = None
        custom.customOptions = np.empty(0, dtype=np.uint8)
        custom.customOptionsFormat = schema.CustomOptionsFormat.FLEXBUFFERS
        rewritten.append(custom)
        converted.append(
            {
                "operator": operator_index,
                "weightShape": weight_shape,
                "int8Bytes": len(raw),
                "q4Bytes": len(packed),
                "relativeWeightRmse": relative_rmse,
                "maximumWeightAbsoluteError": maximum_error,
            }
        )

    subgraph.operators = rewritten
    builder = flatbuffers.Builder(max(len(source_bytes), 1024))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    report = {
        "input": str(input_path),
        "output": str(output_path),
        "operatorCount": len(converted),
        "inputBytes": len(source_bytes),
        "outputBytes": output_path.stat().st_size,
        "int8WeightBytes": sum(int(item["int8Bytes"]) for item in converted),
        "q4WeightBytes": sum(int(item["q4Bytes"]) for item in converted),
        "operators": converted,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()
    convert(arguments.input, arguments.output, arguments.report)


if __name__ == "__main__":
    main()
