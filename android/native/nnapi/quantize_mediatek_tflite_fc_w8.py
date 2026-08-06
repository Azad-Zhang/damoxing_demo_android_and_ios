#!/usr/bin/env python3
"""Quantize delegated TFLite FullyConnected weights to per-channel INT8.

The MediaTek encoder layer graphs keep float32 activations at the public and
custom Vulkan boundaries. This transformation changes only constant weights
owned by builtin FullyConnected operators, producing a TFLite dynamic-range
W8 graph that can be tested against the MT6878 Neuron delegate without
changing graph inputs, outputs, biases, or custom operators.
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


def _buffer_bytes(buffer: schema.BufferT) -> bytes:
    if buffer.data is None:
        return b""
    return bytes(buffer.data)


def _quantize_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    maximum = np.max(np.abs(values), axis=1).astype(np.float32)
    scales = maximum / np.float32(127.0)
    scales[scales == 0] = np.float32(1.0)
    quantized = np.rint(values / scales[:, None])
    quantized = np.clip(quantized, -127, 127).astype(np.int8)
    return quantized, scales


def quantize(input_path: Path, output_path: Path, report_path: Path | None) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    quantized_tensors: set[int] = set()
    report: list[dict[str, object]] = []

    for subgraph_index, subgraph in enumerate(model.subgraphs):
        for operator_index, operator in enumerate(subgraph.operators):
            code = model.operatorCodes[operator.opcodeIndex]
            if code.builtinCode != schema.BuiltinOperator.FULLY_CONNECTED:
                continue
            if len(operator.inputs) < 2:
                raise RuntimeError("FullyConnected operator has no weight input")
            tensor_index = int(operator.inputs[1])
            if tensor_index in quantized_tensors:
                continue
            tensor = subgraph.tensors[tensor_index]
            shape = [int(value) for value in tensor.shape]
            if tensor.type != schema.TensorType.FLOAT32 or len(shape) != 2:
                raise RuntimeError(
                    f"Unsupported FullyConnected weight tensor {tensor_index}: "
                    f"type={tensor.type}, shape={shape}"
                )
            if tensor.buffer <= 0 or tensor.buffer >= len(model.buffers):
                raise RuntimeError(
                    f"FullyConnected weight tensor {tensor_index} is not constant"
                )
            buffer = model.buffers[tensor.buffer]
            raw = _buffer_bytes(buffer)
            expected_bytes = int(np.prod(shape, dtype=np.int64)) * 4
            if len(raw) != expected_bytes:
                raise RuntimeError(
                    f"Unexpected weight buffer size for tensor {tensor_index}: "
                    f"{len(raw)} != {expected_bytes}"
                )

            values = np.frombuffer(raw, dtype="<f4").reshape(shape)
            packed, scales = _quantize_rows(values)
            restored = packed.astype(np.float32) * scales[:, None]
            error = restored - values
            signal_rms = float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))
            error_rms = float(np.sqrt(np.mean(np.square(error, dtype=np.float64))))

            buffer.data = np.frombuffer(packed.tobytes(), dtype=np.uint8)
            tensor.type = schema.TensorType.INT8
            quantization = schema.QuantizationParametersT()
            quantization.scale = scales
            quantization.zeroPoint = np.zeros(shape[0], dtype=np.int64)
            quantization.quantizedDimension = 0
            tensor.quantization = quantization
            quantized_tensors.add(tensor_index)
            report.append(
                {
                    "subgraph": subgraph_index,
                    "operator": operator_index,
                    "tensor": tensor_index,
                    "name": (tensor.name or b"").decode("utf-8", errors="replace"),
                    "shape": shape,
                    "floatBytes": len(raw),
                    "int8Bytes": packed.nbytes,
                    "relativeRmse": error_rms / signal_rms if signal_rms else 0.0,
                    "maximumAbsoluteError": float(np.max(np.abs(error))),
                }
            )

    if not report:
        raise RuntimeError("No float32 FullyConnected weights were found")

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
        "int8WeightBytes": sum(int(item["int8Bytes"]) for item in report),
        "weights": report,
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
    arguments = parser.parse_args()
    quantize(arguments.input, arguments.output, arguments.report)


if __name__ == "__main__":
    main()
