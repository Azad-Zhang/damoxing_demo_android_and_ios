#!/usr/bin/env python3
"""Pack MTKEXT_VULKAN_FULLY_CONNECTED weights in GGML Q8_0 format."""

from __future__ import annotations

import argparse
from pathlib import Path

import flatbuffers
import numpy as np

try:
    from tensorflow.lite.python import schema_py_generated as schema
except ModuleNotFoundError:
    import schema_py_generated as schema


VULKAN_FULLY_CONNECTED = b"MTKEXT_VULKAN_FULLY_CONNECTED"
Q8_BLOCK_VALUES = 32
Q8_BLOCK_BYTES = 2 + Q8_BLOCK_VALUES


def _buffer_bytes(buffer: schema.BufferT) -> bytes:
    if buffer.data is None:
        return b""
    return bytes(buffer.data)


def _quantize_q8_0(values: np.ndarray) -> bytes:
    if values.size % Q8_BLOCK_VALUES != 0:
        raise RuntimeError("Q8_0 value count must be divisible by 32")
    blocks = np.asarray(values, dtype=np.float32).reshape(-1, Q8_BLOCK_VALUES)
    maximum = np.max(np.abs(blocks), axis=1)
    scales = maximum / np.float32(127.0)
    inverse_scales = np.zeros_like(scales)
    nonzero = scales != 0
    inverse_scales[nonzero] = np.float32(1.0) / scales[nonzero]
    scaled = blocks * inverse_scales[:, None]
    rounded = np.sign(scaled) * np.floor(np.abs(scaled) + np.float32(0.5))
    quantized = np.clip(rounded, -127, 127).astype(np.int8)

    packed = np.empty((blocks.shape[0], Q8_BLOCK_BYTES), dtype=np.uint8)
    packed[:, :2] = scales.astype("<f2").view(np.uint8).reshape(-1, 2)
    packed[:, 2:] = quantized.view(np.uint8)
    return packed.tobytes()


def quantize(input_path: Path, output_path: Path) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    matches: list[tuple[schema.SubGraphT, schema.TensorT]] = []
    for subgraph in model.subgraphs:
        for operator in subgraph.operators:
            code = model.operatorCodes[operator.opcodeIndex]
            if (
                code.builtinCode == schema.BuiltinOperator.CUSTOM
                and code.customCode == VULKAN_FULLY_CONNECTED
            ):
                if len(operator.inputs) != 3:
                    raise RuntimeError("Unexpected Vulkan FullyConnected input count")
                matches.append((subgraph, subgraph.tensors[int(operator.inputs[1])]))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one Vulkan FullyConnected weight tensor, found {len(matches)}"
        )

    _, tensor = matches[0]
    shape = [int(value) for value in tensor.shape]
    if tensor.type != schema.TensorType.FLOAT32 or shape != [1024, 4096]:
        raise RuntimeError(f"Unexpected Vulkan FullyConnected weights: {shape}")
    if tensor.buffer <= 0 or tensor.buffer >= len(model.buffers):
        raise RuntimeError("Vulkan FullyConnected weights have no constant buffer")
    buffer = model.buffers[tensor.buffer]
    raw = _buffer_bytes(buffer)
    expected_bytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(np.float32).itemsize
    if len(raw) != expected_bytes:
        raise RuntimeError(
            f"Unexpected Vulkan FullyConnected buffer size: {len(raw)}"
        )

    packed = _quantize_q8_0(np.frombuffer(raw, dtype="<f4"))
    buffer.data = np.frombuffer(packed, dtype=np.uint8)
    tensor.type = schema.TensorType.UINT8
    tensor.shape = np.asarray([len(packed)], dtype=np.int32)
    tensor.shapeSignature = np.asarray([len(packed)], dtype=np.int32)
    tensor.quantization = None

    builder = flatbuffers.Builder(max(len(source), 1024))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    print(
        f"Quantized {np.prod(shape, dtype=np.int64)} values to GGML Q8_0: "
        f"{len(raw)} -> {len(packed)} weight bytes; "
        f"model {len(source)} -> {output_path.stat().st_size} bytes"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    quantize(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
