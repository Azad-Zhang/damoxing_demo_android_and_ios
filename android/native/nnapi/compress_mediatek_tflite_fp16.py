#!/usr/bin/env python3
"""Store delegated TFLite float constants as FP16 without changing I/O types.

The MT6878 hybrid encoder keeps custom Vulkan inputs in float32, while static
weights used by NNAPI/Neuron are rewritten to float16 constants followed by a
TFLite Dequantize node. A delegate that accepts the model must absorb those
Dequantize nodes; the native runtime's CPU tripwire rejects any that remain on
the host path.
"""

from __future__ import annotations

import argparse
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


def _dequantize_opcode(model: schema.ModelT) -> int:
    for index, code in enumerate(model.operatorCodes):
        if code.builtinCode == schema.BuiltinOperator.DEQUANTIZE:
            code.version = max(code.version, 3)
            return index
    code = schema.OperatorCodeT()
    code.builtinCode = schema.BuiltinOperator.DEQUANTIZE
    code.deprecatedBuiltinCode = schema.BuiltinOperator.DEQUANTIZE
    code.version = 3
    model.operatorCodes.append(code)
    return len(model.operatorCodes) - 1


def compress(input_path: Path, output_path: Path, direct_fp16: bool) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    dequantize_opcode = None if direct_fp16 else _dequantize_opcode(model)
    converted_tensors = 0
    converted_values = 0
    bytes_before = 0
    bytes_after = 0

    for subgraph in model.subgraphs:
        custom_opcodes = {
            index
            for index, code in enumerate(model.operatorCodes)
            if code.builtinCode == schema.BuiltinOperator.CUSTOM
        }
        weight_inputs = {
            schema.BuiltinOperator.CONV_2D: (1,),
            schema.BuiltinOperator.DEPTHWISE_CONV_2D: (1,),
            schema.BuiltinOperator.FULLY_CONNECTED: (1,),
            schema.BuiltinOperator.TRANSPOSE_CONV: (1,),
        }
        eligible: set[int] = set()
        for operator in subgraph.operators:
            builtin_code = model.operatorCodes[operator.opcodeIndex].builtinCode
            for input_position in weight_inputs.get(builtin_code, ()):
                if input_position < len(operator.inputs) and operator.inputs[input_position] >= 0:
                    eligible.add(int(operator.inputs[input_position]))

        preserved = set(int(index) for index in subgraph.inputs)
        preserved.update(int(index) for index in subgraph.outputs)
        for operator in subgraph.operators:
            if operator.opcodeIndex in custom_opcodes:
                preserved.update(int(index) for index in operator.inputs if index >= 0)

        replacements: dict[int, int] = {}
        dequantize_operators: list[schema.OperatorT] = []
        original_tensor_count = len(subgraph.tensors)
        for tensor_index in range(original_tensor_count):
            tensor = subgraph.tensors[tensor_index]
            if (
                tensor_index not in eligible
                or tensor_index in preserved
                or tensor.type != schema.TensorType.FLOAT32
            ):
                continue
            if tensor.isVariable or tensor.buffer <= 0 or tensor.buffer >= len(model.buffers):
                continue
            buffer = model.buffers[tensor.buffer]
            raw = _buffer_bytes(buffer)
            if not raw:
                continue
            expected_values = int(np.prod(tensor.shape, dtype=np.int64))
            if len(raw) != expected_values * np.dtype(np.float32).itemsize:
                continue

            values = np.frombuffer(raw, dtype="<f4")
            fp16 = np.asarray(values, dtype="<f2")
            buffer.data = np.frombuffer(fp16.tobytes(), dtype=np.uint8)
            tensor.type = schema.TensorType.FLOAT16

            if direct_fp16:
                converted_tensors += 1
                converted_values += expected_values
                bytes_before += len(raw)
                bytes_after += len(buffer.data)
                continue

            restored = schema.TensorT()
            restored.shape = np.asarray(tensor.shape, dtype=np.int32)
            restored.type = schema.TensorType.FLOAT32
            restored.buffer = 0
            restored.name = (tensor.name or f"tensor_{tensor_index}") + b"/fp16_dequantized"
            restored.isVariable = False
            if tensor.shapeSignature is not None:
                restored.shapeSignature = np.asarray(tensor.shapeSignature, dtype=np.int32)
            restored_index = len(subgraph.tensors)
            subgraph.tensors.append(restored)
            replacements[tensor_index] = restored_index

            operator = schema.OperatorT()
            operator.opcodeIndex = dequantize_opcode
            operator.inputs = np.asarray([tensor_index], dtype=np.int32)
            operator.outputs = np.asarray([restored_index], dtype=np.int32)
            operator.builtinOptionsType = schema.BuiltinOptions.DequantizeOptions
            operator.builtinOptions = schema.DequantizeOptionsT()
            dequantize_operators.append(operator)

            converted_tensors += 1
            converted_values += expected_values
            bytes_before += len(raw)
            bytes_after += len(buffer.data)

        if replacements:
            for operator in subgraph.operators:
                operator.inputs = np.asarray(
                    [replacements.get(int(index), int(index)) for index in operator.inputs],
                    dtype=np.int32,
                )
            subgraph.operators = dequantize_operators + list(subgraph.operators)

    if converted_tensors == 0:
        raise RuntimeError("No delegated float32 constants were eligible for FP16 storage")

    builder = flatbuffers.Builder(max(len(source), 1024))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    print(
        f"Compressed {converted_tensors} tensors / {converted_values} values: "
        f"{bytes_before} -> {bytes_after} constant bytes; "
        f"model {len(source)} -> {output_path.stat().st_size} bytes",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--direct-fp16",
        action="store_true",
        help="Feed FP16 constants directly to delegated operators without Dequantize nodes",
    )
    arguments = parser.parse_args()
    compress(arguments.input, arguments.output, arguments.direct_fp16)


if __name__ == "__main__":
    main()
