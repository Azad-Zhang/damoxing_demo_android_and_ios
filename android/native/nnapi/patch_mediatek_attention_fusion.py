#!/usr/bin/env python3
"""Fuse fixed-shape Conformer relative attention into one Vulkan custom op."""

from __future__ import annotations

import argparse
from pathlib import Path

import flatbuffers
import numpy as np

try:
    from tensorflow.lite.python import schema_py_generated as schema
except ModuleNotFoundError:
    import schema_py_generated as schema


VULKAN_BATCH_MATMUL = b"MTKEXT_BATCH_MATMUL"
VULKAN_RELATIVE_ATTENTION = b"MTKEXT_VULKAN_RELATIVE_ATTENTION"


def _operator_name(model: schema.ModelT, operator: schema.OperatorT) -> bytes | int:
    code = model.operatorCodes[operator.opcodeIndex]
    return code.customCode if code.builtinCode == schema.BuiltinOperator.CUSTOM else code.builtinCode


def patch(input_path: Path, output_path: Path) -> None:
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    if len(model.subgraphs) != 1:
        raise RuntimeError("Expected exactly one TFLite subgraph")
    subgraph = model.subgraphs[0]
    operators = subgraph.operators
    common_tail = [
        schema.BuiltinOperator.STRIDED_SLICE,
        schema.BuiltinOperator.RESHAPE,
        schema.BuiltinOperator.STRIDED_SLICE,
        schema.BuiltinOperator.ADD,
        schema.BuiltinOperator.MUL,
        schema.BuiltinOperator.SOFTMAX,
        VULKAN_BATCH_MATMUL,
        schema.BuiltinOperator.TRANSPOSE,
        schema.BuiltinOperator.RESHAPE,
    ]
    layouts = [
        {
            "name": "query-first",
            "expected": [
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.ADD,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.PAD,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
            ] + common_tail,
            "q": 0,
            "k": 7,
            "v": 10,
            "relative_add": 2,
            "content_add": 6,
            "relative_bmm": 3,
            "scale": 16,
        },
        {
            "name": "key-value-query",
            "expected": [
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.ADD,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.PAD,
                schema.BuiltinOperator.ADD,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.RESHAPE,
            ] + common_tail,
            "q": 4,
            "k": 0,
            "v": 2,
            "relative_add": 6,
            "content_add": 9,
            "relative_bmm": 7,
            "scale": 16,
        },
        {
            "name": "query-first-outer-batch",
            "expected": [
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.RESHAPE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.PAD,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.MUL,
                schema.BuiltinOperator.SOFTMAX,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.RESHAPE,
            ],
            "q": 0,
            "k": 9,
            "v": 12,
            "relative_add": 2,
            "content_add": 7,
            "relative_bmm": 4,
            "scale": 18,
        },
        {
            "name": "query-first-transposed-relative",
            "expected": [
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.ADD,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.PAD,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.MUL,
                schema.BuiltinOperator.SOFTMAX,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.RESHAPE,
            ],
            "q": 0,
            "k": 8,
            "v": 11,
            "relative_add": 2,
            "content_add": 6,
            "relative_bmm": 3,
            "scale": 17,
        },
        {
            "name": "query-first-transposed-softmax",
            "expected": [
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.ADD,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.PAD,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.MUL,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.SOFTMAX,
                schema.BuiltinOperator.TRANSPOSE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.RESHAPE,
            ],
            "q": 0,
            "k": 7,
            "v": 10,
            "relative_add": 2,
            "content_add": 5,
            "relative_bmm": 3,
            "scale": 17,
        },
        {
            "name": "query-first-content-before-shift",
            "expected": [
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.ADD,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.PAD,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.MUL,
                schema.BuiltinOperator.SOFTMAX,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.RESHAPE,
            ],
            "q": 0,
            "k": 7,
            "v": 10,
            "relative_add": 2,
            "content_add": 5,
            "relative_bmm": 3,
            "scale": 16,
        },
        {
            "name": "query-first-outer-batch-transposed-softmax",
            "expected": [
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.RESHAPE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.PAD,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.MUL,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.SOFTMAX,
                schema.BuiltinOperator.TRANSPOSE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.RESHAPE,
            ],
            "q": 0,
            "k": 9,
            "v": 12,
            "relative_add": 2,
            "content_add": 7,
            "relative_bmm": 4,
            "scale": 19,
        },
        {
            "name": "query-first-transposed-relative-softmax",
            "expected": [
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.ADD,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.PAD,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.RESHAPE,
                schema.BuiltinOperator.STRIDED_SLICE,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.ADD,
                schema.BuiltinOperator.MUL,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.SOFTMAX,
                schema.BuiltinOperator.TRANSPOSE,
                VULKAN_BATCH_MATMUL,
                schema.BuiltinOperator.TRANSPOSE,
                schema.BuiltinOperator.RESHAPE,
            ],
            "q": 0,
            "k": 8,
            "v": 11,
            "relative_add": 2,
            "content_add": 6,
            "relative_bmm": 3,
            "scale": 18,
        },
    ]
    names = [_operator_name(model, operator) for operator in operators]
    matches = []
    for layout in layouts:
        expected = layout["expected"]
        matches.extend(
            (layout, index)
            for index in range(len(operators) - len(expected) + 1)
            if names[index:index + len(expected)] == expected
        )
    if len(matches) != 1:
        raise RuntimeError(f"Expected one relative-attention sequence, found {len(matches)}")
    layout, start = matches[0]
    expected = layout["expected"]
    sequence = operators[start:start + len(expected)]

    q_tensor = int(sequence[layout["q"]].inputs[0])
    k_tensor = int(sequence[layout["k"]].inputs[0])
    v_tensor = int(sequence[layout["v"]].inputs[0])
    # The first ADD feeds the relative-position branch (Q + v), while the
    # second ADD feeds the content branch (Q + u).
    pos_bias_u = int(sequence[layout["content_add"]].inputs[1])
    relative_position = int(sequence[layout["relative_bmm"]].inputs[1])
    pos_bias_v = int(sequence[layout["relative_add"]].inputs[1])
    scale = int(sequence[layout["scale"]].inputs[1])
    output_tensor = int(sequence[-1].outputs[0])
    expected_shapes = {
        q_tensor: [1, 251, 1024],
        k_tensor: [1, 251, 1024],
        v_tensor: [1, 251, 1024],
        pos_bias_u: [1, 8, 1, 128],
        pos_bias_v: [1, 8, 1, 128],
        relative_position: [1, 8, 128, 501],
        scale: [1, 1, 1, 1],
        output_tensor: [1, 251, 1024],
    }
    for tensor_index, expected_shape in expected_shapes.items():
        actual_shape = [int(value) for value in subgraph.tensors[tensor_index].shape]
        if (
            tensor_index == relative_position
            and actual_shape == [8, 1, 128, 501]
        ):
            subgraph.tensors[tensor_index].shape = np.asarray(
                expected_shape,
                dtype=np.int32,
            )
            actual_shape = expected_shape
        if (
            tensor_index == relative_position
            and actual_shape == [501, 8, 128, 1]
        ):
            tensor = subgraph.tensors[tensor_index]
            buffer = model.buffers[tensor.buffer]
            values = np.frombuffer(bytes(buffer.data), dtype="<f4").reshape(actual_shape)
            reordered = np.transpose(values, (3, 1, 2, 0)).copy()
            buffer.data = np.frombuffer(reordered.tobytes(), dtype=np.uint8)
            tensor.shape = np.asarray(expected_shape, dtype=np.int32)
            actual_shape = expected_shape
        if actual_shape != expected_shape:
            raise RuntimeError(
                f"Unexpected tensor {tensor_index} shape: {actual_shape} != {expected_shape}",
            )

    custom_code = schema.OperatorCodeT()
    custom_code.builtinCode = schema.BuiltinOperator.CUSTOM
    custom_code.deprecatedBuiltinCode = schema.BuiltinOperator.CUSTOM
    custom_code.customCode = VULKAN_RELATIVE_ATTENTION
    custom_code.version = 1
    custom_opcode = len(model.operatorCodes)
    model.operatorCodes.append(custom_code)

    fused = sequence[0]
    fused.opcodeIndex = custom_opcode
    fused.inputs = np.asarray(
        [q_tensor, k_tensor, v_tensor, pos_bias_u, pos_bias_v, relative_position, scale],
        dtype=np.int32,
    )
    fused.outputs = np.asarray([output_tensor], dtype=np.int32)
    fused.builtinOptionsType = schema.BuiltinOptions.NONE
    fused.builtinOptions = None
    fused.customOptions = np.empty(0, dtype=np.uint8)
    fused.customOptionsFormat = schema.CustomOptionsFormat.FLEXBUFFERS
    subgraph.operators = (
        list(operators[:start + 1]) + list(operators[start + len(expected):])
    )

    builder = flatbuffers.Builder(len(source))
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(builder.Output()))
    print(
        f"Fused {len(expected)} {layout['name']} relative-attention operators "
        f"at index {start}: "
        f"{len(source)} -> {output_path.stat().st_size} bytes",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    patch(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
