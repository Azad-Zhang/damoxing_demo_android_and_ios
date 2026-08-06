#!/usr/bin/env python3
"""Rewrite fixed-shape Conformer attention into Neuron-friendly 2D heads."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


SEQUENCE_LENGTH = 251
HEAD_COUNT = 8
HEAD_DIMENSION = 128
MODEL_DIMENSION = HEAD_COUNT * HEAD_DIMENSION
POSITION_LENGTH = 501


def add_initializer(
    model: onnx.ModelProto,
    name: str,
    value: np.ndarray,
) -> str:
    model.graph.initializer.append(numpy_helper.from_array(value, name))
    return name


def require_initializer(
    initializers: dict[str, onnx.TensorProto],
    name: str,
) -> np.ndarray:
    initializer = initializers.get(name)
    if initializer is None:
        raise RuntimeError(f"Missing initializer: {name}")
    return numpy_helper.to_array(initializer)


def patch(input_path: Path, output_path: Path, layer_index: int) -> None:
    model = onnx.load(input_path)
    prefix = f"/layers.{layer_index}/self_attn"
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    nodes = {node.name: node for node in model.graph.node}

    q_node_name = f"{prefix}/linear_q/MatMul"
    k_node_name = f"{prefix}/linear_k/MatMul"
    v_node_name = f"{prefix}/linear_v/MatMul"
    output_node_name = f"{prefix}/linear_out/MatMul"
    for name in (q_node_name, k_node_name, v_node_name, output_node_name):
        if name not in nodes:
            raise RuntimeError(f"Missing attention node: {name}")

    q_node = nodes[q_node_name]
    k_node = nodes[k_node_name]
    v_node = nodes[v_node_name]
    input_name = q_node.input[0]
    if k_node.input[0] != input_name or v_node.input[0] != input_name:
        raise RuntimeError("Q, K, and V projections do not share one input")

    q_weight = require_initializer(initializers, q_node.input[1])
    k_weight = require_initializer(initializers, k_node.input[1])
    v_weight = require_initializer(initializers, v_node.input[1])
    expected_weight_shape = (MODEL_DIMENSION, MODEL_DIMENSION)
    for label, weight in (("Q", q_weight), ("K", k_weight), ("V", v_weight)):
        if weight.shape != expected_weight_shape:
            raise RuntimeError(f"Unexpected {label} weight shape: {weight.shape}")

    pos_bias_u = require_initializer(initializers, f"layers.{layer_index}.self_attn.pos_bias_u")
    pos_bias_v = require_initializer(initializers, f"layers.{layer_index}.self_attn.pos_bias_v")
    if pos_bias_u.shape != (HEAD_COUNT, HEAD_DIMENSION):
        raise RuntimeError(f"Unexpected position U bias shape: {pos_bias_u.shape}")
    if pos_bias_v.shape != (HEAD_COUNT, HEAD_DIMENSION):
        raise RuntimeError(f"Unexpected position V bias shape: {pos_bias_v.shape}")

    relative_position = require_initializer(initializers, f"{prefix}/Transpose_3_output_0")
    if relative_position.shape == (1, HEAD_COUNT, HEAD_DIMENSION, POSITION_LENGTH):
        relative_position = relative_position[0]
    if relative_position.shape != (HEAD_COUNT, HEAD_DIMENSION, POSITION_LENGTH):
        raise RuntimeError(f"Unexpected relative position shape: {relative_position.shape}")

    mask = require_initializer(initializers, f"{prefix}/Unsqueeze_35_output_0")
    if mask.shape == (1, 1, SEQUENCE_LENGTH, SEQUENCE_LENGTH):
        mask = mask.reshape(SEQUENCE_LENGTH, SEQUENCE_LENGTH)
    if mask.shape != (SEQUENCE_LENGTH, SEQUENCE_LENGTH):
        raise RuntimeError(f"Unexpected attention mask shape: {mask.shape}")
    mask_name = add_initializer(model, f"{prefix}/Neuron2D_mask", mask)

    flat_input_shape = add_initializer(
        model,
        f"{prefix}/Neuron2D_input_shape",
        np.asarray([SEQUENCE_LENGTH, MODEL_DIMENSION], dtype=np.int64),
    )
    output_shape = add_initializer(
        model,
        f"{prefix}/Neuron2D_output_shape",
        np.asarray([1, SEQUENCE_LENGTH, MODEL_DIMENSION], dtype=np.int64),
    )
    relative_pad = add_initializer(
        model,
        f"{prefix}/Neuron2D_relative_pad",
        np.asarray([0, 1, 0, 0], dtype=np.int64),
    )
    relative_shift_shape = add_initializer(
        model,
        f"{prefix}/Neuron2D_relative_shift_shape",
        np.asarray([POSITION_LENGTH + 1, SEQUENCE_LENGTH], dtype=np.int64),
    )
    relative_restore_shape = add_initializer(
        model,
        f"{prefix}/Neuron2D_relative_restore_shape",
        np.asarray([SEQUENCE_LENGTH, POSITION_LENGTH], dtype=np.int64),
    )
    slice_row_starts = add_initializer(
        model,
        f"{prefix}/Neuron2D_slice_row_starts",
        np.asarray([1], dtype=np.int64),
    )
    slice_row_ends = add_initializer(
        model,
        f"{prefix}/Neuron2D_slice_row_ends",
        np.asarray([np.iinfo(np.int64).max], dtype=np.int64),
    )
    slice_row_axes = add_initializer(
        model,
        f"{prefix}/Neuron2D_slice_row_axes",
        np.asarray([0], dtype=np.int64),
    )
    slice_column_starts = add_initializer(
        model,
        f"{prefix}/Neuron2D_slice_column_starts",
        np.asarray([0], dtype=np.int64),
    )
    slice_column_ends = add_initializer(
        model,
        f"{prefix}/Neuron2D_slice_column_ends",
        np.asarray([SEQUENCE_LENGTH], dtype=np.int64),
    )
    slice_column_axes = add_initializer(
        model,
        f"{prefix}/Neuron2D_slice_column_axes",
        np.asarray([1], dtype=np.int64),
    )
    slice_steps = add_initializer(
        model,
        f"{prefix}/Neuron2D_slice_steps",
        np.asarray([1], dtype=np.int64),
    )

    scale_name = f"{prefix}/Constant_108_output_0"
    masked_value_name = f"{prefix}/Constant_111_output_0"
    zero_value_name = f"/layers.{layer_index}/conv/Constant_1_output_0"
    for name in (scale_name, masked_value_name, zero_value_name):
        require_initializer(initializers, name)

    rewritten_attention: list[onnx.NodeProto] = []
    flat_input = f"{prefix}/Neuron2D_input"
    rewritten_attention.append(
        helper.make_node(
            "Reshape",
            [input_name, flat_input_shape],
            [flat_input],
            name=f"{prefix}/Neuron2D_input_reshape",
        ),
    )

    head_outputs: list[str] = []
    for head_index in range(HEAD_COUNT):
        head_prefix = f"{prefix}/Neuron2D_head_{head_index}"
        start = head_index * HEAD_DIMENSION
        end = start + HEAD_DIMENSION
        q_weight_name = add_initializer(
            model,
            f"{head_prefix}_q_weight",
            np.ascontiguousarray(q_weight[:, start:end]),
        )
        k_weight_name = add_initializer(
            model,
            f"{head_prefix}_k_weight",
            np.ascontiguousarray(k_weight[:, start:end]),
        )
        v_weight_name = add_initializer(
            model,
            f"{head_prefix}_v_weight",
            np.ascontiguousarray(v_weight[:, start:end]),
        )
        pos_u_name = add_initializer(
            model,
            f"{head_prefix}_pos_bias_u",
            np.ascontiguousarray(pos_bias_u[head_index]),
        )
        pos_v_name = add_initializer(
            model,
            f"{head_prefix}_pos_bias_v",
            np.ascontiguousarray(pos_bias_v[head_index]),
        )
        relative_position_name = add_initializer(
            model,
            f"{head_prefix}_relative_position",
            np.ascontiguousarray(relative_position[head_index]),
        )

        q = f"{head_prefix}_q"
        k = f"{head_prefix}_k"
        v = f"{head_prefix}_v"
        q_with_u = f"{head_prefix}_q_with_u"
        q_with_v = f"{head_prefix}_q_with_v"
        transposed_k = f"{head_prefix}_transposed_k"
        content_score = f"{head_prefix}_content_score"
        relative_score = f"{head_prefix}_relative_score"
        relative_padded = f"{head_prefix}_relative_padded"
        relative_shifted = f"{head_prefix}_relative_shifted"
        relative_rows = f"{head_prefix}_relative_rows"
        relative_restored = f"{head_prefix}_relative_restored"
        relative_logits = f"{head_prefix}_relative_logits"
        logits = f"{head_prefix}_logits"
        scaled_logits = f"{head_prefix}_scaled_logits"
        masked_logits = f"{head_prefix}_masked_logits"
        probabilities = f"{head_prefix}_probabilities"
        masked_probabilities = f"{head_prefix}_masked_probabilities"
        context_weight = f"{head_prefix}_context_weight"
        transposed_probabilities = f"{head_prefix}_transposed_probabilities"
        transposed_context = f"{head_prefix}_transposed_context"
        context = f"{head_prefix}_context"

        rewritten_attention.extend(
            [
                helper.make_node("MatMul", [flat_input, q_weight_name], [q], name=f"{head_prefix}/Q"),
                helper.make_node("MatMul", [flat_input, k_weight_name], [k], name=f"{head_prefix}/K"),
                helper.make_node("MatMul", [flat_input, v_weight_name], [v], name=f"{head_prefix}/V"),
                helper.make_node("Add", [q, pos_u_name], [q_with_u], name=f"{head_prefix}/AddU"),
                helper.make_node("Add", [q, pos_v_name], [q_with_v], name=f"{head_prefix}/AddV"),
                helper.make_node(
                    "Transpose",
                    [k],
                    [transposed_k],
                    name=f"{head_prefix}/TransposeK",
                    perm=[1, 0],
                ),
                helper.make_node(
                    "MatMul",
                    [q_with_u, transposed_k],
                    [content_score],
                    name=f"{head_prefix}/ContentScore",
                ),
                helper.make_node(
                    "MatMul",
                    [q_with_v, relative_position_name],
                    [relative_score],
                    name=f"{head_prefix}/RelativeScore",
                ),
                helper.make_node(
                    "Pad",
                    [relative_score, relative_pad, ""],
                    [relative_padded],
                    name=f"{head_prefix}/RelativePad",
                    mode="constant",
                ),
                helper.make_node(
                    "Reshape",
                    [relative_padded, relative_shift_shape],
                    [relative_shifted],
                    name=f"{head_prefix}/RelativeShiftReshape",
                ),
                helper.make_node(
                    "Slice",
                    [
                        relative_shifted,
                        slice_row_starts,
                        slice_row_ends,
                        slice_row_axes,
                        slice_steps,
                    ],
                    [relative_rows],
                    name=f"{head_prefix}/RelativeShiftSlice",
                ),
                helper.make_node(
                    "Reshape",
                    [relative_rows, relative_restore_shape],
                    [relative_restored],
                    name=f"{head_prefix}/RelativeRestoreReshape",
                ),
                helper.make_node(
                    "Slice",
                    [
                        relative_restored,
                        slice_column_starts,
                        slice_column_ends,
                        slice_column_axes,
                        slice_steps,
                    ],
                    [relative_logits],
                    name=f"{head_prefix}/RelativeLogitsSlice",
                ),
                helper.make_node("Add", [content_score, relative_logits], [logits], name=f"{head_prefix}/AddScores"),
                helper.make_node("Div", [logits, scale_name], [scaled_logits], name=f"{head_prefix}/Scale"),
                helper.make_node(
                    "Where",
                    [mask_name, masked_value_name, scaled_logits],
                    [masked_logits],
                    name=f"{head_prefix}/MaskLogits",
                ),
                helper.make_node(
                    "Softmax",
                    [masked_logits],
                    [probabilities],
                    name=f"{head_prefix}/Softmax",
                    axis=1,
                ),
                helper.make_node(
                    "Where",
                    [mask_name, zero_value_name, probabilities],
                    [masked_probabilities],
                    name=f"{head_prefix}/MaskProbabilities",
                ),
                helper.make_node(
                    "Transpose",
                    [v],
                    [context_weight],
                    name=f"{head_prefix}/TransposeContextWeight",
                    perm=[1, 0],
                ),
                helper.make_node(
                    "Transpose",
                    [masked_probabilities],
                    [transposed_probabilities],
                    name=f"{head_prefix}/TransposeProbabilities",
                    perm=[1, 0],
                ),
                helper.make_node(
                    "MatMul",
                    [context_weight, transposed_probabilities],
                    [transposed_context],
                    name=f"{head_prefix}/TransposedContext",
                ),
                helper.make_node(
                    "Transpose",
                    [transposed_context],
                    [context],
                    name=f"{head_prefix}/TransposeContext",
                    perm=[1, 0],
                ),
            ],
        )
        head_outputs.append(context)

    concatenated_output = f"{prefix}/Neuron2D_concatenated_output"
    original_output = f"{prefix}/Reshape_8_output_0"
    rewritten_attention.extend(
        [
            helper.make_node(
                "Concat",
                head_outputs,
                [concatenated_output],
                name=f"{prefix}/Neuron2D_concat_heads",
                axis=1,
            ),
            helper.make_node(
                "Reshape",
                [concatenated_output, output_shape],
                [original_output],
                name=f"{prefix}/Neuron2D_output_reshape",
            ),
        ],
    )

    rewritten_nodes: list[onnx.NodeProto] = []
    inserted = False
    for node in model.graph.node:
        if node.name == q_node_name:
            rewritten_nodes.extend(rewritten_attention)
            inserted = True
        if node.name.startswith(prefix) and node.name != output_node_name:
            continue
        rewritten_nodes.append(node)
    if not inserted:
        raise RuntimeError("Attention rewrite insertion point was not found")

    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output_path)
    print(f"Patched MediaTek attention into {HEAD_COUNT} independent 2D heads: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer-index", type=int, required=True)
    arguments = parser.parse_args()
    patch(arguments.input, arguments.output, arguments.layer_index)


if __name__ == "__main__":
    main()
